"""Watch an existing Linux PersonaMem runner.

Run from the checkout with python -m scripts.monitor_personamem PID RUN_DIR.
Pass --personamem-personas 0,1 for the bounded official-full resume.
Logs and the per-run monitor lock live in ~/.local/state/anchormem-monitor.
"""

import argparse
from contextlib import closing, contextmanager
import ctypes
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import time

from src.week1_gateway import (Gateway, PERSONAMEM_ESTIMATE_SETTLEMENT, PERSONAMEM_SETTLEMENT,
                               personamem_topup_completion, uncharged)
from src.week1_tasks import PERSONAMEM_T99U_PERSONAS, personamem_t99u_eligible


BILLING_STOPS = {"week1_budget_exhausted", "week1_cost_bound_violated", "week1_deepseek_billing_unknown",
                 "week1_checkpoint_error"}


def pidfd_call(function, *args):
    # Some Python builds omit the pidfd bindings even when Linux supports them.
    libc = ctypes.CDLL(None, use_errno=True)
    result = getattr(libc, function)(*args)
    if result == -1:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    return result


def open_runner(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    return pidfd_call("pidfd_open", pid, 0)


def signal_runner(descriptor, sig):
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(descriptor, sig)
    else:
        pidfd_call("pidfd_send_signal", descriptor, int(sig), None, 0)


def runner_pids(run_dir):
    """Find runner invocations explicitly targeting this run directory."""
    matches = []
    for process in Path("/proc").iterdir():
        if not process.name.isdecimal():
            continue
        try:
            argv = os.fsdecode((process / "cmdline").read_bytes()).rstrip("\0").split("\0")
            entry = next((i for i, arg in enumerate(argv[:-1])
                          if (arg == "src.week1_runner" and i > 0 and argv[i - 1] == "-m")
                          or Path(arg).name == "week1_runner.py"), None)
            if entry is None or argv[entry + 1] != "run":
                continue
            options = argv[entry + 2:]
            paths = [arg.partition("=")[2] for arg in options if arg.startswith("--run-dir=")]
            paths += [value for flag, value in zip(options, options[1:]) if flag == "--run-dir"]
            if len(paths) == 1 and (process / "cwd" / paths[0]).resolve() == run_dir:
                matches.append(int(process.name))
        except (OSError, RuntimeError):
            continue
    return matches


@contextmanager
def monitor_lock(state_dir, run_dir):
    state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    name = hashlib.sha256(os.fsencode(run_dir)).hexdigest()
    with (state_dir / (name + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A monitor is already watching this run.") from None
        with (state_dir / (name + ".log")).open("a", buffering=1) as log:
            yield log


def ledger_state(path):
    pending = set()
    completed = set()
    blocking = set()
    authorized_402 = False
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break  # The writer may still be appending this record.
            event = json.loads(line)
            kind = event["event"]
            call_id = event.get("call_id")
            if kind == "reservation" and call_id not in completed:
                pending.add(call_id)
            elif kind == "completed" and call_id not in completed:
                completed.add(call_id)
                pending.discard(call_id)
                if personamem_topup_completion(event):
                    authorized_402 = True
                elif (event.get("actual_cost_usd") is None and not uncharged(event)
                        and not Gateway._personamem_retryable_timeout(event)):
                    blocking.add(call_id)
            elif kind in {PERSONAMEM_SETTLEMENT, PERSONAMEM_ESTIMATE_SETTLEMENT, "reconciled-zero"}:
                blocking.discard(call_id)
                pending.discard(call_id)
    return pending, completed, blocking, authorized_402


def checkpoint_state(experiment):
    uri = (experiment / "api-call-checkpoints.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
        rows = db.execute("""
            SELECT call_id, state FROM calls
            WHERE state = 'inflight' OR (state = 'uncertain' AND completed_json IS NULL)
        """).fetchall()
        return {call_id for call_id, state in rows if state == "inflight"}, {
            call_id for call_id, state in rows if state == "uncertain"
        }


def stop_reason(experiment, baseline, uncertain):
    summary = json.loads((experiment / "budget-summary.json").read_text())
    pending, _, blocking, authorized_402 = ledger_state(experiment / "api-ledger.jsonl")
    reason = summary.get("stopped")
    # The old summary can outlive the top-up. The ledger still governs any other unknown.
    if reason in BILLING_STOPS and (reason != "week1_deepseek_billing_unknown"
                                   or not authorized_402 or blocking or pending & uncertain):
        return reason
    if blocking - baseline or (reason == "week1_cost_unknown" and (blocking or pending & uncertain)):
        return "week1_cost_unknown"
    return None


def bounded_task_state(run_dir):
    uri = (run_dir / "tasks.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
        rows = db.execute("SELECT kind, method, group_id, state FROM tasks").fetchall()
    eligible_qa_methods = set()
    incomplete = False
    for kind, method, group, state in rows:
        if personamem_t99u_eligible(method, group):
            if kind == "qa":
                eligible_qa_methods.add(method)
            incomplete |= state != "success"
        elif state == "running":
            return True, False
    return False, not incomplete and eligible_qa_methods == {"ours", "mem0", "memorybank"}


def watch(pid, run_dir, state_dir, interval, *, bounded=False):
    experiment = run_dir.parent
    with monitor_lock(state_dir, run_dir) as log:
        def record(message):
            log.write(f"{datetime.now(timezone.utc).isoformat()} pid={pid} {message}\n")

        try:
            descriptor = open_runner(pid)
        except ProcessLookupError:
            record("runner exited before attachment")
            return
        try:
            if runner_pids(run_dir) != [pid]:
                record("attachment refused because runner identity is absent or ambiguous")
                raise SystemExit("Expected one running week1_runner for this run directory.")
            _, baseline, _, _ = ledger_state(experiment / "api-ledger.jsonl")
            if bounded:
                # The authorized historical reservations are already exempt from
                # blocking. Catch a new blocking call even if it predates attachment.
                baseline = set()
            record("attached")
            while runner_pids(run_dir) == [pid]:
                try:
                    signal_runner(descriptor, 0)
                    outside_bound = complete = False
                    if bounded:
                        try:
                            outside_bound, complete = bounded_task_state(run_dir)
                        except sqlite3.Error as error:
                            record(f"task observation unavailable ({type(error).__name__})")
                    if outside_bound and runner_pids(run_dir) == [pid]:
                        signal_runner(descriptor, signal.SIGTERM)
                        record("sent SIGTERM (task running outside authorized bound)")
                        return
                    inflight, uncertain = checkpoint_state(experiment)
                    reason = None if inflight else stop_reason(experiment, baseline, uncertain)
                    if complete and not inflight and not reason:
                        reason = "personas 0 and 1 complete within authorized bound"
                    if reason and not checkpoint_state(experiment)[0] and runner_pids(run_dir) == [pid]:
                        signal_runner(descriptor, signal.SIGTERM)
                        record(f"sent SIGTERM in empty-inflight window ({reason})")
                        return
                except ProcessLookupError:
                    break
                except (OSError, sqlite3.Error, ValueError, KeyError) as error:
                    record(f"observation unavailable ({type(error).__name__})")
                time.sleep(interval)
            record("runner exited or identity became ambiguous")
        finally:
            os.close(descriptor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--personamem-personas", choices=(PERSONAMEM_T99U_PERSONAS,),
                        help="enforce the personas 0 and 1 resume bound")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve(strict=True)
    if (args.pid <= 0 or run_dir.parent.name != "personamem-v1-32k"
            or run_dir.name != "personamem-v1-32k-full"):
        parser.error("expected a positive PID and the official PersonaMem full run directory")
    watch(args.pid, run_dir, Path.home() / ".local/state/anchormem-monitor", 2,
          bounded=args.personamem_personas is not None)


if __name__ == "__main__":
    main()
