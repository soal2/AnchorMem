"""Offline supervisor tests with a simulated runner and a read-only checkpoint reader."""

from contextlib import closing
import json
import os
import signal
import sqlite3

import pytest

from scripts import monitor_personamem as monitor
from src.week1_answer import DEEPSEEK_PATH, DEEPSEEK_URL
from src.week1_tasks import PERSONAMEM_T99U_EXCLUDED_GROUP


OLD_ID = "d81ca8480e524f59927379c26fa9d5d8"
CONNECTION = {"failure": "RemoteProtocolError", "http_status": None, "actual_cost_usd": None,
              "usage": None, "request_id": None, "cost_status": "unknown", "stop_reason": None}

TOPUP_ID = "abd3b625f57941b5bc59c1280d9c1412"
BILLING_402 = CONNECTION | {
    "failure": "upstream_http_error", "http_status": 402, "stop_reason": "week1_deepseek_billing_unknown",
    "origin": DEEPSEEK_URL, "endpoint": DEEPSEEK_PATH, "model": "deepseek-flash",
    "cost_quoted_upper_usd": 0.3049152,
    "context": {"dataset": "personamem-v1-32k", "run_id": "personamem-v1-32k-full", "method": "ours",
                "stage": "ingestion", "group": "fixture:169", "unit_id": "0:0"},
}


@pytest.fixture
def watched(tmp_path, monkeypatch):
    run_dir = tmp_path / "experiment" / "personamem-v1-32k-full"
    run_dir.mkdir(parents=True)
    experiment = run_dir.parent
    with closing(sqlite3.connect(run_dir / "tasks.sqlite3")) as tasks, tasks:
        tasks.execute("CREATE TABLE tasks (kind TEXT, method TEXT, group_id TEXT, state TEXT)")
        tasks.executemany("INSERT INTO tasks VALUES (?, ?, ?, ?)", [
            (kind, method, "1:eligible:151", "pending")
            for method in ("ours", "mem0", "memorybank") for kind in ("build", "qa")
        ] + [
            ("build", "ours", PERSONAMEM_T99U_EXCLUDED_GROUP, "failed"),
            ("qa", "ours", PERSONAMEM_T99U_EXCLUDED_GROUP, "blocked"),
            ("build", "ours", "3:later:52", "pending"),
        ])
    ledger = experiment / "api-ledger.jsonl"
    db = sqlite3.connect(experiment / "api-call-checkpoints.sqlite3")
    db.execute("CREATE TABLE calls (call_id TEXT, state TEXT, completed_json TEXT)")
    db.commit()

    def append(call_id, completion):
        events = [{"event": "reservation", "call_id": call_id, "cost_quoted_upper_usd": 0.3049152},
                  {"event": "completed", "call_id": call_id, "provider": "deepseek", **completion}]
        with ledger.open("a") as stream:
            stream.writelines(json.dumps(event) + "\n" for event in events)

    append(OLD_ID, CONNECTION)
    for i in range(19):
        append(f"historical-connection-{i}", CONNECTION)
    append(TOPUP_ID, BILLING_402)
    (experiment / "budget-summary.json").write_text(json.dumps({
        "stopped": "week1_deepseek_billing_unknown", "unknown_cost_calls": 21, "blocking_unknown_cost_calls": 1,
    }))
    alive = [42]
    sent = []
    monkeypatch.setattr(monitor, "open_runner", lambda pid: os.open(os.devnull, os.O_RDONLY))
    monkeypatch.setattr(monitor, "runner_pids", lambda _: alive)
    monkeypatch.setattr(monitor, "signal_runner", lambda fd, sig: sent.append(sig) if sig else None)
    try:
        yield run_dir, tmp_path / "state", db, ledger, append, alive, sent
    finally:
        db.close()


def test_kept_unknowns_and_stale_billing_stop_do_not_signal(watched, monkeypatch):
    run_dir, state, _, ledger, append, alive, sent = watched
    iterations = []

    def advance(_):
        if not iterations:
            append("new-connection", CONNECTION | {"failure": "ReadTimeout"})
        else:
            alive.clear()
        iterations.append(ledger.read_bytes())

    monkeypatch.setattr(monitor.time, "sleep", advance)
    monitor.watch(42, run_dir, state, 0, bounded=True)
    assert len(iterations) == 2
    assert sent == []
    assert ledger.read_bytes() == iterations[0]
    assert "attached" in next(state.glob("*.log")).read_text()


@pytest.mark.parametrize("completion", [
    CONNECTION | {"failure": "ValueError", "http_status": 200, "request_id": "generation-without-cost"},
    CONNECTION | {"http_status": 200, "request_id": "generation-without-cost"},
    BILLING_402,
])
def test_nonconnection_unknown_waits_for_empty_inflight(watched, monkeypatch, completion):
    run_dir, state, db, ledger, append, _, sent = watched
    snapshots = []

    def advance(_):
        assert not sent
        if not snapshots:
            append("billing-unknown", completion)
            db.execute("INSERT INTO calls (call_id, state) VALUES ('other-call', 'inflight')")
        else:
            db.execute("DELETE FROM calls")
        db.commit()
        snapshots.append(ledger.read_bytes())

    monkeypatch.setattr(monitor.time, "sleep", advance)
    monitor.watch(42, run_dir, state, 0, bounded=True)
    assert len(snapshots) == 2
    assert sent == [signal.SIGTERM]
    assert ledger.read_bytes() == snapshots[0]
    assert "empty-inflight window" in next(state.glob("*.log")).read_text()


@pytest.mark.parametrize("reason", ["week1_budget_exhausted", "week1_cost_bound_violated",
                                    "week1_checkpoint_error"])
def test_hard_stop_signals_even_with_kept_unknowns(watched, reason):
    run_dir, state, _, _, _, _, sent = watched
    (run_dir.parent / "budget-summary.json").write_text(json.dumps({"stopped": reason}))
    monitor.watch(42, run_dir, state, 0, bounded=True)
    assert sent == [signal.SIGTERM]


def test_second_monitor_is_refused(watched):
    run_dir, state, _, _, _, _, sent = watched
    with monitor.monitor_lock(state, run_dir):
        with pytest.raises(SystemExit, match="already watching"):
            monitor.watch(42, run_dir, state, 0, bounded=True)
    assert not sent


def test_ambiguous_runner_is_refused(watched):
    run_dir, state, _, _, _, alive, sent = watched
    alive.append(43)
    with pytest.raises(SystemExit, match="Expected one running"):
        monitor.watch(42, run_dir, state, 0, bounded=True)
    assert not sent



def test_stale_summary_during_connection_completion_publication_does_not_signal(watched, monkeypatch):
    run_dir, state, db, ledger, _, alive, sent = watched
    with ledger.open("a") as stream:
        stream.write(json.dumps({"event": "reservation", "call_id": "publishing"}) + "\n")
    db.execute("INSERT INTO calls VALUES ('publishing', 'uncertain', ?)", (json.dumps(CONNECTION),))
    db.commit()
    monkeypatch.setattr(monitor.time, "sleep", lambda _: alive.clear())
    monitor.watch(42, run_dir, state, 0, bounded=True)
    assert not sent


def test_bounded_completion_waits_for_empty_inflight(watched, monkeypatch):
    run_dir, state, db, ledger, _, _, sent = watched
    before = ledger.read_bytes()
    db.execute("INSERT INTO calls (call_id, state) VALUES ('answer', 'inflight')")
    db.commit()
    checks = []

    def advance(_):
        assert not sent
        if not checks:
            with closing(sqlite3.connect(run_dir / "tasks.sqlite3")) as tasks, tasks:
                tasks.execute("UPDATE tasks SET state='success' WHERE group_id='1:eligible:151'")
        else:
            assert len(checks) == 1
            db.execute("DELETE FROM calls")
            db.commit()
        checks.append(True)

    monkeypatch.setattr(monitor.time, "sleep", advance)
    monitor.watch(42, run_dir, state, 0, bounded=True)
    assert len(checks) == 2 and sent == [signal.SIGTERM]
    assert "personas 0 and 1 complete" in next(state.glob("*.log")).read_text()
    assert ledger.read_bytes() == before


def test_bounded_watch_signals_if_later_persona_claimed(watched, monkeypatch):
    run_dir, state, db, ledger, _, _, sent = watched
    before = ledger.read_bytes()

    def advance(_):
        assert not sent
        with closing(sqlite3.connect(run_dir / "tasks.sqlite3")) as tasks, tasks:
            tasks.execute("UPDATE tasks SET state='running' WHERE group_id='3:later:52'")
        db.execute("INSERT INTO calls (call_id, state) VALUES ('outside-bound', 'inflight')")
        db.commit()

    monkeypatch.setattr(monitor.time, "sleep", advance)
    monitor.watch(42, run_dir, state, 0, bounded=True)
    assert sent == [signal.SIGTERM]
    assert "task running outside authorized bound" in next(state.glob("*.log")).read_text()
    assert ledger.read_bytes() == before


def test_bounded_watch_detects_new_402_already_present_at_attachment(watched):
    run_dir, state, _, _, append, _, sent = watched
    append("new-402", BILLING_402)
    monitor.watch(42, run_dir, state, 0, bounded=True)
    assert sent == [signal.SIGTERM]
