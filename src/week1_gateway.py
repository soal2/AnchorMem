"""Serial, task-wide OpenRouter budget gate for the first-week experiment.

Only this process holds the real key. Workers use a dummy key with ``base_url``.
Reservations are fsynced before network I/O; unpriced requests stop paid calls
unless the user authorizes keeping their full upper bounds in the budget.
"""

from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import math
import os
import queue
import random
import sqlite3
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

import httpx
import tiktoken

from .week1_answer import (DEEPSEEK_PATH, DEEPSEEK_URL, GPT_MODEL, OFFICIAL_SETTINGS, PRICING, UPPER,
                           deepseek_answer, deepseek_cost, deepseek_upper)
from .week1_build import BUILD_TOKENS, official_build_body, validate_build_content
from .week1_tasks import MEMORYBANK_LENGTH_TASKS, PERSONAMEM_PILOT
from .week1_personamem import DATASET as PERSONAMEM_DATASET, METHODS as PERSONAMEM_METHODS


ORIGIN = "https://openrouter.ai"
MODELS_URL = ORIGIN + "/api/v1/models?output_modalities=all"
MODEL_PATHS = {
    "openai/gpt-4o-mini": "/api/v1/chat/completions",
    "openai/gpt-4o-2024-08-06": "/api/v1/chat/completions",
    "openai/text-embedding-3-small": "/api/v1/embeddings",
    "typesafe/jev-1.13": "/api/alpha/decisions",
}
SOURCES = {
    "currency": "https://openrouter.ai/docs/faq#credit-and-billing-systems",
    "actual_cost": "https://openrouter.ai/docs/cookbook/administration/usage-accounting",
    "price_cap": "https://openrouter.ai/docs/guides/routing/provider-selection#max-price",
    "jev_input_budget": "https://docs.typesafe.ai/models",
}


# Transient upstream failures are retried with bounded exponential backoff.
# Invalid requests (400) are permanent; region refusals (403) are transient.
TRANSIENT_STATUSES = frozenset({402, 408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524})
TRANSPORT_FAILURES = frozenset({"ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout",
                                "RemoteProtocolError", "ReadError", "WriteError", "AttemptDeadlineExceeded"})
# Failures that never reached a billable generation.
UNSENT_FAILURES = frozenset({"ConnectError", "ConnectTimeout"})
PERSONAMEM_TIMEOUT_FAILURES = (TRANSPORT_FAILURES - UNSENT_FAILURES) | {"TimeoutError"}
MAX_CALL_ATTEMPTS = 6
MAX_BAD_REQUEST_ATTEMPTS = 2
BACKOFF_BASE_SECONDS = 5.0
BACKOFF_MAX_SECONDS = 300.0


# This authorization covers one timed-out official answer attempt.
AUTHORIZED_SETTLEMENT_CALL = "77602488a3ba4c3c8b73fab06fc21552"
AUTHORIZED_SETTLEMENT_UPPER = Decimal("0.3006144")
AUTHORIZED_SETTLEMENT_CONTEXT = {
    "run_id": "20261120T082040396162Z",
    "dataset": "locomo",
    "method": "memorybank",
    "group": "conv-26",
    "question_id": "conv-26#q0005",
    "stage": "answer",
}
CONSERVATIVE_SETTLEMENT = "official-answer-campaign-conservative-settlement"


def backoff_seconds(attempt, status=None):
    """Delay before retry number ``attempt`` (1-based); credit/rate errors wait longer."""
    base = BACKOFF_BASE_SECONDS * (6 if status in (402, 403, 429) else 1)
    return min(BACKOFF_MAX_SECONDS, base * (2 ** (attempt - 1)))


def is_transient(status, failure, *, personamem=False):
    if status == 403:
        return failure == "upstream_region_error"
    if status is not None and not 200 <= status < 300:
        return status in TRANSIENT_STATUSES or 500 <= status < 600
    # Possibly billed retries require the conservative reservation policy.
    return failure in TRANSPORT_FAILURES or (personamem and failure in PERSONAMEM_TIMEOUT_FAILURES)


def attempt_limit(status):
    return MAX_BAD_REQUEST_ATTEMPTS if status == 400 else MAX_CALL_ATTEMPTS


def uncharged(event):
    """Recognize explicit pre-generation HTTP refusals.

    A generic HTTP/region error is insufficient evidence of zero billing.
    Positive cost or a generation ID always prevents this classification.
    """
    if event.get("actual_cost_usd") not in (None, 0) or event.get("request_id"):
        return False
    error = event.get("upstream_error")
    message = error.get("message", "") if isinstance(error, dict) else ""
    region_refusal = (event.get("http_status") == 403
                      and "model is not available in your region" in str(message).lower())
    return event.get("provider") != "deepseek" and (event.get("http_status") == 402 or region_refusal)


class AttemptDeadlineExceeded(TimeoutError):
    pass


def wall_clock_call(call, seconds):
    """Abandoned daemon workers own no ledger or checkpoint state."""
    result = queue.Queue(maxsize=1)

    def work():
        try:
            result.put((True, call()))
        except BaseException as error:
            result.put((False, error))

    threading.Thread(target=work, daemon=True).start()
    try:
        ok, value = result.get(timeout=seconds)
    except queue.Empty:
        raise AttemptDeadlineExceeded("upstream attempt deadline expired") from None
    if not ok:
        raise value
    return value


class GatewayError(ValueError):
    def __init__(self, code, message, status_code=400):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def _money(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError("cost must be a finite nonnegative number")
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("cost must be a finite nonnegative number") from error
    if not result.is_finite() or result < 0:
        raise ValueError("cost must be a finite nonnegative number")
    return result


# t90u authorizes one fresh attempt after the verified official balance top-up.
PERSONAMEM_TOPUP_CALL = "abd3b625f57941b5bc59c1280d9c1412"
PERSONAMEM_TOPUP_UPPER = Decimal("0.3049152")


def personamem_topup_completion(event):
    context = event.get("context", {})
    return (event.get("call_id") == PERSONAMEM_TOPUP_CALL
            and context.get("dataset") == PERSONAMEM_DATASET
            and context.get("run_id") == "personamem-v1-32k-full"
            and context.get("method") == "ours" and context.get("stage") == "ingestion"
            and context.get("group", "").endswith(":169") and context.get("unit_id") == "0:0"
            and event.get("provider") == "deepseek" and event.get("origin") == DEEPSEEK_URL
            and event.get("endpoint") == DEEPSEEK_PATH and event.get("model") == OFFICIAL_SETTINGS["name"]
            and event.get("http_status") == 402 and event.get("failure") == "upstream_http_error"
            and event.get("cost_status") == "unknown"
            and event.get("stop_reason") == "week1_deepseek_billing_unknown"
            and all(event.get(key) is None for key in ("actual_cost_usd", "usage", "request_id", "upstream_error"))
            and event.get("cost_quoted_upper_usd") == float(PERSONAMEM_TOPUP_UPPER))


PERSONAMEM_CAP_INCREMENTS = {1: 11, 11: 12}
PERSONAMEM_INCREMENT_EVENT = "personamem-experiment-increment-authorized"
PERSONAMEM_INCREMENT_AUDIT = "experiment-authorization-increments.jsonl"
PERSONAMEM_SETTLEMENT = "personamem-experiment-conservative-settlement"
PERSONAMEM_SETTLEMENT_CALL = "9e2f5a99b157444992b6b14f525bfc48"
PERSONAMEM_SETTLEMENT_UPPER = Decimal("0.3049152")
PERSONAMEM_SETTLEMENT_CONTEXT = {
    "run_id": PERSONAMEM_PILOT,
    "dataset": PERSONAMEM_DATASET,
    "method": "ours",
    "stage": "ingestion",
    "group": "2:1621543a17bd464feaf4ba73d83d579d0160987536bde8725ac29131ecf235c3:106",
    "task_id": "build:ours:86c231de1c11f2f3ef8a9b27de1896b79133e1c5d2fe5f92a2a73e5e94634843",
    "unit_id": "0:0",
}


PERSONAMEM_ESTIMATE_SETTLEMENT = "personamem-experiment-estimate-settlement"
PERSONAMEM_ESTIMATE_UPPER = Decimal("0.0216576")
PERSONAMEM_ESTIMATE_EVIDENCE = {
    "9bd52a214c0c412ca87d9ec0060282d4": (
        "1:0", "2026-11-25T04:21:17.524811+00:00", "2026-11-25T04:25:36.906039+00:00"),
    "320d500040ea41109219a9a170f9b00d": (
        "3:0", "2026-11-25T04:29:14.736194+00:00", "2026-11-25T04:33:43.953384+00:00"),
}
PERSONAMEM_SETTLEMENT_AMOUNTS = {
    PERSONAMEM_SETTLEMENT_CALL: PERSONAMEM_SETTLEMENT_UPPER,
    **dict.fromkeys(PERSONAMEM_ESTIMATE_EVIDENCE, PERSONAMEM_ESTIMATE_UPPER),
}
PERSONAMEM_ESTIMATE_CONTEXT = {
    **PERSONAMEM_SETTLEMENT_CONTEXT,
    "group": "2:1621543a17bd464feaf4ba73d83d579d0160987536bde8725ac29131ecf235c3:112",
    "task_id": "build:ours:e86ca617985690705d7cc065275809070b4f7cf87ea76d8f44d0659c2d2a89c5",
    "question_id": "history",
}


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _table_state(value):
    """Lossless, readable column encoding for repeated evidence records.

    Only homogeneous object arrays become tables. Nested values and row order
    are preserved, including explicit nulls and empty arrays.
    """
    if isinstance(value, dict):
        if set(value) in ({"columns", "rows"}, {"literal_object"}):
            return {"literal_object": [[key, _table_state(item)] for key, item in value.items()]}
        return {key: _table_state(item) for key, item in value.items()}
    if isinstance(value, list):
        if (len(value) > 1 and all(isinstance(item, dict) for item in value)
                and all(list(item) == list(value[0]) for item in value)):
            return {"columns": list(value[0]),
                    "rows": [[_table_state(item[key]) for key in value[0]] for item in value]}
        return [_table_state(item) for item in value]
    return value


def _compact_evidence(state):
    return {"encoding": "Lossless JSON tables: objects with columns and rows represent an array of "
                        "records; zip each row with columns in order. Objects with literal_object contain "
                        "literal key/value pairs. Decode recursively. All evidence values are unchanged.",
            "evidence": _table_state(state)}


def _existing_budget_summary(directory):
    summary_path = directory / "budget-summary.json"
    ledger = directory / "api-ledger.jsonl"
    checkpoints = directory / "api-call-checkpoints.sqlite3"
    if not summary_path.is_file() or not ledger.is_file() or not ledger.stat().st_size or not checkpoints.is_file():
        raise ValueError("existing shared budget files are required")
    return json.loads(summary_path.read_text())


def verify_existing_budget(directory, budget, normal, minimum=0):
    summary = _existing_budget_summary(directory)
    if (_money(summary["budget_usd"]) != _money(budget)
            or _money(summary["normal_limit_usd"]) != _money(normal)
            or summary.get("stopped")
            or _money(summary["committed_upper_usd"]) + _money(minimum) > _money(normal)
            or _money(summary["committed_upper_usd"]) >= _money(normal)):
        raise ValueError("existing shared budget is stopped, exhausted, or has different limits")
    return _money(summary["committed_upper_usd"])


class Gateway:
    def __init__(self, api_key, run_dir, budget_usd=20, normal_limit=18, *, transport=None,
                 attempt_deadline_seconds=180, retry_uncertain=False,
                 deepseek_key=None, require_existing_budget=False, campaign=None, deepseek_build_methods=(), personamem_receipt=None):
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("gateway requires the real API key")
        if not math.isfinite(attempt_deadline_seconds) or attempt_deadline_seconds <= 0:
            raise ValueError("attempt deadline must be positive and finite")
        self.attempt_deadline_seconds = attempt_deadline_seconds
        self.local_request_timeout = MAX_CALL_ATTEMPTS * (attempt_deadline_seconds + BACKOFF_MAX_SECONDS * 1.2) + 60
        self._api_key = api_key
        self._deepseek_build_methods = frozenset(deepseek_build_methods)
        if self._deepseek_build_methods - BUILD_TOKENS.keys():
            raise ValueError("unsupported official build method")
        if self._deepseek_build_methods and not deepseek_key:
            raise ValueError("official build requires DEEPSEEK_API_KEY")
        self._deepseek_key = deepseek_key
        self._minimum_headroom = max(
            (deepseek_upper(BUILD_TOKENS[method]) for method in self._deepseek_build_methods),
            default=UPPER if deepseek_key else Decimal(0))
        personamem = personamem_receipt is not None
        if personamem and (campaign is not None or require_existing_budget or not deepseek_key
                           or set(deepseek_build_methods) != set(PERSONAMEM_METHODS)
                           or budget_usd not in (1, *PERSONAMEM_CAP_INCREMENTS.values())
                           or normal_limit != budget_usd or retry_uncertain):
            raise ValueError("PersonaMem requires the isolated experiment gateway and fail-closed billing")
        if personamem and (
                personamem_receipt["experiment"] != PERSONAMEM_DATASET
                or _money(personamem_receipt["increment_usd"]) != 1
                or _money(personamem_receipt["hard_bound_usd"]) !=
                _money(personamem_receipt["baseline_committed_usd"]) + 1):
            raise ValueError("invalid PersonaMem budget receipt")
        self._personamem = personamem
        self._personamem_receipt = personamem_receipt
        self._restored_personamem_receipt = None
        self._personamem_increment = None
        self._personamem_settlement_reservations = {}
        self._personamem_settlement_completions = {}
        self._personamem_settled = set()
        self.personamem_recovery_tasks = frozenset()
        self._expected_personamem_cap = budget_usd
        self._require_existing_budget = not personamem and (require_existing_budget or deepseek_key is not None)
        if deepseek_key is not None and (not deepseek_key.strip() or deepseek_key == api_key):
            raise ValueError("DeepSeek requires a distinct DEEPSEEK_API_KEY")
        self.run_dir = Path(run_dir)
        self.budget = _money(budget_usd)
        self.normal_limit = _money(normal_limit)
        if self.normal_limit > self.budget:
            raise ValueError("normal limit exceeds hard budget")
        if campaign is not None and (not deepseek_key or self.budget != 20 or self.normal_limit != 18):
            raise ValueError("campaign requires the official route and historical $20/$18 limits")
        self._expected_campaign = campaign
        self._campaign_receipt = None
        self._baseline_reservations = {}
        self._campaign_stops = {}
        self._settlement_reservation = None
        self._settlement_completion = None
        self._conservative_settlements = set()
        self._campaign_active = False
        self.ledger = self.run_dir / "api-ledger.jsonl"
        self._transport = transport
        self._lock = threading.RLock()
        self._request_lock = threading.Lock()
        self._context = {}
        self._ordinal = 0
        self._checkpoints = None
        self._ledger_reservations = set()
        self._ledger_completed = set()
        self._spent = Decimal(0)
        self._reservations = {}
        self._personamem_connection_unknowns = set()
        self._personamem_topup_unknowns = set()
        # The runner opts into conservative retries under the authorized hard cap.
        # Legacy standalone users retain the receipt-based unknown-cost policy.
        self.allow_unconfirmed_costs = retry_uncertain
        self.retry_uncertain = retry_uncertain and campaign is None
        self.stopped = None
        self._last_failure = (None, None)
        self._last_resend_safe = False
        self.url = None
        self._server = self._thread = self._client = self._file_lock = None

    @property
    def base_url(self):
        return self.url + "/api/v1" if self.url else None

    @property
    def spent_usd(self):
        return float(self._spent)

    @property
    def stop_reason(self):
        return self.stopped

    def set_context(self, context):
        # Identifiers only: never accept prompts, headers, arbitrary diagnostics.
        allowed = {"run_id", "method", "dataset", "group", "group_id", "question", "question_id", "id", "stage",
                   "task_id", "unit_id", "protocol_sha256"}
        if not isinstance(context, dict) or set(context) - allowed:
            raise ValueError("gateway context accepts experiment identifiers only")
        if "task_id" in context and any(not context.get(key) for key in
                ("run_id", "task_id", "unit_id", "stage", "protocol_sha256")):
            raise ValueError("checkpointed calls require run, task, unit, stage and protocol identifiers")
        if not self._request_lock.acquire(timeout=self.attempt_deadline_seconds):
            raise AttemptDeadlineExceeded("gateway context lock deadline expired")
        try:
            with self._state_lock():
                self._context = {key: self._redact(str(value)) for key, value in context.items()}
                self._ordinal = 0
        finally:
            self._request_lock.release()

    def summary(self):
        with self._state_lock():
            reserved = sum(self._reservations.values(), Decimal(0))
            committed = self._spent + reserved
            summary = {"spent_usd": float(self._spent), "reserved_usd": float(reserved),
                    "committed_upper_usd": float(committed),
                    "budget_usd": float(self.budget), "normal_limit_usd": float(self.normal_limit),
                    "allow_unconfirmed_costs": self.allow_unconfirmed_costs,
                    "stopped": self.stopped, "ledger": str(self.ledger),
                    "pricing": str(getattr(self, "pricing_path", self.run_dir / "pricing.json"))}
            if self._personamem:
                baseline = _money(self._personamem_receipt["baseline_committed_usd"])
                summary.update(experiment_receipt=self._personamem_receipt,
                               unknown_cost_calls=len(self._reservations),
                               blocking_unknown_cost_calls=len(self._blocking_reservations()),
                               authorized_estimate_spent_usd=float(
                                   PERSONAMEM_ESTIMATE_UPPER
                                   * len(self._personamem_settled.intersection(PERSONAMEM_ESTIMATE_EVIDENCE))),
                               experiment_hard_bound_usd=str(baseline + self.budget),
                               remaining_usd=str(max(Decimal(0), self.budget - committed)),
                               combined_committed_upper_usd=str(baseline + committed))
            return summary

    def _campaign_snapshot(self):
        reserved = sum(self._reservations.values(), Decimal(0))
        return {"increment_usd": "10", "baseline_spent_usd": str(self._spent),
                "baseline_reserved_usd": str(reserved),
                "baseline_committed_usd": str(self._spent + reserved)}

    @staticmethod
    def _campaign_ceiling(receipt):
        return _money(receipt["baseline_committed_usd"]) + _money(receipt["increment_usd"])

    def _campaign_pending(self):
        return self._reservations.keys() - self._baseline_reservations.keys()

    def _check_campaign(self, summary):
        if (_money(summary["budget_usd"]) != 20 or _money(summary["normal_limit_usd"]) != 18
                or summary["stopped"] != "week1_budget_exhausted" or self.stopped != summary["stopped"]):
            raise ValueError("campaign requires the exhausted historical $20/$18 ledger and summary")
        receipt = self._campaign_receipt
        if receipt is None:
            receipt = self._campaign_snapshot()
            for field, baseline in (("spent_usd", "baseline_spent_usd"),
                                    ("reserved_usd", "baseline_reserved_usd"),
                                    ("committed_upper_usd", "baseline_committed_usd")):
                if _money(summary[field]) != _money(receipt[baseline]):
                    raise ValueError("historical ledger and budget summary disagree")
        elif (any(self._reservations.get(call_id) != amount
                  for call_id, amount in self._baseline_reservations.items())
              or self._spent < _money(receipt["baseline_spent_usd"])):
            raise ValueError("historical campaign baseline accounting changed")
        return receipt

    @classmethod
    def personamem_baseline(cls, directory):
        """Read historical commitments without opening a gateway or repairing history."""
        summary = _existing_budget_summary(directory)
        gateway = cls("offline-preview", directory, retry_uncertain=True)
        gateway._restore()
        reserved = sum(gateway._reservations.values(), Decimal(0))
        committed = gateway._spent + reserved
        if (summary["budget_usd"] != 20 or summary["normal_limit_usd"] != 18
                or summary["stopped"] != "week1_budget_exhausted" or gateway.stopped != summary["stopped"]
                or (gateway._campaign_receipt is not None and gateway._campaign_pending())
                or gateway._campaign_stops):
            raise ValueError("PersonaMem requires the exhausted historical ledger with no unsettled answer campaign")
        for field, amount in (("spent_usd", gateway._spent), ("reserved_usd", reserved),
                              ("committed_upper_usd", committed)):
            if _money(summary[field]) != amount:
                raise ValueError("historical ledger and budget summary disagree")
        database = (directory / "api-call-checkpoints.sqlite3").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(database, uri=True)) as checkpoints:
            for call_id, completed in checkpoints.execute("SELECT call_id, completed_json FROM calls"):
                if call_id not in gateway._ledger_reservations or completed and call_id not in gateway._ledger_completed:
                    raise ValueError("historical checkpoint differs from shared ledger")
        receipt = {"baseline_spent_usd": str(gateway._spent), "baseline_reserved_usd": str(reserved),
                   "baseline_committed_usd": str(committed)}
        return receipt

    def _personamem_increment_fields(self, new_cap):
        receipt = self._personamem_receipt
        return {
            "event": PERSONAMEM_INCREMENT_EVENT,
            "receipt": receipt,
            "previous_increment_usd": str(self.budget),
            "added_usd": str(new_cap - self.budget),
            "new_increment_usd": str(new_cap),
            **{key: receipt[key] for key in ("baseline_spent_usd", "baseline_reserved_usd",
                                             "baseline_committed_usd")},
            "new_hard_bound_usd": str(_money(receipt["baseline_committed_usd"]) + new_cap),
            "experiment_spent_usd": str(self._spent),
            "experiment_reserved_usd": str(sum(self._reservations.values(), Decimal(0))),
            "authorization": "confirm-experiment-budget",
        }

    def _check_personamem_increment_audit(self, *, finish_authorization=False):
        path = self.run_dir / PERSONAMEM_INCREMENT_AUDIT
        if path.is_symlink():
            raise ValueError("PersonaMem increment audit must be isolated")
        expected = "".join(_encoded(event) + "\n" for event in self._personamem_increment or ()).encode()
        actual = path.read_bytes() if path.exists() else b""
        if actual == expected:
            return
        if finish_authorization and expected and expected.startswith(actual):
            # The ledger is authoritative. A repeated authorize command can
            # finish an interrupted audit append using the original event.
            with path.open("ab") as stream:
                stream.write(expected[len(actual):])
                stream.flush()
                os.fsync(stream.fileno())
            descriptor = os.open(self.run_dir, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            return
        raise ValueError("PersonaMem increment audit differs from the isolated ledger")

    @classmethod
    def personamem_accounting(cls, directory, receipt, *, authorize_cap=None):
        """Replay isolated accounting without starting a gateway or opening model routes.

        The caller holds the historical writer lock. Authorization also holds
        the isolated writer lock while appending the event and audit.
        """
        gateway = cls("offline-personamem-accounting", directory, 1, 1,
                      deepseek_key="offline-personamem-validation", deepseek_build_methods=PERSONAMEM_METHODS,
                      personamem_receipt=receipt)
        if authorize_cap is None:
            gateway._restore()
            gateway._check_personamem_increment_audit()
            if gateway._restored_personamem_receipt is None and any(
                    (directory / name).exists() for name in
                    ("api-ledger.jsonl", "api-call-checkpoints.sqlite3", "budget-summary.json")):
                raise ValueError("PersonaMem accounting exists without its frozen receipt")
            return gateway.budget
        with (directory / "gateway.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            gateway._restore()
            if gateway._restored_personamem_receipt is None:
                raise ValueError("PersonaMem increment requires the founding isolated ledger")
            next_cap = PERSONAMEM_CAP_INCREMENTS.get(gateway.budget)
            if authorize_cap not in PERSONAMEM_CAP_INCREMENTS.values():
                raise ValueError("invalid PersonaMem increment cap")
            if authorize_cap > gateway.budget and authorize_cap != next_cap:
                raise ValueError("PersonaMem USD 12 requires the existing USD 11 increment authorization")
            gateway._check_personamem_increment_audit(finish_authorization=True)
            if authorize_cap > gateway.budget:
                gateway._check_personamem_checkpoint_accounting()
                with gateway.ledger.open("rb") as stream:
                    stream.seek(-1, os.SEEK_END)
                    if stream.read(1) != b"\n":
                        raise ValueError("PersonaMem ledger must end at a complete JSONL record")
                event = gateway._personamem_increment_fields(next_cap)
                gateway._append(event)
                gateway._apply_personamem_increment(event)
                gateway._check_personamem_increment_audit(finish_authorization=True)
            gateway._check_unresolved_reservations()
            gateway._save_summary()
            return gateway.summary()

    def _apply_personamem_increment(self, event):
        new_cap = PERSONAMEM_CAP_INCREMENTS.get(self.budget)
        if (self._restored_personamem_receipt is None or new_cap is None
                or {key: value for key, value in event.items() if key != "timestamp"}
                != self._personamem_increment_fields(new_cap)
                or not isinstance(event.get("timestamp"), str)):
            raise ValueError("invalid PersonaMem ledger increment authorization")
        self._personamem_increment = (self._personamem_increment or ()) + (event,)
        self.budget = self.normal_limit = Decimal(new_cap)
        if self.stopped == "week1_budget_exhausted":
            self.stopped = None

    def _check_personamem_checkpoint_accounting(self, settlement_call=None):
        path = self.run_dir / "api-call-checkpoints.sqlite3"
        if path.is_symlink():
            raise ValueError("PersonaMem checkpoints must be isolated")
        if not path.exists():
            if settlement_call in PERSONAMEM_ESTIMATE_EVIDENCE:
                raise ValueError("PersonaMem estimate settlement requires checkpoint evidence")
            return
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            estimate = settlement_call in PERSONAMEM_ESTIMATE_EVIDENCE
            found = False
            for call_id, reserved, completed, state, status, response in db.execute(
                    "SELECT call_id, reservation_json, completed_json, state, status_code, response_json FROM calls"):
                if (call_id not in self._ledger_reservations
                        or completed and call_id not in self._ledger_completed):
                    raise ValueError("PersonaMem checkpoint differs from the isolated ledger")
                if call_id == PERSONAMEM_SETTLEMENT_CALL or (estimate and call_id == settlement_call):
                    ledger_completion = self._personamem_settlement_completions.get(call_id, {})
                    if not completed or json.loads(completed) != self._checkpoint_payload(ledger_completion):
                        raise ValueError("PersonaMem settlement checkpoint differs from the isolated ledger")
                    if estimate and call_id == settlement_call:
                        reservation = self._personamem_settlement_reservations.get(call_id, {})
                        if (json.loads(reserved) != self._checkpoint_payload(reservation)
                                or (state, status, response) != ("uncertain", None, None)):
                            raise ValueError("PersonaMem estimate differs from its active checkpoint")
                        found = True
            if estimate and not found:
                # Retries archive metadata for the superseded attempt and keep its
                # full reservation and completion in the ledger.
                attempts = db.execute(
                    "SELECT scope, state, status_code, failure FROM call_attempts WHERE call_id=?",
                    (settlement_call,)).fetchone()
                completion = self._personamem_settlement_completions.get(settlement_call, {})
                if (attempts is None or json.loads(attempts[0]) != completion.get("context")
                        or attempts[1:] != ("uncertain", None, "AttemptDeadlineExceeded")):
                    raise ValueError("PersonaMem estimate settlement lacks matching archived checkpoint evidence")

    @staticmethod
    def _checkpoint_payload(event):
        return {key: value for key, value in event.items() if key not in {"event", "timestamp"}}

    @classmethod
    def _settle_personamem_call(cls, directory, receipt, call_id):
        """Publish a pinned settlement while the caller holds the historical lock."""
        gateway = cls("offline-personamem-settlement", directory, 1, 1,
                      deepseek_key="offline-personamem-validation", deepseek_build_methods=PERSONAMEM_METHODS,
                      personamem_receipt=receipt)
        if any((directory / name).is_symlink() for name in
               ("gateway.lock", "api-ledger.jsonl", "budget-summary.json")):
            raise ValueError("PersonaMem settlement requires isolated accounting files")
        with (directory / "gateway.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            original = gateway.ledger.read_bytes()
            gateway._restore_events(original.splitlines())
            gateway._check_personamem_increment_audit()
            if gateway.budget != 11:
                raise ValueError("PersonaMem settlement requires the authorized $11 cap")
            gateway._check_personamem_checkpoint_accounting(call_id)
            already_settled = call_id in gateway._personamem_settled
            fields = gateway._personamem_settlement_fields(call_id)
            if not already_settled:
                event = {**fields,
                         "timestamp": datetime.now(timezone.utc).isoformat()}
                gateway._apply_personamem_settlement(event)
                gateway._publish_settlement(original, event)
            # The ledger is authoritative. A repeat can finish a summary refresh
            # interrupted after the ledger was published.
            descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            gateway._check_unresolved_reservations()
            gateway._save_summary()
            spend_field = ("conservative_spent_usd" if call_id == PERSONAMEM_SETTLEMENT_CALL
                           else "authorized_estimate_usd")
            return {"call_id": call_id, "status": "already_settled" if already_settled else "settled",
                    spend_field: fields[spend_field], **gateway.summary()}

    def _personamem_settlement_fields(self, call_id):
        amount = str(PERSONAMEM_SETTLEMENT_AMOUNTS[call_id])
        if call_id in PERSONAMEM_ESTIMATE_EVIDENCE:
            return {"event": PERSONAMEM_ESTIMATE_SETTLEMENT, "call_id": call_id,
                    "authorization": "operator-confirmed", "cost_status": "authorized_estimate",
                    "cost_quoted_upper_usd": amount, "authorized_estimate_usd": amount, "actual_cost_usd": None}
        return {"event": PERSONAMEM_SETTLEMENT, "call_id": PERSONAMEM_SETTLEMENT_CALL,
                "authorization": "operator-confirmed", "cost_status": "authorized_conservative_upper",
                "cost_quoted_upper_usd": amount, "conservative_spent_usd": amount, "actual_cost_usd": None}

    def _apply_personamem_settlement(self, event):
        call_id = event["call_id"]
        amount = PERSONAMEM_SETTLEMENT_AMOUNTS.get(call_id)
        completed = self._personamem_settlement_completions.get(call_id, {})
        reservation = self._personamem_settlement_reservations.get(call_id, {})
        if (not self._personamem or self._personamem_increment is None or amount is None
                or call_id in self._personamem_settled
                or {key: value for key, value in event.items() if key != "timestamp"}
                != self._personamem_settlement_fields(call_id) or not isinstance(event.get("timestamp"), str)
                or self._reservations.get(call_id) != amount):
            raise ValueError("call is not the authorized unknown reserved PersonaMem extraction attempt")
        if call_id in PERSONAMEM_ESTIMATE_EVIDENCE:
            self._check_personamem_estimate(call_id, reservation, completed)
        else:
            self._check_official_personamem_settlement(reservation, completed)
        self._spent += self._reservations.pop(call_id)
        self._personamem_settled.add(call_id)
        if not self._blocking_reservations() and self.stopped in ("week1_deepseek_billing_unknown", "week1_cost_unknown"):
            self.stopped = None

    def _check_official_personamem_settlement(self, reservation, completed):
        if (not self._personamem_timeout(completed)
                or not {"http_status", "actual_cost_usd", "usage", "request_id"} <= completed.keys()
                or completed.get("failure") != "AttemptDeadlineExceeded"
                or completed.get("stop_reason") != "week1_deepseek_billing_unknown"):
            raise ValueError("call is not the authorized unknown reserved PersonaMem extraction attempt")
        for source in (reservation, completed):
            context = source.get("context")
            if (source.get("provider") != "deepseek" or source.get("origin") != DEEPSEEK_URL
                    or source.get("endpoint") != DEEPSEEK_PATH or source.get("model") != OFFICIAL_SETTINGS["name"]
                    or _money(source.get("cost_quoted_upper_usd")) != PERSONAMEM_SETTLEMENT_UPPER
                    or "answer_campaign" in source or not isinstance(context, dict)
                    or any(context.get(key) != value for key, value in PERSONAMEM_SETTLEMENT_CONTEXT.items())):
                raise ValueError("call is not the authorized unknown reserved PersonaMem extraction attempt")

    def _check_personamem_estimate(self, call_id, reservation, completed):
        unit, reserved_at, completed_at = PERSONAMEM_ESTIMATE_EVIDENCE[call_id]
        context = {**PERSONAMEM_ESTIMATE_CONTEXT, "unit_id": unit}
        null_fields = ("http_status", "actual_cost_usd", "usage", "request_id",
                       "resolved_model", "upstream_error", "stop_reason")
        if (completed.get("cost_status") != "unknown"
                or completed.get("failure") != "AttemptDeadlineExceeded"
                or any(key not in completed or completed[key] is not None for key in null_fields)
                or completed.get("context") != reservation.get("context")):
            raise ValueError("call is not the authorized PersonaMem OpenRouter timeout")
        for source, timestamp in ((reservation, reserved_at), (completed, completed_at)):
            source_context = source.get("context")
            if ({"provider", "origin", "answer_campaign"}.intersection(source)
                    or source.get("endpoint") != "/api/v1/chat/completions"
                    or source.get("model") != GPT_MODEL or source.get("timestamp") != timestamp
                    or _money(source.get("cost_quoted_upper_usd")) != PERSONAMEM_ESTIMATE_UPPER
                    or not isinstance(source_context, dict)
                    or any(source_context.get(key) != value for key, value in context.items())):
                raise ValueError("call is not the authorized PersonaMem OpenRouter timeout")

    @classmethod
    def campaign_preflight(cls, directory):
        """Read-only preview. Gateway entry revalidates under the shared writer lock."""
        summary = _existing_budget_summary(directory)
        gateway = cls("offline-preview", directory, retry_uncertain=True)
        gateway._restore()
        receipt = gateway._check_campaign(summary)
        hard_bound = gateway._campaign_ceiling(receipt)
        remaining = hard_bound - gateway._spent - sum(gateway._reservations.values())
        result = {"receipt": receipt, "hard_bound_usd": str(hard_bound),
                  "remaining_usd": str(max(Decimal(0), remaining)),
                  "non_campaign_stopped": "week1_budget_exhausted"}
        if gateway._campaign_stops or (gateway._campaign_receipt is not None and gateway._campaign_pending()):
            result.update(unsettled=True, budget_blocker="campaign has an unsettled call or billing stop")
        elif remaining < UPPER:
            result["budget_blocker"] = "remaining campaign budget cannot reserve an official attempt"
        return result

    @classmethod
    def settle_campaign_call(cls, directory, call_id, confirmed_upper_usd, *, authorize=False):
        """Record the explicitly authorized conservative charge without opening a gateway."""
        amount = _money(confirmed_upper_usd)
        if (authorize is not True or call_id != AUTHORIZED_SETTLEMENT_CALL
                or amount != AUTHORIZED_SETTLEMENT_UPPER):
            raise ValueError("settlement requires the authorized call ID, quoted upper and explicit authorization")

        gateway = cls("offline-settlement", directory, retry_uncertain=True)
        with (gateway.run_dir / "gateway.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            summary = _existing_budget_summary(directory)
            original = gateway.ledger.read_bytes()
            gateway._restore_events(original.splitlines())
            receipt = gateway._check_campaign(summary)
            already_settled = call_id in gateway._conservative_settlements
            if not already_settled:
                event = {"event": CONSERVATIVE_SETTLEMENT, "call_id": call_id,
                         "cost_quoted_upper_usd": str(amount), "conservative_spent_usd": str(amount),
                         "actual_cost_usd": None, "authorization": "operator-confirmed",
                         "answer_campaign": receipt,
                         "timestamp": datetime.now(timezone.utc).isoformat()}
                gateway._apply_conservative_settlement(event)
                gateway._publish_settlement(original, event)
            # Also sync an existing event so a retry can finish after an interrupted publish.
            directory_fd = os.open(gateway.run_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
            return {"call_id": call_id, "status": "already_settled" if already_settled else "settled",
                    "conservative_spent_usd": str(amount)}

    def _apply_conservative_settlement(self, event):
        call_id = event["call_id"]
        amount = _money(event["conservative_spent_usd"])
        reservation = self._settlement_reservation or {}
        completed = self._settlement_completion or {}
        if (call_id != AUTHORIZED_SETTLEMENT_CALL or amount != AUTHORIZED_SETTLEMENT_UPPER
                or _money(event["cost_quoted_upper_usd"]) != amount
                or event["authorization"] != "operator-confirmed" or event["actual_cost_usd"] is not None
                or self._campaign_receipt is None or event["answer_campaign"] != self._campaign_receipt
                or call_id not in self._campaign_pending() or self._reservations[call_id] != amount
                or self._campaign_stops.get(call_id) != "week1_campaign_unsettled"
                or completed.get("cost_status") != "unknown" or completed.get("actual_cost_usd") is not None
                or completed.get("failure") != "AttemptDeadlineExceeded"
                or any(completed.get(key) is not None for key in ("http_status", "usage", "request_id"))):
            raise ValueError("call is not the authorized unknown reserved campaign attempt")
        for source in (reservation, completed):
            context = source.get("context", {})
            if (source.get("answer_campaign") != self._campaign_receipt
                    or source.get("provider") != "deepseek" or source.get("endpoint") != DEEPSEEK_PATH
                    or source.get("model") != OFFICIAL_SETTINGS["name"]
                    or _money(source.get("cost_quoted_upper_usd")) != amount
                    or any(context.get(key) != value for key, value in AUTHORIZED_SETTLEMENT_CONTEXT.items())):
                raise ValueError("call is not the authorized unknown reserved campaign attempt")
        self._spent += self._reservations.pop(call_id)
        del self._campaign_stops[call_id]
        self._conservative_settlements.add(call_id)

    def _publish_settlement(self, original, event):
        # Publish the old bytes plus one complete event under the shared writer lock.
        # Readers opening the path see either the old ledger or the complete new ledger.
        stream = tempfile.NamedTemporaryFile(dir=self.run_dir, prefix=".settlement-", delete=False)
        staged = Path(stream.name)
        try:
            with stream:
                os.fchmod(stream.fileno(), self.ledger.stat().st_mode & 0o777)
                stream.write(original)
                if original and not original.endswith(b"\n"):
                    stream.write(b"\n")
                stream.write((_encoded(event) + "\n").encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            staged.replace(self.ledger)
        finally:
            staged.unlink(missing_ok=True)

    def _enter_campaign(self, summary):
        receipt = self._check_campaign(summary)
        if receipt != self._expected_campaign:
            raise ValueError("campaign authorization changed since preflight")
        if self._campaign_stops or (self._campaign_receipt is not None and self._campaign_pending()):
            raise ValueError("campaign has an unsettled call or billing stop")
        if self._campaign_receipt is None:
            self._append({"event": "official-answer-campaign-authorized", "receipt": receipt})
            self._campaign_receipt = receipt
            self._baseline_reservations = self._reservations.copy()
        self._campaign_active = True
        self.stopped = None

    def _redact(self, value):
        if self._deepseek_key:
            value = value.replace(self._deepseek_key, "[REDACTED]")
        return value.replace(self._api_key, "[REDACTED]")

    def _append(self, event):
        event["timestamp"] = datetime.now(timezone.utc).isoformat()
        with self.ledger.open("a", encoding="utf-8") as stream:
            stream.write(self._redact(_encoded(event)) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _save_summary(self):
        path = self.run_dir / "budget-summary.json"
        summary = self.summary()
        if self._campaign_active:
            summary["stopped"] = "week1_budget_exhausted"
        stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.run_dir,
                                             prefix=".budget-summary-", delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                stream.write(_encoded(summary) + "\n")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def _restore(self, *, defer_personamem_check=False):
        if self._personamem:
            self.budget = self.normal_limit = Decimal(1)
        if not self.ledger.exists():
            return
        with self.ledger.open(encoding="utf-8") as stream:
            self._restore_events(stream)
        if not (self._personamem and defer_personamem_check):
            self._check_unresolved_reservations()

    def _blocking_reservations(self):
        return self._reservations.keys() - self._personamem_connection_unknowns - self._personamem_topup_unknowns

    def _check_unresolved_reservations(self):
        if self._personamem:
            if self.stopped is None and self._blocking_reservations():
                self.stopped = "week1_cost_unknown"
        elif self._reservations and not self.allow_unconfirmed_costs and self._campaign_receipt is None:
            self.stopped = "week1_cost_unknown"

    def _restore_events(self, stream):
        for line in stream:
            event = json.loads(line)  # A corrupt ledger fails closed, never resets spending.
            if event["event"] == "personamem-experiment-authorized":
                if (self._restored_personamem_receipt is not None or not self._personamem
                        or event["receipt"] != self._personamem_receipt or self._ledger_reservations):
                    raise ValueError("invalid PersonaMem ledger authorization")
                self._restored_personamem_receipt = event["receipt"]
            elif event["event"] == PERSONAMEM_INCREMENT_EVENT:
                self._apply_personamem_increment(event)
            elif event["event"] == "official-answer-campaign-authorized":
                if (self._personamem or self._campaign_receipt is not None or self.stopped != "week1_budget_exhausted"
                        or event["receipt"] != self._campaign_snapshot()):
                    raise ValueError("invalid official answer campaign receipt")
                self._campaign_receipt = event["receipt"]
                self._baseline_reservations = self._reservations.copy()
            elif event["event"] == "reservation":
                if event["call_id"] == AUTHORIZED_SETTLEMENT_CALL:
                    self._settlement_reservation = event
                if self._personamem and event["call_id"] in PERSONAMEM_SETTLEMENT_AMOUNTS:
                    if event["call_id"] in self._personamem_settlement_reservations:
                        raise ValueError("duplicate PersonaMem settlement reservation")
                    self._personamem_settlement_reservations[event["call_id"]] = event
                self._ledger_reservations.add(event["call_id"])
                if event["call_id"] not in self._ledger_completed:
                    self._reservations[event["call_id"]] = _money(event["cost_quoted_upper_usd"])
            elif event["event"] == "completed":
                if self._personamem and event["call_id"] in PERSONAMEM_SETTLEMENT_AMOUNTS:
                    if event["call_id"] in self._personamem_settlement_completions:
                        raise ValueError("duplicate PersonaMem settlement completion")
                    self._personamem_settlement_completions[event["call_id"]] = event
                if event["call_id"] in self._ledger_completed:
                    continue
                if event["call_id"] == AUTHORIZED_SETTLEMENT_CALL:
                    self._settlement_completion = event
                self._ledger_completed.add(event["call_id"])
                actual = event.get("actual_cost_usd")
                if actual is not None:
                    self._spent += _money(actual)
                    self._reservations.pop(event["call_id"], None)
                elif uncharged(event):
                    self._reservations.pop(event["call_id"], None)
                self._restore_completion_stop(event)
            elif event["event"] == CONSERVATIVE_SETTLEMENT:
                self._apply_conservative_settlement(event)
            elif event["event"] in (PERSONAMEM_SETTLEMENT, PERSONAMEM_ESTIMATE_SETTLEMENT):
                self._apply_personamem_settlement(event)
            elif event["event"] == "rejected" and event["code"] == "week1_budget_exhausted":
                if not self._personamem or self.stopped in (None, "week1_budget_exhausted"):
                    self.stopped = event["code"]
            elif event["event"] == "reconciled-zero":
                # Reservation may already be cleared by a prior completed event.
                self._reservations.pop(event["call_id"], None)
                self.stopped = None
            elif event["event"] == "unconfirmed-cost-policy-authorized":
                if self._personamem:
                    raise ValueError("PersonaMem does not allow unknown billing")
                self.allow_unconfirmed_costs = True
                if self.stopped == "week1_cost_unknown":
                    self.stopped = None

    def _open_checkpoints(self):
        self._checkpoints = sqlite3.connect(self.run_dir / "api-call-checkpoints.sqlite3", check_same_thread=False)
        self._checkpoints.row_factory = sqlite3.Row
        self._checkpoints.execute("PRAGMA synchronous=FULL")
        self._checkpoints.execute("""CREATE TABLE IF NOT EXISTS calls (
            scope TEXT NOT NULL, ordinal INTEGER NOT NULL, request_sha256 TEXT NOT NULL,
            call_id TEXT NOT NULL UNIQUE, state TEXT NOT NULL,
            reservation_json TEXT NOT NULL, completed_json TEXT, response_json TEXT,
            status_code INTEGER, PRIMARY KEY (scope, ordinal))""")
        self._checkpoints.execute("""CREATE TABLE IF NOT EXISTS call_attempts (
            scope TEXT NOT NULL, ordinal INTEGER NOT NULL, request_sha256 TEXT NOT NULL,
            call_id TEXT NOT NULL UNIQUE, state TEXT NOT NULL, status_code INTEGER,
            failure TEXT, superseded_at TEXT NOT NULL)""")
        self._checkpoints.commit()
        # SQLite is committed before JSONL. Repair only locally recorded events;
        # recovery never asks an upstream billing or generation endpoint.
        rows = self._checkpoints.execute("SELECT * FROM calls ORDER BY rowid").fetchall()
        if self._personamem:
            for (call_id,) in self._checkpoints.execute("SELECT call_id FROM call_attempts"):
                if call_id not in self._ledger_reservations or call_id not in self._ledger_completed:
                    raise ValueError("PersonaMem retry history is missing from the isolated ledger")
        if self._expected_campaign is not None:
            for row in rows:
                needs_repair = (row["call_id"] not in self._ledger_reservations
                                or row["completed_json"] and row["call_id"] not in self._ledger_completed)
                if needs_repair and json.loads(row["reservation_json"]).get("answer_campaign") != self._expected_campaign:
                    raise ValueError("historical checkpoint differs from shared ledger")
        for row in rows:
            self._record_reservation(json.loads(row["reservation_json"]))
            if row["completed_json"]:
                self._record_completion(json.loads(row["completed_json"]))
        self._checkpoints.execute("UPDATE calls SET state='uncertain' WHERE state='inflight'")
        self._checkpoints.commit()
        if self._expected_campaign is None:
            self._check_unresolved_reservations()
        if self._personamem and self.stopped == "week1_budget_exhausted":
            return
        blocking = self._blocking_reservations()
        if any(row["call_id"] in blocking
               and self._is_official_build_event(json.loads(row["reservation_json"])) for row in rows):
            self.stopped = "week1_deepseek_billing_unknown"

    def _record_reservation(self, event):
        call_id = event["call_id"]
        if call_id in self._ledger_reservations:
            return
        self._append({"event": "reservation", **event})
        self._ledger_reservations.add(call_id)
        if call_id not in self._ledger_completed:
            self._reservations[call_id] = _money(event["cost_quoted_upper_usd"])

    def _record_completion(self, event):
        call_id = event["call_id"]
        if call_id in self._ledger_completed:
            return
        self._append({"event": "completed", **event})
        self._ledger_completed.add(call_id)
        actual = event.get("actual_cost_usd")
        if actual is not None:
            self._spent += _money(actual)
            self._reservations.pop(call_id, None)
        elif uncharged(event):
            self._reservations.pop(call_id, None)
        self._restore_completion_stop(event)

    def _restore_completion_stop(self, event):
        if self._personamem:
            if self._personamem_retryable_timeout(event):
                self._personamem_connection_unknowns.add(event["call_id"])
                return
            if (personamem_topup_completion(event)
                    and self._reservations.get(event["call_id"]) == PERSONAMEM_TOPUP_UPPER):
                self._personamem_topup_unknowns.add(event["call_id"])
                return
            if self.stopped == "week1_budget_exhausted":
                return
        self.stopped = self._restored_stop(event.get("stop_reason"))
        if reason := event.get("campaign_stop_reason"):
            self._campaign_stops[event["call_id"]] = reason
        if self._campaign_active:
            self.stopped = next(iter(self._campaign_stops.values()), None)

    def _restored_stop(self, reason):
        # An unknown cost no longer blocks once every unknown reservation is settled
        # as uncharged or the user authorized conservative reservations.
        if reason == "week1_cost_unknown" and (self.allow_unconfirmed_costs or not self._reservations):
            return None
        return reason

    def _checkpoint_call(self, path, body):
        if "task_id" not in self._context:
            return None, None
        scope = json.dumps(self._context, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        ordinal = self._ordinal
        self._ordinal += 1
        request_sha256 = hashlib.sha256(json.dumps({"path": path, "body": body}, ensure_ascii=False,
                    sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        row = self._checkpoints.execute("SELECT * FROM calls WHERE scope=? AND ordinal=?", (scope, ordinal)).fetchone()
        identity = (scope, ordinal, request_sha256)
        if row is None:
            return identity, None
        probe = json.loads(row["reservation_json"]).get("personamem_region_reprobe")
        eligible = self._personamem_region_reprobe(row)
        if row["request_sha256"] != request_sha256:
            event = json.loads(row["completed_json"] or "{}")
            # A failed HTTP response alone does not prove zero billing.
            safe = self._retryable_state(row, event) and self._safe_to_resend(event, self.retry_uncertain)
            if safe and not (eligible or probe):
                self._supersede(row)
                return identity, None
            raise GatewayError("week1_replay_mismatch", "request differs from the frozen call checkpoint")
        if row["state"] == "completed":
            self._record_completion(json.loads(row["completed_json"]))
            return identity, (row["status_code"], json.loads(row["response_json"]))
        if eligible or self._personamem_topup_retry(row):
            return identity, None  # Archive the refusal atomically with the new reservation.
        if probe and row["state"] == "failed":
            raise GatewayError("week1_upstream_error",
                               f"regional re-probe made a new request ({self._row_failure(row)[1]}); "
                               "call will not be repeated", status_code=row["status_code"] or 400)
        if not probe and (self._may_resend(row) or self._personamem_capped_summary_retry(row)):
            self._supersede(row)
            return identity, None
        if row["state"] == "failed":
            raise GatewayError("week1_upstream_error", f"previous upstream request failed ({self._row_failure(row)[1]}); call will not be repeated",
                               status_code=row["status_code"] or 400)
        raise GatewayError("week1_call_uncertain", "previous request may have been sent; automatic resend is prohibited; "
                           "this checkpoint requires manual review and blocks only this task")

    def _attempts(self, scope, ordinal):
        return self._checkpoints.execute("SELECT COUNT(*) FROM call_attempts WHERE scope=? AND ordinal=?",
                                         (scope, ordinal)).fetchone()[0] + 1

    def _row_failure(self, row):
        completed = json.loads(row["completed_json"]) if row["completed_json"] else {}
        status = completed.get("http_status", row["status_code"])
        failure = completed.get("failure")
        if status == 403 and "region" in str(completed.get("upstream_error", "")).lower():
            failure = "upstream_region_error"
        return status, failure

    @staticmethod
    def _is_official_build_event(event):
        return event.get("provider") == "deepseek" and event.get("context", {}).get("stage") == "ingestion"

    @staticmethod
    def _personamem_timeout(event):
        return (event.get("failure") in PERSONAMEM_TIMEOUT_FAILURES
                and event.get("cost_status") == "unknown"
                and all(event.get(key) is None for key in ("http_status", "actual_cost_usd", "usage", "request_id")))

    @staticmethod
    def _personamem_retryable_timeout(event):
        return event.get("stop_reason") is None and Gateway._personamem_timeout(event)

    @staticmethod
    def _safe_to_resend(event, retry_uncertain=False, *, personamem=False):
        if personamem and Gateway._personamem_retryable_timeout(event):
            return True
        if Gateway._is_official_build_event(event):
            retry_uncertain = False
        return (retry_uncertain and is_transient(event.get("http_status"), event.get("failure"))
                or not event.get("request_id")
                and (event.get("actual_cost_usd") == 0 or uncharged(event)
                     or (event.get("actual_cost_usd") is None and event.get("http_status") is None
                         and event.get("failure") in UNSENT_FAILURES)))

    @staticmethod
    def _retryable_state(row, event, *, personamem=False):
        # Older versions stored even proven-unsent connection errors as uncertain.
        return row["state"] == "failed" or (row["state"] == "uncertain"
            and (not event or is_transient(event.get("http_status"), event.get("failure"), personamem=personamem)))

    def _may_resend(self, row):
        """A checkpointed transient failure may be sent again, within the attempt bound."""
        status, failure = self._row_failure(row)
        if row["state"] == "uncertain" and not json.loads(row["completed_json"] or "{}"):
            failure = "AttemptDeadlineExceeded"
        # Conservative retries retain each superseded reservation, including killed calls.
        event = json.loads(row["completed_json"] or "{}")
        reservation = json.loads(row["reservation_json"])
        retry_uncertain = self.retry_uncertain and not self._is_official_build_event(reservation)
        allowed = (self._retryable_state(row, event, personamem=self._personamem)
                   and is_transient(status, failure, personamem=self._personamem)
                   and (self._safe_to_resend(event, retry_uncertain, personamem=self._personamem)
                        or (retry_uncertain and not event)
                        or row["call_id"] in self._personamem_settled
                        or (self._campaign_active and row["call_id"] in self._conservative_settlements)))
        limit = OFFICIAL_SETTINGS["retries"] + 1 if reservation.get("provider") == "deepseek" else attempt_limit(status)
        return allowed and self._attempts(row["scope"], row["ordinal"]) < limit

    def _personamem_capped_summary_retry(self, row):
        task_id = self._context.get("task_id")
        if (not self._personamem or self._personamem_increment is None or self.stopped
                or self._context.get("run_id") != PERSONAMEM_PILOT
                or self._context.get("dataset") != PERSONAMEM_DATASET
                or self._context.get("method") != "memorybank"
                or self._context.get("unit_id") != "full-history"
                or task_id not in self.personamem_recovery_tasks or task_id not in MEMORYBANK_LENGTH_TASKS
                or not self._context.get("group", "").endswith(":" + MEMORYBANK_LENGTH_TASKS[task_id])
                or row["state"] != "failed" or row["ordinal"] != 1
                or self._attempts(row["scope"], row["ordinal"]) != 1):
            return False
        event = json.loads(row["completed_json"] or "{}")
        # The old validator discarded these billed 200 responses. Keep the
        # original settlement and reserve a fresh attempt for the same request.
        return (event.get("context") == self._context and self._is_official_build_event(event)
                and event.get("http_status") == 200
                and event.get("failure") == "ValueError" and event.get("stop_reason") is None
                and event.get("actual_cost_usd") is not None and row["call_id"] in self._ledger_completed
                and row["call_id"] not in self._reservations
                and event.get("cost_source") == "deepseek.usage_peak_usd_upper"
                and (event.get("usage") or {}).get("completion_tokens") == BUILD_TOKENS["memorybank"])

    def _personamem_topup_retry(self, row):
        if (row["call_id"] not in self._personamem_topup_unknowns
                or row["call_id"] not in self._reservations
                or row["state"] != "failed" or row["status_code"] != 402):
            return False
        event = json.loads(row["completed_json"] or "{}")
        return (event.get("call_id") == row["call_id"] and event.get("context") == self._context
                and personamem_topup_completion(event))

    def _personamem_region_reprobe(self, row):
        return (self._personamem and row["call_id"] in self._ledger_completed
                and row["call_id"] not in self._reservations
                and self._is_pilot_region_refusal(row, json.loads(row["completed_json"] or "{}"), self._context)
                and self._attempts(row["scope"], row["ordinal"]) == attempt_limit(403))

    @staticmethod
    def _is_pilot_region_refusal(row, event, context):
        return (context.get("run_id") == PERSONAMEM_PILOT and context.get("dataset") == PERSONAMEM_DATASET
                and context.get("method") == "ours" and context.get("stage") == "ingestion"
                and row["state"] == "failed" and row["status_code"] == 403 and event.get("context") == context
                and event.get("endpoint") == "/api/v1/chat/completions" and event.get("model") == GPT_MODEL
                and event.get("provider") in (None, "openrouter")
                and event.get("http_status") == 403 and event.get("failure") == "upstream_region_error"
                and event.get("stop_reason") is None and not event.get("personamem_region_reprobe")
                and uncharged(event))

    def _archive_attempt(self, row):
        status, failure = self._row_failure(row)
        self._checkpoints.execute("""INSERT INTO call_attempts
            (scope, ordinal, request_sha256, call_id, state, status_code, failure, superseded_at)
            VALUES (?,?,?,?,?,?,?,?)""", (row["scope"], row["ordinal"], row["request_sha256"], row["call_id"],
            row["state"], status, failure, datetime.now(timezone.utc).isoformat()))
        self._checkpoints.execute("DELETE FROM calls WHERE scope=? AND ordinal=?", (row["scope"], row["ordinal"]))
        return status, failure

    def _supersede(self, row):
        status, failure = self._archive_attempt(row)
        self._checkpoints.commit()
        self._append({"event": "call-resend", "superseded_call_id": row["call_id"], "http_status": status,
                      "failure": failure, "attempt": self._attempts(row["scope"], row["ordinal"]),
                      "context": dict(self._context)})

    def _reserve_checkpoint(self, identity, event, *, superseded=None):
        if identity is not None:
            with self._checkpoints:
                if superseded is not None:
                    self._archive_attempt(superseded)
                self._checkpoints.execute("""INSERT INTO calls
                    (scope, ordinal, request_sha256, call_id, state, reservation_json)
                    VALUES (?, ?, ?, ?, 'inflight', ?)""", (*identity, event["call_id"], self._redact(_encoded(event))))
        self._record_reservation(event)

    def _complete_checkpoint(self, identity, event, result, returnable):
        if identity is not None:
            status = event["http_status"]
            state = "completed" if returnable and status is not None and 200 <= status < 300 else (
                "uncertain" if status is None else "failed")
            self._checkpoints.execute("""UPDATE calls SET state=?, completed_json=?, response_json=?, status_code=?
                WHERE scope=? AND ordinal=?""", (state, self._redact(_encoded(event)),
                    self._redact(_encoded(result)) if state == "completed" else None,
                    200 if state == "completed" else status, identity[0], identity[1]))
            self._checkpoints.commit()
        self._record_completion(event)

    def enable_unconfirmed_cost_policy(self, receipt_path):
        """Keep unknown calls reserved at their full upper bound on user instruction."""
        with self._state_lock():
            receipt_path = Path(receipt_path)
            receipt_bytes = receipt_path.read_bytes()
            receipt = json.loads(receipt_bytes)
            instruction = "你不需要核查费用，你只需要继续实验即可"
            if (receipt.get("scope") != "week1-pilot"
                    or receipt.get("user_instruction") != instruction
                    or _money(receipt.get("budget_usd")) != self.budget
                    or self.budget != Decimal(20)
                    or receipt.get("ledger_sha256") != hashlib.sha256(self.ledger.read_bytes()).hexdigest()):
                raise ValueError("unconfirmed-cost policy requires the user instruction and current budget ledger")
            if self.allow_unconfirmed_costs:
                raise ValueError("unconfirmed-cost policy is already authorized")
            self._append({"event": "unconfirmed-cost-policy-authorized", "scope": receipt["scope"],
                          "user_instruction": instruction, "budget_usd": float(self.budget),
                          "receipt": str(receipt_path),
                          "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest()})
            self.allow_unconfirmed_costs = True
            if self.stopped == "week1_cost_unknown":
                self.stopped = None
            self._save_summary()

    def reconcile_verified_zero(self, receipt_path):
        """Settle one refusal or connection failure after an explicit balance audit."""
        with self._state_lock():
            receipt_path = Path(receipt_path)
            receipt = json.loads(receipt_path.read_text())
            if self.stopped != "week1_cost_unknown" or len(self._reservations) != 1:
                raise ValueError("billing reconciliation requires one unknown request")
            call_id = next(iter(self._reservations))
            ledger_bytes = self.ledger.read_bytes()
            events = [json.loads(line) for line in ledger_bytes.splitlines()]
            completed = next((event for event in reversed(events)
                              if event.get("call_id") == call_id and event["event"] == "completed"), None)
            try:
                audited_at = datetime.fromisoformat(receipt["audited_at"])
                completed_at = datetime.fromisoformat(completed["timestamp"])
                now = datetime.now(timezone.utc)
                delta = _money(receipt["before_remaining_usd"]) - _money(receipt["after_remaining_usd"])
                eligible_failure = (completed["http_status"] == 403
                                    or (completed["http_status"] is None
                                        and completed.get("failure") == "ConnectError"
                                        and receipt.get("failed_request_failure") == "ConnectError"))
                valid = (eligible_failure and not completed.get("request_id")
                         and completed.get("provider") != "deepseek"
                         and completed["actual_cost_usd"] is None
                         and receipt["failed_request_http_status"] == completed["http_status"]
                         and receipt["call_id"] == call_id
                         and receipt["ledger_sha256"] == hashlib.sha256(ledger_bytes).hexdigest()
                         and completed_at <= audited_at <= now
                         and (now - audited_at).total_seconds() <= 300
                         and _money(receipt["account_delta_usd"]) == delta == self._spent
                         and _money(receipt["unexplained_delta_usd"]) == 0
                         and _money(receipt["ledger_confirmed_usd"]) == self._spent)
            except (KeyError, TypeError, ValueError):
                valid = False
            if (not valid
                    or receipt.get("http_status") != 200
                    or receipt.get("request_had_generation_id") is not False
                    or receipt.get("endpoint") != ORIGIN + "/api/v1/key"):
                raise ValueError("billing receipt does not prove the single failed request was uncharged")
            self._append({"event": "reconciled-zero", "call_id": call_id, "actual_cost_usd": 0,
                "cost_source": "account-balance-reconciliation", "receipt": str(receipt_path),
                "receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest()})
            self._reservations.pop(call_id, None)
            self.stopped = None
            self._save_summary()

    def _pricing(self):
        response = wall_clock_call(lambda: self._client.get(MODELS_URL), self.attempt_deadline_seconds)
        response.raise_for_status()
        catalog = response.json()
        if not isinstance(catalog, dict) or not isinstance(catalog.get("data"), list):
            raise ValueError("invalid public model pricing response")
        self.models = {row["id"]: row for row in catalog["data"]
                       if isinstance(row, dict) and row.get("id") in MODEL_PATHS}
        if set(self.models) != set(MODEL_PATHS):
            raise ValueError("required model missing from fresh public pricing")
        for row in self.models.values():
            pricing = row.get("pricing", {})
            _money(pricing["prompt"])
            _money(pricing["completion"])
            _money(pricing.get("request", 0))
            if type(row.get("context_length")) is not int or row["context_length"] <= 0:
                raise ValueError("model pricing has invalid context length")
        snapshot = {"retrieved_at": datetime.now(timezone.utc).isoformat(), "source": MODELS_URL,
                    "currency": "USD", "documentation": SOURCES, "data": list(self.models.values())}
        if self._deepseek_key:
            snapshot["deepseek"] = PRICING
        content = _encoded(snapshot) + "\n"
        self.pricing_sha256 = hashlib.sha256(content.encode()).hexdigest()
        folder = self.run_dir / "pricing"
        folder.mkdir(exist_ok=True)
        self.pricing_path = folder / (self.pricing_sha256 + ".json")
        self.pricing_path.write_text(content, encoding="utf-8")
        (self.run_dir / "pricing.json").write_text(content, encoding="utf-8")

    def _new_client(self):
        transport = self._transport
        if transport is None:
            proxy = getproxies().get("https")
            if proxy_bypass(urlsplit(ORIGIN).hostname):
                proxy = None
            transport = httpx.HTTPTransport(proxy=proxy, retries=0)
        return httpx.Client(transport=transport,
                            timeout=180, follow_redirects=False,
                            headers={"Authorization": "Bearer " + self._api_key})

    def _check_existing_headroom(self, previous_commitment):
        if previous_commitment is None:
            return
        committed = self._spent + sum(self._reservations.values())
        minimum = self._minimum_headroom
        if (self.stopped or committed + minimum > self.normal_limit or committed >= self.normal_limit
                or committed + Decimal("0.000000000001") < previous_commitment):
            raise ValueError("restored shared budget cannot fund new normal calls")

    def __enter__(self):
        if not self._require_existing_budget:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        self._file_lock = (self.run_dir / "gateway.lock").open("a")
        try:
            fcntl.flock(self._file_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            previous_commitment = None
            campaign_summary = None
            if self._expected_campaign is not None:
                campaign_summary = _existing_budget_summary(self.run_dir)
            elif self._require_existing_budget:
                previous_commitment = verify_existing_budget(
                    self.run_dir, self.budget, self.normal_limit, self._minimum_headroom)
            self._restore(defer_personamem_check=True)
            if self._personamem:
                self._check_personamem_increment_audit()
                if self.budget != self._expected_personamem_cap:
                    raise ValueError("PersonaMem gateway cap differs from its authorized increment")
            if self._personamem and self._restored_personamem_receipt is None:
                if any((self.run_dir / name).exists() for name in
                       ("api-ledger.jsonl", "api-call-checkpoints.sqlite3", "budget-summary.json")):
                    raise ValueError("PersonaMem accounting exists without its frozen receipt")
                self._append({"event": "personamem-experiment-authorized", "receipt": self._personamem_receipt})
            if self._campaign_receipt is not None and campaign_summary is None:
                raise ValueError("historical shared budget is exhausted")
            self._check_existing_headroom(previous_commitment)
            self._open_checkpoints()
            if campaign_summary is not None:
                self._enter_campaign(campaign_summary)
            self._check_existing_headroom(previous_commitment)
            self._client = self._new_client()
            self._pricing()
            gateway = self

            class Handler(BaseHTTPRequestHandler):
                def setup(self):
                    self.request.settimeout(gateway.local_request_timeout)
                    super().setup()

                def log_message(self, *_):
                    pass

                def do_POST(self):
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                        if length <= 0 or length > 8_000_000:
                            raise GatewayError("week1_invalid_request", "invalid request length")
                        payload = json.loads(self.rfile.read(length))
                        deadline = self.headers.get("X-Week1-Deadline")
                        deadline = float(deadline) if deadline is not None else None
                        if deadline is not None and not math.isfinite(deadline):
                            raise GatewayError("week1_invalid_request", "invalid local deadline")
                        status, result = gateway._request(self.path, payload, self.headers.get("X-Week1-Retry") == "1", deadline=deadline)
                    except (ValueError, TypeError, AttemptDeadlineExceeded) as error:
                        status, result = getattr(error, "status_code", 408 if isinstance(error, AttemptDeadlineExceeded) else 400), {
                            "error": {"code": getattr(error, "code", "week1_invalid_request"),
                                      "message": gateway._redact(type(error).__name__ + ": " + str(error)), "type": "invalid_request_error"}}
                    data = _encoded(result).encode()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("x-should-retry", "false")
                    self.end_headers()
                    self.wfile.write(data)

            self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            self._server.daemon_threads = True
            self.url = "http://127.0.0.1:" + str(self._server.server_port)
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
            self._save_summary()
            return self
        except Exception:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self._server:
            try:
                wall_clock_call(self._server.shutdown, 5)
            except AttemptDeadlineExceeded:
                pass
            self._server.server_close()
            self._thread.join(timeout=5)
        if self._client:
            try:
                wall_clock_call(self._client.close, min(1, self.attempt_deadline_seconds))
            except AttemptDeadlineExceeded:
                pass
        if self._checkpoints:
            self._checkpoints.close()
        if self._file_lock:
            self._file_lock.close()

    def _prepare(self, path, payload):
        path = urlsplit(path).path
        if path.startswith("/v1/"):
            path = "/api" + path
        if not isinstance(payload, dict):
            raise GatewayError("week1_invalid_request", "request body must be an object")
        body = dict(payload)
        model = body.get("model")
        if MODEL_PATHS.get(model) != path or model not in self.models:
            raise GatewayError("week1_unpriced_model", "model or endpoint is not part of this experiment")
        if any(key in body for key in ("models", "route", "plugins", "web_search_options", "service_tier",
                                       "reasoning", "audio", "modalities", "prediction", "transforms")):
            raise GatewayError("week1_unbounded_request", "request enables unpriced routing or extra services")
        if body.get("stream") or body.get("n", 1) != 1:
            raise GatewayError("week1_unbounded_request", "only one non-streaming result is supported")
        row = self.models[model]
        context = row["context_length"]
        pricing = row["pricing"]
        prompt_price = _money(pricing["prompt"])
        completion_price = _money(pricing["completion"])
        request_price = _money(pricing.get("request", 0))
        output = 0
        count = 1
        if path.endswith("chat/completions"):
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                raise GatewayError("week1_invalid_request", "messages are required")
            for message in messages:
                if not isinstance(message, dict):
                    raise GatewayError("week1_invalid_request", "invalid message")
                content = message.get("content")
                if isinstance(content, list) and any(not isinstance(part, dict) or part.get("type") != "text" for part in content):
                    raise GatewayError("week1_unbounded_request", "only text evidence is priced")
                if content is not None and not isinstance(content, (str, list)):
                    raise GatewayError("week1_invalid_request", "invalid message content")
            output = body.get("max_completion_tokens", body.get("max_tokens", 4096))
            if type(output) is not int or output <= 0:
                raise GatewayError("week1_invalid_request", "max completion tokens must be a positive integer")
            output = min(output, 4096)
            body.pop("max_completion_tokens", None)
            body["max_tokens"] = output
            body["temperature"] = 0
            estimated = len(tiktoken.get_encoding("o200k_base").encode(_encoded(body), disallowed_special=())) + 256 + 16 * len(messages)
            if estimated + output > context:
                raise GatewayError("week1_input_too_long", "input exceeds frozen model context; history will not be truncated")
        elif path.endswith("embeddings"):
            inputs = body.get("input")
            inputs = [inputs] if isinstance(inputs, str) else inputs
            if not isinstance(inputs, list) or not inputs or any(not isinstance(item, str) or not item for item in inputs):
                raise GatewayError("week1_invalid_request", "embedding input must contain nonempty text strings")
            encoding = tiktoken.get_encoding("cl100k_base")
            counts = [len(encoding.encode(item, disallowed_special=())) for item in inputs]
            if any(size > context for size in counts) or sum(counts) > 300_000:
                raise GatewayError("week1_input_too_long", "embedding input exceeds token limit; history will not be truncated")
            count = len(inputs)
            estimated = sum(counts)
            body["dimensions"] = 1024
            body["encoding_format"] = "float"
        else:
            questions = body.get("questions")
            if not isinstance(questions, dict) or not questions or "state" not in body:
                raise GatewayError("week1_invalid_request", "decisions require state and named questions")
            # Jev has a different tokenizer. Byte counts are a conservative local
            # length check; the quote uses the documented whole 64k token budget.
            state_bytes = len(_encoded(body["state"]).encode())
            question_bytes = [len(_encoded(question).encode()) + len(key.encode()) + 64 for key, question in questions.items()]
            estimated = state_bytes + sum(question_bytes) + 256
            if estimated > min(context, 64000) or state_bytes + max(question_bytes) + 256 > 32000:
                # Remove JSON formatting whitespace only when needed. Keep already
                # checkpointed requests byte-identical and preserve every evidence value.
                if isinstance(body["state"], str):
                    try:
                        body["state"] = _encoded(json.loads(body["state"]))
                    except (ValueError, TypeError):
                        pass
                state_bytes = len(_encoded(body["state"]).encode())
                estimated = state_bytes + sum(question_bytes) + 256
                if estimated > min(context, 64000) or state_bytes + max(question_bytes) + 256 > 32000:
                    try:
                        state = json.loads(body["state"]) if isinstance(body["state"], str) else body["state"]
                        compact = _encoded(_compact_evidence(state))
                        if len(_encoded(compact).encode()) < state_bytes:
                            body["state"] = compact
                    except (ValueError, TypeError):
                        pass
                    state_bytes = len(_encoded(body["state"]).encode())
                    estimated = state_bytes + sum(question_bytes) + 256
                if estimated > min(context, 64000) or state_bytes + max(question_bytes) + 256 > 32000:
                    raise GatewayError("week1_input_too_long", "decisions exceed conservative input bound; no truncation")
            if completion_price:
                raise GatewayError("week1_unbounded_request", "Jev output pricing changed; no documented output cap")
        if not path.endswith("decisions"):
            provider = dict(body.get("provider") or {})
            provider["allow_fallbacks"] = False
            provider["require_parameters"] = True
            provider["max_price"] = {"prompt": float(prompt_price * 1_000_000),
                                      "completion": float(completion_price * 1_000_000), "request": float(request_price)}
            body["provider"] = provider
        upper = prompt_price * context * count + completion_price * output + request_price
        return path, body, upper, estimated

    def _actual_cost(self, result):
        usage = result.get("usage") if isinstance(result, dict) else None
        if isinstance(usage, dict) and "cost" in usage:
            return _money(usage["cost"]), "usage.cost"
        if "task_id" in self._context:
            # Task recovery uses only locally persisted responses and the
            # existing conservative reservation policy, never a billing audit.
            raise ValueError("checkpointed response did not supply usage.cost")
        request_id = result.get("id") if isinstance(result, dict) else None
        if isinstance(request_id, str) and request_id:
            response = wall_clock_call(lambda: self._client.get(ORIGIN + "/api/v1/generation",
                                       params={"id": request_id}), self.attempt_deadline_seconds)
            response.raise_for_status()
            record = response.json()["data"]
            return _money(record["total_cost"]), "generation.total_cost"
        raise ValueError("no billed cost or generation identifier was supplied")

    @contextmanager
    def _state_lock(self):
        if not self._lock.acquire(timeout=self.attempt_deadline_seconds):
            raise AttemptDeadlineExceeded("gateway state lock deadline expired")
        try:
            yield
        finally:
            self._lock.release()

    def _request(self, path, payload, retry=False, deadline=None, *, official_answer=False):
        # Serialize ordinals and retry metadata separately from ledger state.
        seconds = self.attempt_deadline_seconds
        if deadline is not None:
            seconds = min(seconds, max(0, deadline - time.monotonic()))
        if not self._request_lock.acquire(timeout=seconds):
            raise AttemptDeadlineExceeded("gateway request lock deadline expired")
        try:
            try:
                return self._request_serial(path, payload, retry, deadline, official_answer=official_answer)
            finally:
                # Fail closed on unresolved reservations without a retryable transport completion.
                if self._personamem:
                    with self._state_lock():
                        previous_stop = self.stopped
                        self._check_unresolved_reservations()
                        if self.stopped != previous_stop:
                            self._save_summary()
        except AttemptDeadlineExceeded:
            raise
        except (sqlite3.Error, OSError) as error:
            self.stopped = "week1_checkpoint_error"
            raise GatewayError(self.stopped, "shared call checkpoint could not be read or committed") from error
        finally:
            self._request_lock.release()

    def official_answer(self, settings, messages):
        """Only the runner can invoke the official final-answer path."""
        if not self._deepseek_key or self._client is None:
            raise ValueError("official answer requires an authorized gateway and DEEPSEEK_API_KEY")
        if any(settings.get(key) != expected for key, expected in OFFICIAL_SETTINGS.items()):
            raise ValueError("unsupported official final-answer settings")
        body = {"model": settings["name"], "messages": messages,
                "temperature": settings["temperature"], "max_tokens": settings["max_output_tokens"],
                "thinking": settings["thinking"], "stream": False}
        _, result = self._request(DEEPSEEK_PATH, body, official_answer=True)
        if self._personamem:
            # Billable responses can be semantically invalid. Score these as wrong.
            choices = result.get("choices")
            if result.get("model") != OFFICIAL_SETTINGS["name"]:
                raise GatewayError("week1_wrong_model", "DeepSeek returned an unexpected model")
            if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict):
                choice = choices[0]
                message = choice.get("message")
                if (isinstance(message, dict) and message.get("role") == "assistant"
                        and isinstance(message.get("content"), str)
                        and not message.get("reasoning_content") and not message.get("tool_calls")):
                    finish = choice.get("finish_reason")
                    return message["content"], finish if isinstance(finish, str) else "invalid"
            return "", "invalid"
        return deepseek_answer(result)

    def _request_serial(self, path, payload, retry=False, deadline=None, *, official_answer=False):
        with self._state_lock():
            official_build = (not official_answer and isinstance(payload, dict)
                              and payload.get("model") == OFFICIAL_SETTINGS["name"])
            if self._personamem and (
                    self._context.get("dataset") != PERSONAMEM_DATASET or "task_id" not in self._context
                    or self._context.get("method") not in PERSONAMEM_METHODS
                    or self._context.get("stage") not in {"ingestion", "search", "answer"}
                    or official_answer != (self._context.get("stage") == "answer")):
                raise GatewayError("week1_experiment_scope", "PersonaMem requires a scoped build, search, or official answer")
            if self._campaign_active:
                stage = self._context.get("stage")
                dataset = self._context.get("dataset")
                allowed = (official_answer and stage == "answer"
                           or not official_answer and dataset == "memorybank" and stage == "judge"
                           and isinstance(payload, dict) and payload.get("model") == "openai/gpt-4o-2024-08-06")
                if not allowed or dataset not in {"locomo", "memorybank"} or "task_id" not in self._context:
                    raise GatewayError("week1_campaign_scope", "campaign funds only official answers and MemoryBank judges")
            if official_answer:
                if self._context.get("stage") != "answer" or "task_id" not in self._context:
                    raise ValueError("DeepSeek requires a final-answer task checkpoint")
                body, upper, estimated = payload, UPPER, None
            elif official_build:
                method = self._context.get("method")
                if (method not in self._deepseek_build_methods or self._context.get("stage") != "ingestion"
                        or "task_id" not in self._context or urlsplit(path).path not in
                        ("/api/v1/chat/completions", "/v1/chat/completions")):
                    raise GatewayError("week1_build_scope", "official build requires a configured ingestion task")
                body = official_build_body(method, payload)
                path, upper, estimated = DEEPSEEK_PATH, deepseek_upper(body["max_tokens"]), None
                retry = False  # Build only uses normal shared headroom.
            else:
                method = self._context.get("method")
                if (method in self._deepseek_build_methods and self._context.get("stage") == "ingestion"
                        and isinstance(payload, dict) and payload.get("model") == GPT_MODEL):
                    response_format = payload.get("response_format")
                    schema = response_format.get("json_schema") if isinstance(response_format, dict) else None
                    if method != "ours" or not isinstance(schema, dict) or schema.get("name") != "observation_rewrites":
                        raise GatewayError("week1_build_scope", "configured official build cannot use the GPT build model")
                path, body, upper, estimated = self._prepare(path, payload)
            identity, replay = self._checkpoint_call(path, body)
            if replay is not None:
                return replay
        attempt = self._attempts(*identity[:2]) if identity is not None else 1
        if (self._personamem and identity is not None
                and (attempt == attempt_limit(403) or (official_build and self._personamem_topup_unknowns))):
            row = self._checkpoints.execute("SELECT * FROM calls WHERE scope=? AND ordinal=?",
                                            identity[:2]).fetchone()
            if row is not None and (self._personamem_region_reprobe(row) or self._personamem_topup_retry(row)):
                if deadline is not None and time.monotonic() >= deadline:
                    raise GatewayError("week1_upstream_error", "AttemptDeadlineExceeded: local exchange expired")
                return self._send(path, body, upper, estimated, identity, retry, deadline, superseded=row)
        while True:
            try:
                if deadline is not None and time.monotonic() >= deadline:
                    raise GatewayError("week1_upstream_error", "AttemptDeadlineExceeded: local exchange expired")
                return self._send(path, body, upper, estimated, identity, retry, deadline)
            except GatewayError as error:
                status, failure = self._last_failure
                if (getattr(error, "code", None) != "week1_upstream_error"
                        or not is_transient(status, failure, personamem=self._personamem)
                        or not self._last_resend_safe or attempt >= (OFFICIAL_SETTINGS["retries"] + 1
                            if official_answer or official_build else attempt_limit(status)) or self.stopped
                        or (deadline is not None and time.monotonic() >= deadline)):
                    raise
                wait = backoff_seconds(attempt, status)
                self._append({"event": "transient-retry", "http_status": status, "failure": failure,
                              "attempt": attempt, "wait_seconds": wait, "context": dict(self._context)})
                if identity is not None:
                    row = self._checkpoints.execute("SELECT * FROM calls WHERE scope=? AND ordinal=?",
                                                    identity[:2]).fetchone()
                    if row is not None:
                        self._supersede(row)
                if deadline is not None:
                    wait = min(wait, max(0, deadline - time.monotonic()) / 1.2)
                self._sleep(wait)
                attempt += 1

    def _sleep(self, seconds):
        time.sleep(seconds * random.uniform(0.8, 1.2))

    def _send(self, path, body, upper, estimated, identity, retry, deadline=None, *, superseded=None):
        official = path == DEEPSEEK_PATH
        official_build = official and self._context.get("stage") == "ingestion"
        self._last_failure = (None, None)
        self._last_resend_safe = False
        with self._state_lock():
            if self.stopped and (self._campaign_active or self._personamem or not (
                    retry and self.stopped == "week1_budget_exhausted")):
                raise GatewayError(self.stopped, "paid requests stopped: " + self.stopped)
            ceiling = self.budget if retry else self.normal_limit
            if self._campaign_active:
                if self._campaign_pending():
                    raise GatewayError("week1_campaign_unsettled", "campaign attempt must settle before another reservation")
                ceiling = self._campaign_ceiling(self._campaign_receipt)
            if self._spent + sum(self._reservations.values()) + upper > ceiling:
                self.stopped = "week1_budget_exhausted"
                self._append({"event": "rejected", "code": self.stopped, "context": dict(self._context),
                              "cost_quoted_upper_usd": float(upper), "retry_reserve": retry})
                self._save_summary()
                raise GatewayError(self.stopped, "request cost upper bound would exceed the authorized budget")
            call_id = uuid.uuid4().hex
            event = {"call_id": call_id, "endpoint": path, "model": body["model"],
                     "context": dict(self._context), "cost_quoted_upper_usd": float(upper),
                     "input_tokens_estimated": estimated, "pricing_sha256": self.pricing_sha256,
                     "retry_reserve": retry}
            if self._campaign_active:
                event["answer_campaign"] = self._campaign_receipt
            if official:
                event.update(provider="deepseek", origin=DEEPSEEK_URL)
            if superseded is not None and self._personamem_region_reprobe(superseded):
                event["personamem_region_reprobe"] = {
                    "superseded_call_id": superseded["call_id"], "attempt": attempt_limit(403) + 1,
                }
            self._reserve_checkpoint(identity, event, superseded=superseded)
        started = time.perf_counter()
        actual = None
        result = None
        status = None
        cost_source = None
        failure = None
        returnable = False
        client = self._client
        try:
            seconds = self.attempt_deadline_seconds
            if deadline is not None:
                seconds = min(seconds, max(0, deadline - time.monotonic()))
            if official:
                seconds = min(seconds, OFFICIAL_SETTINGS["timeout_seconds"])
                response = wall_clock_call(lambda: self._post_deepseek(body, seconds), seconds)
            else:
                response = wall_clock_call(lambda: client.post(ORIGIN + path, json=body), seconds)
            status = response.status_code
            if not 200 <= status < 300:
                failure = "upstream_http_error"
            result = response.json()
            _encoded(result)  # Reject non-JSON values before writing an invalid proxy response.
            returnable = isinstance(result, dict) and "error" not in result
            if not returnable:
                failure = "upstream_http_error"
            if (status == 403 and isinstance(result, dict)
                    and "region" in str(result.get("error", "")).lower()):
                failure = "upstream_region_error"
            if official:
                if 200 <= status < 300:
                    actual = deepseek_cost(result, body["max_tokens"])
                    cost_source = "deepseek.usage_peak_usd_upper"
                    if official_build or not self._personamem:
                        # The author MemoryBank consumes nonempty summary text even at its output cap.
                        capped_summary = (official_build and self._context["method"] == "memorybank"
                                          and result["usage"]["completion_tokens"] == body["max_tokens"])
                        content, _ = deepseek_answer(result, allow_length=capped_summary)
                        if official_build:
                            validate_build_content(self._context["method"], body, content)
            else:
                actual, cost_source = self._actual_cost(result)
        except Exception as error:
            if official:
                returnable = False
            if not official and isinstance(error, AttemptDeadlineExceeded) and self._transport is None:
                # The abandoned I/O owns the old pool. Never reuse or join it.
                self._client = self._new_client()
                threading.Thread(target=client.close, daemon=True).start()
            failure = failure or type(error).__name__  # No exception text: it can contain secrets or prompts.
        if (self._campaign_active or self._personamem or official_build) and actual is None and status is None and failure in UNSENT_FAILURES:
            actual, cost_source = Decimal(0), "connection_failed_before_send"
        with self._state_lock():
            if actual is None:
                stop_reason = None if self.allow_unconfirmed_costs or self._campaign_active else "week1_cost_unknown"
                if official_build or (official and status is not None and 200 <= status < 300):
                    stop_reason = "week1_deepseek_billing_unknown"
            else:
                stop_reason = self.stopped
                if actual > upper or (not self._campaign_active and self._spent + actual > self.budget):
                    stop_reason = "week1_cost_bound_violated"
                elif retry and self._spent + actual < self.normal_limit:
                    stop_reason = None
            usage = result.get("usage") if isinstance(result, dict) else None
            safe_usage = {key: value for key, value in (usage or {}).items()
                          if key in {"prompt_tokens", "completion_tokens", "input_tokens", "output_tokens", "total_tokens", "cost",
                                     "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"}
                          and type(value) in (int, float) and math.isfinite(value)} if isinstance(usage, dict) else None
            upstream_error = None
            if not official and isinstance(result, dict) and isinstance(result.get("error"), dict):
                upstream_error = {key: self._redact(str(result["error"][key]))[:4000]
                                  for key in ("code", "message") if key in result["error"]}
            cost_status = "unknown"
            if actual is not None:
                cost_status = "usage_upper_bound" if official else "confirmed"
            completed = {**event, "actual_cost_usd": float(actual) if actual is not None else None,
                          "cost_status": cost_status, "cost_source": cost_source,
                          "usage": safe_usage, "latency_seconds": time.perf_counter() - started,
                          "http_status": status, "resolved_model": result.get("model") if isinstance(result, dict) else None,
                          "request_id": result.get("id") if isinstance(result, dict) else None,
                          "failure": failure, "upstream_error": upstream_error, "stop_reason": stop_reason}
            if self._campaign_active:
                if actual is None and not uncharged(completed):
                    stop_reason = stop_reason or "week1_campaign_unsettled"
                    returnable = False
                # Legacy replay retains the historical stop after campaign completions.
                completed.update(stop_reason="week1_budget_exhausted", campaign_stop_reason=stop_reason)
            if self._personamem:
                if uncharged(completed):
                    completed["stop_reason"] = None
                elif actual is None or stop_reason:
                    returnable = False
                    if self._personamem_timeout(completed):
                        completed["stop_reason"] = None
            self._complete_checkpoint(identity, completed, result, returnable)
            self._save_summary()
            if status is not None and 200 <= status < 300 and returnable:
                # Keep a successful paid response even when its billing is unknown.
                # Later calls stop unless the user authorized conservative reservations.
                return 200, json.loads(self._redact(_encoded(result))) if identity is not None else result
            self._last_failure = (status, failure)
            self._last_resend_safe = self._safe_to_resend(completed, self.retry_uncertain, personamem=self._personamem)
            message = (f"regional re-probe made a new request ({failure}); call will not be repeated"
                       if "personamem_region_reprobe" in event and status == 403 and uncharged(completed)
                       else f"upstream request failed ({failure})")
            raise GatewayError(self.stopped or "week1_upstream_error", message,
                               status_code=status if status is not None and not 200 <= status < 300 else 400)

    def _post_deepseek(self, body, timeout):
        if self._transport is not None:
            request = httpx.Request("POST", DEEPSEEK_URL + DEEPSEEK_PATH, json=body,
                                    headers={"Authorization": "Bearer " + self._deepseek_key},
                                    extensions={"timeout": dict.fromkeys(("connect", "read", "write", "pool"), timeout)})
            response = self._transport.handle_request(request)
            response.read()
            return response
        with httpx.Client(timeout=timeout, follow_redirects=False, trust_env=False,
                          headers={"Authorization": "Bearer " + self._deepseek_key}) as client:
            return client.post(DEEPSEEK_URL + DEEPSEEK_PATH, json=body)
