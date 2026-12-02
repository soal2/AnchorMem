"""Offline tests for the official answer route and paired retrieval replay."""

from decimal import Decimal
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx

from src import week1_runner as runner
from src.week1_answer import DEEPSEEK_URL, GPT_MODEL, UPPER, answer_route
from src.week1_answer_replay import install_retrieval, read_retrieval
from src.week1_gateway import (AUTHORIZED_SETTLEMENT_CALL, AUTHORIZED_SETTLEMENT_CONTEXT,
                               CONSERVATIVE_SETTLEMENT, AttemptDeadlineExceeded, Gateway,
                               GatewayError, MODEL_PATHS, ORIGIN, verify_existing_budget)
from src.week1_tasks import TaskStore, history_digest


CONFIG = Path(__file__).resolve().parents[1] / "configs/evaluation/locomo-dev-deepseek-flash-answer.yaml"
ROUTE = answer_route(CONFIG)
MESSAGES = [{"role": "user", "content": "question"}]
CONTEXT = {"task_id": "test", "stage": "answer", "run_id": "test-run", "unit_id": "answer",
           "protocol_sha256": "test-protocol"}


def completion(finish="stop"):
    return {"id": "mock-completion", "model": "deepseek-flash",
            "choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": "answer"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40,
                      "prompt_cache_hit_tokens": 80, "prompt_cache_miss_tokens": 20}}


class OfficialAnswerTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def gateway(self, respond):
        requests = []

        def handle(request):
            requests.append(request)
            if request.method == "GET":
                self.assertEqual(request.url.host, "openrouter.ai")
                return httpx.Response(200, json={"data": [
                    {"id": model, "context_length": 100, "pricing": {"prompt": "0", "completion": "0"}}
                    for model in MODEL_PATHS]})
            self.assertEqual(str(request.url), DEEPSEEK_URL + "/chat/completions")
            self.assertEqual(json.loads(gateway.ledger.read_text().splitlines()[-1])["event"], "reservation")
            return respond()

        gateway = Gateway("mock-openrouter", self.root, deepseek_key="mock-deepseek",
                          retry_uncertain=True, transport=httpx.MockTransport(handle))
        self.addCleanup(gateway.__exit__, None, None, None)
        gateway._open_checkpoints()
        gateway._client = gateway._new_client()
        gateway._pricing()
        gateway.set_context(CONTEXT)
        gateway._sleep = Mock()
        return gateway, requests

    def test_official_payload_replays_and_accounts(self):
        gateway, requests = self.gateway(lambda: httpx.Response(200, json=completion()))
        self.assertEqual(gateway.official_answer(ROUTE, MESSAGES), ("answer", "stop"))
        payload = json.loads(requests[1].content)
        self.assertEqual(payload, {"model": "deepseek-flash", "messages": MESSAGES, "temperature": 0.0,
                                   "max_tokens": 512, "thinking": {"type": "disabled"}, "stream": False})
        self.assertEqual(requests[0].headers["Authorization"], "Bearer mock-openrouter")
        self.assertEqual(requests[1].headers["Authorization"], "Bearer mock-deepseek")
        self.assertEqual(requests[1].extensions["timeout"]["read"], 120.0)
        reservation, charge = map(json.loads, gateway.ledger.read_text().splitlines())
        self.assertEqual(Decimal(str(reservation["cost_quoted_upper_usd"])), UPPER)
        self.assertEqual(Decimal(str(charge["actual_cost_usd"])), Decimal("0.00005448"))
        self.assertEqual(charge["cost_status"], "usage_upper_bound")
        self.assertEqual(gateway.summary()["reserved_usd"], 0)
        gateway.set_context(CONTEXT)
        self.assertEqual(gateway.official_answer(ROUTE, MESSAGES), ("answer", "stop"))
        with self.assertRaises(GatewayError):
            gateway._request("/v1/chat/completions", payload)
        self.assertEqual(len(requests), 2)

    def test_transient_retries_keep_each_uncertain_reservation(self):
        gateway, requests = self.gateway(lambda: httpx.Response(429, json={"error": {}}))
        with self.assertRaises(GatewayError):
            gateway.official_answer(ROUTE, MESSAGES)
        self.assertEqual(len(requests), 4)
        self.assertEqual(gateway._sleep.call_count, 2)
        self.assertAlmostEqual(gateway.summary()["reserved_usd"], float(UPPER * 3))
        gateway.set_context(CONTEXT)
        with self.assertRaises(GatewayError):
            gateway.official_answer(ROUTE, MESSAGES)
        self.assertEqual(len(requests), 4)

    def test_missing_usage_stops_and_retains_reservation(self):
        result = completion()
        del result["usage"]
        gateway, _ = self.gateway(lambda: httpx.Response(200, json=result))
        with self.assertRaisesRegex(GatewayError, "upstream request failed"):
            gateway.official_answer(ROUTE, MESSAGES)
        self.assertEqual(gateway.stopped, "week1_deepseek_billing_unknown")
        self.assertEqual(gateway.summary()["reserved_usd"], float(UPPER))

    def test_truncated_answer_is_charged_and_rejected(self):
        gateway, _ = self.gateway(lambda: httpx.Response(200, json=completion("length")))
        with self.assertRaises(GatewayError):
            gateway.official_answer(ROUTE, MESSAGES)
        self.assertGreater(gateway.spent_usd, 0)
        self.assertEqual(gateway.summary()["reserved_usd"], 0)

    def test_normal_ceiling_denies_before_post(self):
        gateway, requests = self.gateway(lambda: self.fail("POST would exceed the normal ceiling"))
        gateway._spent = Decimal("13.237952056")
        gateway._reservations["prior"] = Decimal("4.742662528")
        with self.assertRaisesRegex(GatewayError, "exceed the authorized budget"):
            gateway.official_answer(ROUTE, MESSAGES)
        self.assertEqual(len(requests), 1)

    def test_explicit_approval_and_existing_shared_files_required(self):
        with self.assertRaisesRegex(ValueError, "explicit authorization"):
            runner.run(self.root, benchmark="locomo", answer_config=CONFIG)
        with self.assertRaisesRegex(ValueError, "existing shared budget"):
            runner.run(self.root, benchmark="locomo", answer_config=CONFIG, confirm_shared_budget=True)
        with self.assertRaisesRegex(ValueError, "distinct"):
            Gateway("same", self.root, deepseek_key="same")
        gateway = Gateway("mock-openrouter", self.root, deepseek_key="mock-deepseek",
                          transport=httpx.MockTransport(lambda req: self.fail("network before budget validation")))
        with self.assertRaisesRegex(ValueError, "existing shared budget"):
            gateway.__enter__()
        self.assertFalse(gateway.ledger.exists())

    def test_missing_deepseek_key_fails_before_loading_data(self):
        with (patch.object(runner, "verify_existing_budget"),
              patch.object(runner, "preflight_locomo") as preflight,
              patch.dict("os.environ", {"OPENAI_API_KEY": "mock-openrouter"}, clear=True)):
            with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                runner.run(self.root, benchmark="locomo", answer_config=CONFIG, confirm_shared_budget=True)
        preflight.assert_not_called()

    def exhausted_ledger(self):
        server = patch("src.week1_gateway.ThreadingHTTPServer")
        server.start().return_value.server_port = 12345
        self.addCleanup(server.stop)
        base = self.root / "artifacts/week1"
        base.mkdir(parents=True)
        gateway = Gateway("mock-openrouter", base, retry_uncertain=True)
        gateway._open_checkpoints()
        self.addCleanup(gateway.__exit__, None, None, None)
        gateway._record_reservation({"call_id": "historical-held", "cost_quoted_upper_usd": 4.742662528})
        gateway._record_completion({"call_id": "historical-spent", "actual_cost_usd": 13.237952056})
        gateway.stopped = "week1_budget_exhausted"
        gateway._append({"event": "rejected", "code": gateway.stopped})
        gateway._save_summary()
        return base

    def test_campaign_budget_is_shared_and_legacy_stays_exhausted(self):
        base = self.exhausted_ledger()
        ledger = base / "api-ledger.jsonl"
        before = ledger.read_bytes()
        initial = runner.campaign_authorization(base, 10, True, 20, "locomo", ROUTE, True)
        receipt = initial["receipt"]
        self.assertEqual(receipt["baseline_committed_usd"], "17.980614584")
        self.assertEqual(initial["hard_bound_usd"], "27.980614584")
        self.assertEqual(Decimal(initial["remaining_usd"]), 10)
        self.assertEqual(ledger.read_bytes(), before)
        posts = []

        def handle(request):
            if request.method == "GET":
                self.assertEqual(request.headers["Authorization"], "Bearer mock-openrouter")
                return httpx.Response(200, json={"data": [
                    {"id": model, "context_length": 1000,
                     "pricing": {"prompt": "0.0098", "completion": "0"}} for model in MODEL_PATHS]})
            self.assertEqual(len(gateway._campaign_pending()), 1)
            self.assertEqual(gateway._reservations["historical-held"], Decimal("4.742662528"))
            posts.append(request)
            if request.url.host == "api.deepseek.com":
                self.assertEqual(request.headers["Authorization"], "Bearer mock-deepseek")
                self.assertEqual(json.loads(request.content)["thinking"], {"type": "disabled"})
                return httpx.Response(200, json=completion())
            self.assertEqual(request.headers["Authorization"], "Bearer mock-openrouter")
            return httpx.Response(200, json={"usage": {"cost": 9.8}})

        def open_gateway(campaign):
            return Gateway("mock-openrouter", base, campaign=campaign, retry_uncertain=True,
                           deepseek_key="mock-deepseek", transport=httpx.MockTransport(handle))

        with open_gateway(receipt) as gateway:
            gateway.set_context({**CONTEXT, "dataset": "locomo"})
            self.assertEqual(gateway.official_answer(ROUTE, MESSAGES), ("answer", "stop"))
            self.assertFalse(gateway._campaign_pending())

        next_run = runner.campaign_authorization(base, 10, True, 20, "memorybank", ROUTE, True)
        self.assertEqual(next_run["receipt"], receipt)
        self.assertEqual(Decimal(next_run["remaining_usd"]), Decimal("9.999945520"))
        with open_gateway(next_run["receipt"]) as gateway:
            gateway.set_context({**CONTEXT, "run_id": "memorybank-run", "dataset": "memorybank", "stage": "judge"})
            gateway._request("/v1/chat/completions", {"model": "openai/gpt-4o-2024-08-06",
                             "messages": MESSAGES, "max_tokens": 32})
            self.assertFalse(gateway._campaign_pending())

        resumed = runner.campaign_authorization(
            base, 10, True, 20, "memorybank", ROUTE, True, {"answer_campaign": receipt})
        self.assertEqual(Decimal(resumed["remaining_usd"]), Decimal("0.199945520"))
        with open_gateway(resumed["receipt"]) as gateway:
            gateway.set_context({**CONTEXT, "run_id": "memorybank-run", "dataset": "memorybank"})
            with self.assertRaisesRegex(GatewayError, "exceed the authorized budget"):
                gateway.official_answer(ROUTE, MESSAGES)
        self.assertEqual(len(posts), 2)
        self.assertTrue(ledger.read_bytes().startswith(before))
        events = [json.loads(line) for line in ledger.read_text().splitlines()]
        self.assertEqual(sum(event["event"] == "official-answer-campaign-authorized" for event in events), 1)
        self.assertEqual(events[-2]["stop_reason"], "week1_budget_exhausted")
        shared = json.loads((base / "budget-summary.json").read_text())
        self.assertEqual((shared["budget_usd"], shared["normal_limit_usd"], shared["stopped"]),
                         (20, 18, "week1_budget_exhausted"))
        self.assertEqual(shared["reserved_usd"], 4.742662528)
        with self.assertRaisesRegex(ValueError, "stopped, exhausted"):
            verify_existing_budget(base, 20, 18)
        with self.assertRaisesRegex(ValueError, "historical shared budget is exhausted"):
            with Gateway("mock-openrouter", base, retry_uncertain=True,
                         transport=httpx.MockTransport(lambda _: self.fail("legacy request"))):
                self.fail("legacy gateway opened")

    def test_pre_campaign_resume_cannot_adopt_increment(self):
        base = self.exhausted_ledger()
        old_run = base / "old-run"
        old_run.mkdir()
        manifest = old_run / "manifest.json"
        manifest.write_text(json.dumps({"answer_route": ROUTE, "answer_replay": {"sha256": "old"}}))
        with self.assertRaisesRegex(ValueError, "pre-campaign runs"):
            runner.run(self.root, resume_dir=old_run, benchmark="locomo", answer_config=CONFIG,
                       campaign_increment_usd=10, confirm_shared_budget=True)
        with self.assertRaisesRegex(ValueError, "stopped, exhausted"):
            runner.run(self.root, resume_dir=old_run, benchmark="locomo", answer_config=CONFIG,
                       confirm_shared_budget=True)

    def test_campaign_unsettled_usage_is_counted_and_blocks_resume(self):
        base = self.exhausted_ledger()
        receipt = Gateway.campaign_preflight(base)["receipt"]

        def handle(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": [
                    {"id": model, "context_length": 100, "pricing": {"prompt": "0", "completion": "0"}}
                    for model in MODEL_PATHS]})
            response = completion()
            del response["usage"]
            return httpx.Response(200, json=response)

        with Gateway("mock-openrouter", base, campaign=receipt, deepseek_key="mock-deepseek",
                     retry_uncertain=True, transport=httpx.MockTransport(handle)) as gateway:
            gateway.set_context({**CONTEXT, "dataset": "locomo"})
            with self.assertRaises(GatewayError):
                gateway.official_answer(ROUTE, MESSAGES)
        balance = Gateway.campaign_preflight(base)
        self.assertTrue(balance["unsettled"])
        self.assertEqual(Decimal(balance["remaining_usd"]), 10 - UPPER)

    def settlement_fixture(self, *, outcome="timeout", later_timeout=False):
        base = self.exhausted_ledger()
        receipt = Gateway.campaign_preflight(base)["receipt"]
        posts = []

        def handle(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": [
                    {"id": model, "context_length": 100, "pricing": {"prompt": "0", "completion": "0"}}
                    for model in MODEL_PATHS]})
            current = Gateway("offline-test", base, retry_uncertain=True)
            current._restore()
            latest = json.loads(current.ledger.read_bytes().splitlines()[-1])
            self.assertEqual(latest["event"], "reservation")
            self.assertEqual(current._campaign_pending(), {latest["call_id"]})
            posts.append(request)
            if (outcome == "timeout" and len(posts) == 1) or (later_timeout and len(posts) == 3):
                raise AttemptDeadlineExceeded("mock timeout")
            return httpx.Response(200, json=completion())

        gateway = Gateway("mock-openrouter", base, campaign=receipt, deepseek_key="mock-deepseek",
                          retry_uncertain=True, transport=httpx.MockTransport(handle))
        context = {**CONTEXT, **AUTHORIZED_SETTLEMENT_CONTEXT}
        with gateway:
            gateway.set_context(context)
            with patch("src.week1_gateway.uuid.uuid4", return_value=SimpleNamespace(hex=AUTHORIZED_SETTLEMENT_CALL)):
                if outcome == "timeout":
                    with self.assertRaisesRegex(GatewayError, "AttemptDeadlineExceeded"):
                        gateway.official_answer(ROUTE, MESSAGES)
                else:
                    gateway.official_answer(ROUTE, MESSAGES)
        return base, gateway, context, posts

    def test_authorized_settlement_moves_reserve_to_spent_once_and_allows_serial_resume(self):
        base, gateway, context, posts = self.settlement_fixture(later_timeout=True)
        original = gateway.ledger.read_bytes()
        summary = base / "budget-summary.json"
        legacy = summary.read_bytes()
        before = Gateway.campaign_preflight(base)
        self.assertTrue(before["unsettled"])
        self.assertEqual(len(posts), 1)
        with self.assertRaisesRegex(ValueError, "unsettled"):
            with Gateway("mock-openrouter", base, campaign=before["receipt"], deepseek_key="mock-deepseek",
                         retry_uncertain=True, transport=gateway._transport):
                self.fail("resumed before settlement")

        result = Gateway.settle_campaign_call(base, AUTHORIZED_SETTLEMENT_CALL, UPPER, authorize=True)
        self.assertEqual(result["status"], "settled")
        published = gateway.ledger.read_bytes()
        self.assertTrue(published.startswith(original))
        event = json.loads(published[len(original):])
        self.assertEqual(event["event"], CONSERVATIVE_SETTLEMENT)
        self.assertIsNone(event["actual_cost_usd"])
        self.assertEqual(Decimal(event["conservative_spent_usd"]), UPPER)
        self.assertEqual(summary.read_bytes(), legacy)
        self.assertEqual(Gateway.settle_campaign_call(base, AUTHORIZED_SETTLEMENT_CALL, UPPER, authorize=True)
                         ["status"], "already_settled")
        self.assertEqual(gateway.ledger.read_bytes(), published)

        after = Gateway.campaign_preflight(base)
        self.assertNotIn("budget_blocker", after)
        for key in ("receipt", "remaining_usd", "hard_bound_usd"):
            self.assertEqual(after[key], before[key])
        with self.assertRaisesRegex(ValueError, "stopped, exhausted"):
            verify_existing_budget(base, 20, 18)
        with Gateway("mock-openrouter", base, campaign=after["receipt"], deepseek_key="mock-deepseek",
                     retry_uncertain=True, transport=gateway._transport) as resumed:
            self.assertEqual(resumed._spent, Decimal("13.237952056") + UPPER)
            self.assertEqual(resumed._reservations, {"historical-held": Decimal("4.742662528")})
            self.assertEqual(resumed.summary()["committed_upper_usd"], 18.281228984)
            resumed.set_context(context)
            self.assertEqual(resumed.official_answer(ROUTE, MESSAGES), ("answer", "stop"))
            self.assertFalse(resumed._campaign_pending())
            resumed.set_context({**context, "task_id": "another-question"})
            with self.assertRaisesRegex(GatewayError, "AttemptDeadlineExceeded"):
                resumed.official_answer(ROUTE, MESSAGES)
            new_call, = resumed._campaign_pending()
            self.assertNotEqual(new_call, AUTHORIZED_SETTLEMENT_CALL)
        self.assertEqual(len(posts), 3)
        self.assertTrue(Gateway.campaign_preflight(base)["unsettled"])
        with self.assertRaises(ValueError):
            Gateway.settle_campaign_call(base, new_call, UPPER, authorize=True)

    def test_settlement_rejects_wrong_authorization_and_ledger_evidence(self):
        base, gateway, _, _ = self.settlement_fixture()
        cases = [("another-call", UPPER, True), (AUTHORIZED_SETTLEMENT_CALL, "0.3006145", True),
                 (AUTHORIZED_SETTLEMENT_CALL, UPPER, False)]
        for call_id, amount, authorize in cases:
            with self.subTest(call_id=call_id, amount=amount, authorize=authorize):
                original = gateway.ledger.read_bytes()
                before = Gateway.campaign_preflight(base)
                with self.assertRaises(ValueError):
                    Gateway.settle_campaign_call(base, call_id, amount, authorize=authorize)
                self.assertEqual(gateway.ledger.read_bytes(), original)
                self.assertEqual(Gateway.campaign_preflight(base), before)

    def test_settlement_rejects_mismatched_ledger_quote(self):
        base, gateway, _, _ = self.settlement_fixture()
        events = [json.loads(line) for line in gateway.ledger.read_bytes().splitlines()]
        events[-2]["cost_quoted_upper_usd"] = "0.3006145"
        original = "".join(json.dumps(event) + "\n" for event in events).encode()
        gateway.ledger.write_bytes(original)
        before = Gateway.campaign_preflight(base)
        with self.assertRaisesRegex(ValueError, "unknown reserved campaign attempt"):
            Gateway.settle_campaign_call(base, AUTHORIZED_SETTLEMENT_CALL, UPPER, authorize=True)
        self.assertEqual(gateway.ledger.read_bytes(), original)
        self.assertEqual(Gateway.campaign_preflight(base), before)

    def test_settlement_rejects_an_already_priced_call(self):
        base, gateway, _, _ = self.settlement_fixture(outcome="confirmed")
        original = gateway.ledger.read_bytes()
        before = Gateway.campaign_preflight(base)
        with self.assertRaisesRegex(ValueError, "unknown reserved campaign attempt"):
            Gateway.settle_campaign_call(base, AUTHORIZED_SETTLEMENT_CALL, UPPER, authorize=True)
        self.assertEqual(gateway.ledger.read_bytes(), original)
        self.assertEqual(Gateway.campaign_preflight(base), before)

    def test_settlement_cli_uses_the_shared_ledger(self):
        base, gateway, _, _ = self.settlement_fixture()
        argv = ["week1_runner", "settle-campaign-call", "--call-id", AUTHORIZED_SETTLEMENT_CALL,
                "--confirm-upper-usd", "0.3006144", "--authorize-conservative-settlement"]
        with (patch.object(runner, "__file__", str(self.root / "src/week1_runner.py")),
              patch("sys.argv", argv), patch("builtins.print") as output):
            runner.main()
        self.assertEqual(json.loads(output.call_args.args[0])["status"], "settled")
        self.assertEqual(json.loads(gateway.ledger.read_bytes().splitlines()[-1])["event"],
                         CONSERVATIVE_SETTLEMENT)
        self.assertNotIn("budget_blocker", Gateway.campaign_preflight(base))

    def test_settlement_never_charges_historical_reservation(self):
        base = self.exhausted_ledger()
        ledger = base / "api-ledger.jsonl"
        ledger.write_text(ledger.read_text().replace("historical-held", AUTHORIZED_SETTLEMENT_CALL))
        original = ledger.read_bytes()
        with self.assertRaisesRegex(ValueError, "unknown reserved campaign attempt"):
            Gateway.settle_campaign_call(base, AUTHORIZED_SETTLEMENT_CALL, UPPER, authorize=True)
        self.assertEqual(ledger.read_bytes(), original)

    def test_settlement_preserves_other_unknowns_and_billing_stops(self):
        base, gateway, _, _ = self.settlement_fixture()
        reservation, completion_event = [json.loads(line) for line in gateway.ledger.read_bytes().splitlines()][-2:]
        for call_id, reason, actual in (
            ("other-unknown", "week1_campaign_unsettled", None),
            ("other-billing-stop", "week1_cost_bound_violated", 0.4),
        ):
            gateway._append({**reservation, "call_id": call_id})
            gateway._append({**completion_event, "call_id": call_id,
                             "campaign_stop_reason": reason, "actual_cost_usd": actual})
        before = Gateway.campaign_preflight(base)
        self.assertEqual(Decimal(before["remaining_usd"]), 10 - 2 * UPPER - Decimal("0.4"))
        Gateway.settle_campaign_call(base, AUTHORIZED_SETTLEMENT_CALL, UPPER, authorize=True)
        self.assertEqual(Gateway.campaign_preflight(base), before)
        restored = Gateway("offline-test", base, retry_uncertain=True)
        restored._restore()
        self.assertEqual(restored._reservations, {"historical-held": Decimal("4.742662528"),
                                                  "other-unknown": UPPER})
        self.assertEqual(restored._campaign_stops, {"other-unknown": "week1_campaign_unsettled",
                                                    "other-billing-stop": "week1_cost_bound_violated"})

    def test_settlement_lock_and_publication_failures_preserve_ledger_and_block(self):
        base, gateway, _, _ = self.settlement_fixture()
        original = gateway.ledger.read_bytes()
        before = Gateway.campaign_preflight(base)
        for target in ("fcntl.flock", "os.fsync", "Path.replace"):
            with (self.subTest(target=target),
                  patch(f"src.week1_gateway.{target}", side_effect=OSError("injected failure")),
                  self.assertRaisesRegex(OSError, "injected failure")):
                Gateway.settle_campaign_call(base, AUTHORIZED_SETTLEMENT_CALL, UPPER, authorize=True)
            self.assertEqual(gateway.ledger.read_bytes(), original)
            self.assertEqual(Gateway.campaign_preflight(base), before)
            self.assertEqual(list(base.glob(".settlement-*")), [])

    def test_runner_switches_final_answer_only(self):
        route = answer_route(CONFIG)
        gateway = Mock()
        gateway.official_answer.return_value = ("deep", "stop")
        client = Mock()
        create = client.chat.completions.create
        create.return_value = SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="gpt"), finish_reason="stop")])
        self.assertEqual(runner.generate_answer(client, gateway, route, "q", "e"), ("deep", "stop"))
        create.assert_not_called()
        self.assertEqual(runner.generate_answer(client, gateway, None, "q", "e"), ("gpt", "stop"))
        self.assertEqual(create.call_args.kwargs, {"model": GPT_MODEL, "temperature": 0, "max_tokens": 512,
                                                  "messages": gateway.official_answer.call_args.args[1]})

    def test_resume_rejects_missing_and_changed_provider_identity(self):
        route = answer_route(CONFIG)
        manifest = {"answer_route": route}
        config = self.root / "answer.yaml"
        config.write_bytes(CONFIG.read_bytes() + b"\n")
        for candidate in (None, answer_route(config)):
            with self.assertRaisesRegex(ValueError, "same final-answer configuration"):
                runner.verify_resume(self.root, self.root, manifest, None, route=candidate)
        config.write_text(CONFIG.read_text().replace(DEEPSEEK_URL, ORIGIN))
        with self.assertRaisesRegex(ValueError, "unsupported final-answer settings"):
            answer_route(config)

    def test_new_manifest_binds_route_and_validates_resume(self):
        root = self.root
        for folder in ("src", "prompts"):
            (root / folder).mkdir()
        for name in ("src/sample.py", "prompts/sample.txt", "uv.lock", "pyproject.toml"):
            (root / name).write_text(name)
        base, _, _, _ = self.settlement_fixture()
        receipt = Gateway.campaign_preflight(base)["receipt"]
        Gateway.settle_campaign_call(base, AUTHORIZED_SETTLEMENT_CALL, UPPER, authorize=True)
        item = {"dataset": "locomo", "group": "g", "id": "q", "question": "question"}
        config = SimpleNamespace(model_dump=lambda: {"service": "fixed"})
        methods = ("ours",)
        with (patch.object(runner, "load_locomo", return_value=[item]),
              patch.object(runner, "locomo_manifest", return_value={"dataset": "frozen"}),
              patch.object(runner, "snapshot_authors"),
              patch.object(runner, "baseline_sources", return_value={})):
            directory, manifest = runner.freeze_run(root, config, benchmark="locomo", methods=methods,
                                                    max_questions=1, route=ROUTE, campaign=receipt)
            self.assertEqual(json.loads((directory / "manifest.json").read_text())["answer_campaign"], receipt)
            changed = root / "changed-answer.yaml"
            changed.write_bytes(CONFIG.read_bytes() + b"\n")
            for candidate in (None, answer_route(changed)):
                with self.assertRaisesRegex(ValueError, "same final-answer configuration"):
                    runner.verify_resume(root, directory, manifest, config, route=candidate)
            runner.verify_resume(root, directory, manifest, config, route=ROUTE)
            self.assertNotIn("budget_blocker", runner.campaign_authorization(
                base, 10, True, 20, "locomo", ROUTE, True, manifest))
            for flags in ((None, True, 20), (10, False, 20), (10, True, 19), (11, True, 20)):
                with self.assertRaises(ValueError):
                    runner.campaign_authorization(base, *flags, "locomo", ROUTE, True, manifest)
            self.assertEqual(manifest["answer_model"], "deepseek-flash")
            self.assertEqual(manifest["judge_model"], "openai/gpt-4o-2024-08-06")
            self.assertEqual(manifest["service_config"], config.model_dump())
            self.assertEqual(manifest["answer_route"], ROUTE)
            manifest["answer_campaign"] = {**receipt, "increment_usd": "11"}
            with self.assertRaisesRegex(ValueError, "protocol fingerprint"):
                runner.verify_resume(root, directory, manifest, config, route=ROUTE)

    def test_replay_copies_retrieval_only_and_rejects_provenance_changes(self):
        source = self.root / "source"
        source.mkdir()
        item = {"dataset": "locomo", "group": "group", "id": "id", "category": 1, "question": "why?",
                "source_tokens": 1, "sessions": [{"id": "s1", "messages": [{"content": "history"}]}]}
        selection = runner.locomo_selection([item])
        selected = json.dumps({"examples": selection}).encode()
        methods = ["ours", "mem0", "memorybank"]
        (source / "selection.json").write_bytes(selected)
        (source / "data-manifest.json").write_text("{}")
        (source / "manifest.json").write_text(json.dumps({
            "run_id": "source", "protocol_sha256": "source-protocol", "benchmark": "locomo",
            "answer_system": runner.ANSWER_SYSTEM, "evidence_budget_tokens": 16000, "methods": methods,
            "selection_sha256": hashlib.sha256(selected).hexdigest()}))
        db = source / "tasks.sqlite3"
        store = TaskStore(db)
        store.seed([item], methods, "source-protocol")
        for method in methods:
            build = store.build(method, item["group"])
            for number in range(1, build["total_units"] + 1):
                store.commit_build_unit(build["task_id"], number, "unused")
            store.commit_build(build["task_id"], {"history_sha256": history_digest(item), "history_complete": True})
            task_id = store.question(method, item["id"])["task_id"]
            identity = {key: item[key] for key in ("dataset", "group", "id", "category")}
            store.commit_stage(task_id, "retrieval", {**identity, "run_id": "source", "method": method,
                "data": [{"id": "mem", "content": "exact evidence"}], "evidence_tokens": 1, "search_seconds": 2})
            store.commit_stage(task_id, "answer", {"answer": "old answer", "finish_reason": "stop"})
            store.commit_stage(task_id, "judge", {"judge_response": "old judge", "finish_reason": "stop"})
            store.commit_stage(task_id, "score", {"score": 0.5})
        store.close()
        before = db.read_bytes()
        replay = read_retrieval(source, "locomo", methods, [item], selection, {}, runner.ANSWER_SYSTEM,
                                SimpleNamespace(encode=lambda text: [1]))
        self.assertEqual(db.read_bytes(), before)
        destination = TaskStore(self.root / "fresh.sqlite")
        self.addCleanup(destination.close)
        destination.seed([item], methods, "new-protocol")
        manifest = {"run_id": "fresh", "protocol_sha256": "new-protocol"}
        for _ in range(2):
            install_retrieval(destination, manifest, [item], methods, replay)
        for method in methods:
            task = destination.question(method, item["id"])
            row = destination.stage(task["task_id"], "retrieval")
            self.assertEqual(runner.evidence_text(row["data"]), "[Memory mem]\nexact evidence")
            self.assertIsNone(destination.require_history(task["task_id"])["index_path"])
            for stage in ("answer", "judge", "score"):
                self.assertIsNone(destination.stage(task["task_id"], stage))
        with self.assertRaisesRegex(ValueError, "frozen question or evidence"):
            install_retrieval(destination, manifest, [{**item, "question": "different"}], methods, replay)


if __name__ == "__main__":
    unittest.main()
