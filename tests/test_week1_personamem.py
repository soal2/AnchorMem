"""PersonaMem v1 schema, checkpoint isolation, and fully offline budget tests."""

import csv
from decimal import Decimal
import fcntl
import json
from pathlib import Path
import sqlite3
import sys
import shutil
from threading import Event

import httpx
import pytest

from src import week1_gateway as gateway_module, week1_personamem as pm, week1_runner as runner
from src.week1_answer import DEEPSEEK_PATH, DEEPSEEK_URL, GPT_MODEL, UPPER, answer_route, deepseek_cost
from src.week1_build import official_build_body
from src.week1_data import content_sha256
from src.week1_gateway import (Gateway, GatewayError, MODEL_PATHS, PERSONAMEM_INCREMENT_AUDIT,
                               PERSONAMEM_ESTIMATE_SETTLEMENT, PERSONAMEM_SETTLEMENT)
from src.week1_memorybank import memory_input
from src.week1_tasks import MEMORYBANK_LENGTH_RECOVERY, MEMORYBANK_LENGTH_TASKS, PERSONAMEM_PILOT, TaskStore, task_key


ROOT = Path(__file__).resolve().parents[1]
CHAT = "/api/v1/chat/completions"
EMBEDDING = "openai/text-embedding-3-small"
JEV = "typesafe/jev-1.13"


@pytest.fixture
def benchmark(tmp_path, monkeypatch):
    folder = tmp_path / "data/week1/datasets" / pm.DATASET
    folder.mkdir(parents=True)
    contexts = {
        "persona-two-a": [{"role": "system", "content": "Visible profile", "answer_key": "SECRET_HISTORY_KEY"},
                          *({"role": "user", "content": f"turn-{i}"} for i in range(1, 8))],
        "persona-three-b": [{"role": "user", "content": "OTHER_VARIANT"}],
        "another-persona": [{"role": "user", "content": "OTHER_PERSONA"}],
    }
    context_path = folder / pm.FILES[1]
    context_path.write_text("".join(json.dumps({key: value}) + "\n" for key, value in contexts.items()))
    rows = []
    for index in range(28):
        rows.append(("2", f"q{index}", "persona-two-a", index % 8 + 1))
    rows += [("3", "variant", "persona-three-b", 1), ("3", "different", "another-persona", 1)]
    # Keep the pilot pinned to one context, as in the official dataset. The
    # third persona's two variants exercise separation in the full fixture.
    questions_path = folder / pm.FILES[0]
    fields = ["persona_id", "question_id", "shared_context_id", "end_index_in_shared_context",
              "question_type", "user_question_or_message", "correct_answer", "all_options", "groundtruth_info"]
    with questions_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for position, row in enumerate(rows):
            options = ["(a) first", "(b) second", "(c) third", "(d) fourth"]
            writer.writerow([*row, "recall_user_shared_facts", f"question {row[1]}", "(b)",
                             json.dumps(options) if position % 2 else repr(options), "SECRET_QA_KEY"])

    for location in (runner.PERSONAMEM_ANSWER, runner.PERSONAMEM_SERVICE, runner.DEFAULT_SERVICE_CONFIG):
        target = tmp_path / location
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / location, target)
    source = pm.source_manifest(ROOT)
    source["files"] = {path.name: content_sha256(path) for path in (questions_path, context_path)}
    source["splits"]["full"].update(questions=30, contexts=3, snapshots=10)
    source_file = tmp_path / f"configs/datasets/{pm.DATASET}.json"
    source_file.parent.mkdir()
    runner.write_json(source_file, source)

    historical = tmp_path / "artifacts/week1"
    historical.mkdir(parents=True)
    (historical / "gateway.lock").touch()
    prior = Gateway("fake-router", historical)
    prior._open_checkpoints()
    prior._record_completion({"call_id": "spent", "actual_cost_usd": 13.997220672,
                              "stop_reason": "week1_budget_exhausted"})
    prior._record_reservation({"call_id": "unresolved", "cost_quoted_upper_usd": 4.742662528})
    prior._checkpoints.close()
    prior._save_summary()
    monkeypatch.setattr(runner, "verify_baseline_environments", lambda *_: None)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-router-token")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-deepseek-token")
    return tmp_path


def test_pinned_slices_and_official_options(benchmark):
    tokenizer = runner.cached_answer_tokenizer()
    full = pm.load(benchmark, "full", tokenizer)
    pilot = pm.load(benchmark, "persona-2", tokenizer)
    assert (len(pilot), len({item["shared_context_id"] for item in pilot}),
            len({item["group"] for item in pilot})) == (28, 1, 8)
    assert pm.source_manifest(benchmark)["splits"]["persona-2"]["id"] != pm.source_manifest(benchmark)["splits"]["full"]["id"]
    assert len(full) == 30
    first, second = pilot[:2]
    assert first["sessions"][0]["messages"] == [{"role": "system", "content": "Visible profile"}]
    assert second["sessions"][0]["messages"][-1]["content"] == "turn-1"
    assert first["group"] != second["group"] and first["sessions"] is pilot[8]["sessions"]
    assert len({item["group"] for item in (first, full[-2], full[-1])}) == 3
    assert full[-2]["persona_id"] == full[-1]["persona_id"] == "3"
    assert first["options"] == ["(a) first", "(b) second", "(c) third", "(d) fourth"]
    for method in pm.METHODS:
        history = pm.ingestion_history(first, method)
        assert "question" not in history and "options" not in history
        assert "turn-1" not in json.dumps(history)
        assert "Visible profile" in json.dumps(history)
        if method == "memorybank":
            _, clock, count = memory_input(history["sessions"])
            assert (clock, count) == ("2000-01-01", 1)
    prompt = json.dumps(pm.answer_messages(first["question"], "retrieved", first["options"]))
    assert "SECRET" not in json.dumps(full) + prompt
    assert "OTHER_VARIANT" not in prompt and "OTHER_PERSONA" not in prompt
    assert prompt.index("(a) first") < prompt.index("(b) second") < prompt.index("(d) fourth")
    assert pm.gold_answers(benchmark)[first["id"]] == "(b)"
    questions, _ = pm.data_files(benchmark)
    questions.write_bytes(questions.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        pm.load(benchmark, "full", tokenizer)


@pytest.mark.parametrize(("answer", "finish", "score", "invalid"), [
    ("<final_answer> (b)", "stop", 1, False),
    ("<final_answer> (a)", "stop", 0, False),
    ("second", "stop", 0, True),
    ("(b) second; <final_answer> (a)", "stop", 0, True),
    ("<final_answer> (b) (c)", "stop", 0, True),
    ("<final_answer> (b)", "length", 0, True),
    ("", "stop", 0, True),
    ("", "invalid", 0, True),
])
def test_accuracy_requires_unique_completed_official_letter(answer, finish, score, invalid):
    result = pm.score(answer, finish, "(b)")
    assert (result["score"], result["invalid_output"]) == (score, invalid)


def test_preflight_and_authorization_exclude_other_run_types(benchmark):
    base = benchmark / "artifacts/week1"
    prior = (base / "api-ledger.jsonl").read_bytes()
    overview = runner.preflight_personamem(benchmark, "persona-2")
    assert overview["historical_baseline"]["baseline_reserved_usd"] == "4.742662528"
    assert overview["authorization_created"] is False
    assert overview["snapshot_builds_all_methods"] == 24
    opts = dict(benchmark="personamem", personamem_split="persona-2",
                service_config=runner.PERSONAMEM_SERVICE, answer_config=runner.PERSONAMEM_ANSWER,
                baseline_build_methods=("mem0", "memorybank"))
    with pytest.raises(ValueError, match="experiment-increment-usd 1"):
        runner.run(benchmark, **opts)
    allowed = dict(experiment_increment_usd=1, confirm_experiment_budget=True)
    for extras in ({"campaign_increment_usd": 10}, {"confirm_shared_budget": True},
                   {"inherit_run": base / "gpt-run"}, {"answer_only_from": base / "gpt-run"}):
        with pytest.raises(ValueError, match="only its own budget"):
            runner.run(benchmark, **opts, **allowed, **extras)
    with pytest.raises(ValueError, match="legacy stores"):
        runner.run(benchmark, **opts, **allowed, resume_dir=base / "gpt-run")
    with pytest.raises(ValueError, match="new persona-2 pilot"):
        runner.run(benchmark, **{**opts, "personamem_split": "full"}, **allowed)
    assert (base / "api-ledger.jsonl").read_bytes() == prior
    assert not (base / pm.DATASET).exists()


def test_service_route_retains_jev_embedding_and_gpt_rewrite():
    config, _, routes = runner.personamem_configuration(
        ROOT, runner.PERSONAMEM_SERVICE, runner.PERSONAMEM_ANSWER, ("mem0", "memorybank"))
    historical, _ = runner.load_build_config(ROOT)
    assert config.embedding == historical.embedding and config.embedding.dimensions == 1024
    assert config.directory_selector == historical.directory_selector
    assert config.consolidation.decision_model == historical.consolidation.decision_model
    assert {route["provider"] for route in routes.values()} == {"deepseek"}
    assert routes["ours"]["observation_rewrite"]["name"] == GPT_MODEL


def catalog(context=64000, request="0"):
    return {"data": [{"id": model, "context_length": context,
                      "pricing": {"prompt": "0", "completion": "0", "request": request}}
                     for model in MODEL_PATHS]}


def ds_result(content, *, finish="stop", prompt=20):
    return {"model": "deepseek-flash", "id": "fake-answer",
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": 0,
                      "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": prompt}}


def set_context(gateway, unit, stage="ingestion", method="ours"):
    gateway.set_context({"dataset": pm.DATASET, "method": method, "stage": stage,
                         "run_id": "test-run", "unit_id": unit, "task_id": "test-task",
                         "protocol_sha256": "test-protocol"})


def experiment_gateway(path, transport, **kwargs):
    return Gateway("fake-router-token", path, 1, 1, deepseek_key="fake-deepseek-token",
                   deepseek_build_methods=pm.METHODS, transport=httpx.MockTransport(transport),
                   personamem_receipt={"experiment": pm.DATASET, "increment_usd": "1",
                                       "baseline_committed_usd": "19", "hard_bound_usd": "20"}, **kwargs)


def test_cap_is_shared_by_rewrite_jev_embeddings_and_official_attempts(tmp_path):
    sent = []

    def upstream(req):
        if req.method == "GET":
            return httpx.Response(200, json=catalog(request="0.23"))
        body = json.loads(req.content)
        sent.append(body["model"])
        return httpx.Response(200, json={"usage": {"cost": 0.24 if len(sent) == 1 else 0.23}})

    # These billed requests use the actual single gateway reservation path.
    def normal_calls(gateway):
        for model, body in ((GPT_MODEL, {"messages": [{"role": "user", "content": "rewrite"}],
                                        "response_format": {"json_schema": {"name": "observation_rewrites"}}}),
                            (JEV, {"state": "history", "questions": {"one": "answer"}}),
                            (EMBEDDING, {"input": ["history"], "dimensions": 1024})):
            gateway._request(MODEL_PATHS[model], {"model": model, **body})

    def priced_upstream(req):
        if req.method == "GET":
            return httpx.Response(200, json=catalog(request="0.24"))
        return upstream(req)

    with experiment_gateway(tmp_path, priced_upstream) as gateway:
        set_context(gateway, "pilot-build")
        normal_calls(gateway)
        assert gateway.summary()["committed_upper_usd"] == 0.70
        assert gateway.summary()["remaining_usd"] == "0.30"
    with experiment_gateway(tmp_path, priced_upstream) as gateway:
        set_context(gateway, "full-answer", stage="answer")
        with pytest.raises(GatewayError, match="exceed the authorized budget"):
            gateway.official_answer(answer_route(ROOT / runner.PERSONAMEM_ANSWER), pm.answer_messages("q", "", []))
        assert gateway.summary()["stopped"] == "week1_budget_exhausted"
        assert gateway.summary()["combined_committed_upper_usd"] == "19.70"
    assert sent == [GPT_MODEL, JEV, EMBEDDING]
    receipt_events = [event for event in runner.records(tmp_path / "api-ledger.jsonl")
                      if event["event"] == "personamem-experiment-authorized"]
    assert len(receipt_events) == 1
    with pytest.raises(ValueError, match="isolated"):
        experiment_gateway(tmp_path, priced_upstream, campaign={"increment_usd": "10"})


@pytest.mark.parametrize("probe_succeeds", [False, True])
def test_exhausted_pilot_region_refusal_gets_one_audited_probe(tmp_path, monkeypatch, probe_succeeds):
    monkeypatch.setattr(Gateway, "_sleep", lambda *_: None)
    sent = []
    refusal = {"error": {"message": "This model is not available in your region."}}
    rewrite = {"model": GPT_MODEL, "messages": [{"role": "user", "content": "Rewrite"}],
               "response_format": {"json_schema": {"name": "observation_rewrites"}}}

    def upstream(request):
        if request.method == "GET":
            return httpx.Response(200, json=catalog(request="0.001"))
        sent.append(json.loads(request.content)["model"])
        if request.url.host == "api.deepseek.com":
            return httpx.Response(200, json=ds_result('{"facts":[]}'))
        if probe_succeeds and sent.count(GPT_MODEL) == 7:
            return httpx.Response(200, json={"usage": {"cost": 0.001}})
        return httpx.Response(403, json=refusal)

    pilot = tmp_path / PERSONAMEM_PILOT
    pilot.mkdir()
    store = TaskStore(pilot / "tasks.sqlite3")
    group = "2:test:106"
    store.seed([{"id": "q", "group": group, "dataset": pm.DATASET, "sessions": []}], ["ours"], "p")
    build = store.build("ours", group)["task_id"]
    qa = store.question("ours", "q")["task_id"]
    context = {"run_id": PERSONAMEM_PILOT, "dataset": pm.DATASET, "method": "ours", "stage": "ingestion",
               "group": group, "unit_id": "0:0", "task_id": build, "protocol_sha256": "p"}
    ledger = tmp_path / "api-ledger.jsonl"
    checkpoints = tmp_path / "api-call-checkpoints.sqlite3"
    try:
        with experiment_gateway(tmp_path, upstream) as gateway:
            gateway.set_context(context)
            saved = gateway._request(CHAT, OFFICIAL_EXTRACTION)
            with pytest.raises(GatewayError, match=r"upstream request failed \(upstream_region_error\)"):
                gateway._request(CHAT, rewrite)
            old_attempts = [tuple(row) for row in gateway._checkpoints.execute(
                "SELECT * FROM call_attempts ORDER BY rowid")]
            latest = gateway._checkpoints.execute("SELECT * FROM calls WHERE status_code=403").fetchone()
            completed = json.loads(latest["completed_json"])
            for changes in ({"actual_cost_usd": 0.001}, {"request_id": "gen-uncertain"},
                            {"upstream_error": {"message": "unknown region billing"}},
                            {"failure": "upstream_http_error"}, {"provider": "deepseek"}):
                assert not gateway._is_pilot_region_refusal(latest, {**completed, **changes}, context)
            spent = gateway.spent_usd
        assert sent == ["deepseek-flash"] + [GPT_MODEL] * 6
        assert len(old_attempts) == 5
        before = ledger.read_bytes()

        for _ in range(runner.MAX_TASK_ATTEMPTS):
            store.fail(build, "ingestion", {"message": "previous 403 region refusal", "retryable": True})
        assert store.get(qa)["state"] == "blocked"
        assert set(store.requeue(runner.MAX_TASK_ATTEMPTS, checkpoints)) == {build, qa}
        with pytest.raises(ValueError, match="history"):
            store.require_history(qa)

        with experiment_gateway(tmp_path, upstream) as gateway:
            gateway.set_context(context)
            assert gateway._request(CHAT, OFFICIAL_EXTRACTION) == saved
            changed = {**rewrite, "messages": [{"role": "user", "content": "Changed rewrite"}]}
            with pytest.raises(GatewayError, match="frozen call checkpoint"):
                gateway._request(CHAT, changed)
            assert ledger.read_bytes() == before
            gateway.set_context(context)
            assert gateway._request(CHAT, OFFICIAL_EXTRACTION) == saved
            if probe_succeeds:
                result = gateway._request(CHAT, rewrite)
            else:
                with pytest.raises(GatewayError, match="re-probe made a new request.*will not be repeated") as error:
                    gateway._request(CHAT, rewrite)
                store.fail(build, "ingestion", {"message": str(error.value), "status_code": 403})
                assert store.get(qa)["state"] == "blocked"
                assert not store.requeue(runner.MAX_TASK_ATTEMPTS, checkpoints)
            archived = [tuple(row) for row in gateway._checkpoints.execute("SELECT * FROM call_attempts ORDER BY rowid")]
            assert archived[:5] == old_attempts
            assert len(archived) == 6 and archived[-1][3] == latest["call_id"]
            assert gateway.spent_usd == pytest.approx(spent + (0.001 if probe_succeeds else 0))
            assert gateway.summary()["reserved_usd"] == 0
        assert ledger.read_bytes().startswith(before)
        reservation, completion = list(runner.records(ledger))[-2:]
        assert [reservation["event"], completion["event"]] == ["reservation", "completed"]
        assert reservation["call_id"] == completion["call_id"] != latest["call_id"]
        assert reservation["personamem_region_reprobe"] == {"superseded_call_id": latest["call_id"], "attempt": 7}

        with experiment_gateway(tmp_path, upstream) as gateway:
            gateway.set_context(context)
            assert gateway._request(CHAT, OFFICIAL_EXTRACTION) == saved
            if probe_succeeds:
                assert gateway._request(CHAT, rewrite) == result
            else:
                with pytest.raises(GatewayError, match="re-probe made a new request.*will not be repeated"):
                    gateway._request(CHAT, rewrite)
        assert sent == ["deepseek-flash"] + [GPT_MODEL] * 7
    finally:
        store.close()


@pytest.mark.parametrize("failure", [httpx.ConnectError, httpx.ConnectTimeout])
def test_automatic_proven_unsent_retry_and_unknown_billing_stop(tmp_path, monkeypatch, failure):
    attempts = []

    def upstream(req):
        if req.method == "GET":
            return httpx.Response(200, json=catalog(request="0.2"))
        attempts.append(req.url.host)
        if len(attempts) == 1:
            raise failure("mocked unsent", request=req)
        if len(attempts) == 2:
            return httpx.Response(200, json=ds_result("", finish="length"))
        return httpx.Response(200, json={"id": "unknown", "usage": {}})

    route = answer_route(ROOT / runner.PERSONAMEM_ANSWER)
    with experiment_gateway(tmp_path, upstream) as gateway:
        monkeypatch.setattr(gateway, "_sleep", lambda *_: None)
        set_context(gateway, "answer", stage="answer")
        assert gateway.official_answer(route, pm.answer_messages("q", "", [])) == ("", "length")
        set_context(gateway, "embed")
        with pytest.raises(GatewayError):
            gateway._request(MODEL_PATHS[EMBEDDING], {"model": EMBEDDING, "input": ["history"]})
        assert gateway.summary()["reserved_usd"] == 0.2
        assert gateway.summary()["blocking_unknown_cost_calls"] == 1
        assert gateway.stopped == "week1_cost_unknown"
    with experiment_gateway(tmp_path, upstream) as gateway:
        set_context(gateway, "answer-after-unknown", stage="answer")
        with pytest.raises(GatewayError, match="paid requests stopped"):
            gateway.official_answer(route, pm.answer_messages("q", "", []))
        assert gateway.summary()["reserved_usd"] == 0.2
    assert len(attempts) == 3


def test_formal_runner_uses_independent_snapshots_and_auto_continues(benchmark, monkeypatch):
    # Only memory behavior and vendor I/O are faked. The runner, ledger,
    # watchdog, scoring, reports, and task/index checkpoints are real.
    historical = benchmark / "artifacts/week1"
    experiment = historical / pm.DATASET
    prior = (historical / "api-ledger.jsonl").read_bytes()
    ingests, searches, prompts = [], [], []
    timeouts = []

    def upstream(req):
        if req.method == "GET":
            return httpx.Response(200, json=catalog())
        body = json.loads(req.content)
        assert req.url.host == "api.deepseek.com" and body["thinking"] == {"type": "disabled"}
        if not timeouts:
            timeouts.append(req)
            raise httpx.ReadError("mock pilot read hang", request=req)
        prompts.append(body["messages"])
        full_started = (experiment / pm.source_manifest(benchmark)["splits"]["full"]["id"]).is_dir()
        if full_started:
            return httpx.Response(200, json=ds_result("<final_answer> (b)", finish="length", prompt=999_000))
        letter = "a" if "question q0\n" in body["messages"][1]["content"] else "b"
        return httpx.Response(200, json=ds_result(f"<final_answer>({letter})</final_answer>", prompt=1_000))

    class MockGateway(Gateway):
        def __init__(self, *args, **kwargs):
            if kwargs.get("personamem_receipt"):
                kwargs["transport"] = httpx.MockTransport(upstream)
            super().__init__(*args, **kwargs)

    def memory(method, path):
        class Store:
            def ingest(self, example):
                assert set(example) == {"group", "sessions"}
                rows = [message["content"] for s in example["sessions"] for message in s["messages"]]
                self.add(rows)

            def ingest_unit(self, example, unit):
                assert set(example) == {"group", "sessions"}
                self.add([message["content"] for message in unit["messages"]])

            def add(self, rows):
                file = path / "memory.json"
                assert not file.exists()
                file.write_text(json.dumps(rows))
                ingests.append((method, path, rows))

            def search(self, question, *_):
                rows = json.loads((path / "memory.json").read_text())
                searches.append((method, question, rows))
                (path / "memory.json").write_text(json.dumps(["QUERY_MUTATION"]))
                return [{"id": "same-evidence", "content": "same evidence", "score": None}]

            def close(self):
                pass

        return Store()

    monkeypatch.setattr(runner, "Gateway", MockGateway)
    monkeypatch.setattr(MockGateway, "_sleep", lambda *_: None)
    monkeypatch.setattr(runner, "NativeMemory", lambda root, path, *_args, **_kwargs: memory("ours", path))
    monkeypatch.setattr(runner, "BaselineProcess", lambda root, path, method, *_: memory(method, path))
    monkeypatch.setattr(runner, "MemoryBankProcess", lambda root, path, *_, **_kwargs: memory("memorybank", path))
    monkeypatch.setattr(runner, "snapshot_authors", lambda *_: None)
    monkeypatch.setattr(runner, "baseline_sources", lambda *_: {})
    for name in ("src", "prompts", "uv.lock", "pyproject.toml", "data/week1/envs"):
        dest = benchmark / name
        if "." in dest.name:
            shutil.copyfile(ROOT / name, dest)
        else:
            dest.mkdir(parents=True)
    for method in ("mem0", "memorybank"):
        (benchmark / f"data/week1/envs/{method}-requirements.lock").write_text("test lock")

    operational_file = benchmark / "src/week1_gateway.py"
    operational_file.write_text("OLD_VALIDATOR = True\n")
    prompt_file = benchmark / "prompts/pinned.txt"
    prompt_file.write_text("Pinned prompt\n")

    opts = dict(benchmark="personamem", personamem_split="persona-2",
                experiment_increment_usd=1, confirm_experiment_budget=True,
                service_config=runner.PERSONAMEM_SERVICE, answer_config=runner.PERSONAMEM_ANSWER,
                baseline_build_methods=("mem0", "memorybank"))
    full = runner.run(benchmark, **opts)
    pilot = experiment / pm.source_manifest(benchmark)["splits"]["persona-2"]["id"]
    pilot_metrics = json.loads((pilot / "metrics.json").read_text())
    full_metrics = json.loads((full / "metrics.json").read_text())
    assert pilot_metrics["complete"] and not pilot_metrics["official_full_complete"]
    assert len(pilot_metrics["metrics"]) == 3
    for row in pilot_metrics["metrics"].values():
        assert row["accuracy"] == row["score"] == 0
        assert row["invalid_outputs"] == 28
        assert row["official_accuracy"] == 27 / 28
    assert "Official accuracy" in (pilot / "report.md").read_text()
    assert full_metrics["split"] == "full" and full_metrics["status"] == "budget-stopped"
    assert not full_metrics["official_full_complete"]
    assert pilot_metrics["budget"]["spent_usd"] == pytest.approx(0.0252)
    assert pilot_metrics["budget"]["reserved_usd"] == float(UPPER)
    assert sum(row["unknown_cost_calls"] for row in pilot_metrics["api_stages"].values()) == 1
    assert full_metrics["budget"]["spent_usd"] == pytest.approx(0.6246)
    assert sum(row["invalid_outputs"] for row in full_metrics["metrics"].values()) == 2
    for row in full_metrics["metrics"].values():
        assert row["official_accuracy"] == (1.0 if row["evaluated"] else None)
    assert len(prompts) == 84 + 2
    assert (historical / "api-ledger.jsonl").read_bytes() == prior
    assert not any("SECRET" in json.dumps(prompt) for prompt in prompts)
    q0 = [prompt for prompt in prompts[:84] if "User message:\nquestion q0\n" in prompt[1]["content"]]
    assert len(q0) == 3 and q0[0] == q0[1] == q0[2]
    visible_q0 = [(method, rows) for method, question, rows in searches[:84] if question == "question q0"]
    assert {method for method, _ in visible_q0} == set(pm.METHODS)
    assert all(len(rows) == 1 and rows[0].endswith("Visible profile") for _, rows in visible_q0)
    assert not any("QUERY_MUTATION" in rows for _, _, rows in searches)
    pilot_builds = [(method, path) for method, path, _ in ingests if path.is_relative_to(pilot)]
    assert len(pilot_builds) == 24
    assert len({path.parent.parent for method, path in pilot_builds if method == "memorybank"}) == 8

    # The full-stage resume restores and refuses further billed attempts.
    assert runner.run(benchmark, **{**opts, "personamem_split": "full"}, resume_dir=full) == full
    assert len(prompts) == 86
    assert json.loads((full / "metrics.json").read_text())["status"] == "budget-stopped"
    receipt_path = experiment / "experiment-authorization.json"
    founding_bytes = receipt_path.read_bytes()
    founding = json.loads(founding_bytes)
    assert runner.personamem_pilot_pass(pilot, founding)
    pass_metrics = pilot / "metrics.json"
    for patch in ({"complete": False}, {"status": "budget-stopped"},
                  {"task_counts": {"build": {"success": 23}, "qa": {"success": 84}}}):
        runner.write_json(pass_metrics, {**pilot_metrics, **patch})
        assert not runner.personamem_pilot_pass(pilot, founding)
    runner.write_json(pass_metrics, pilot_metrics)

    runner.authorize_personamem_increment(benchmark, increment=11, confirm_experiment=True, budget_usd=20)
    with pytest.raises(ValueError, match="experiment-increment-usd 11"):
        runner.run(benchmark, **opts, resume_dir=pilot)
    raised = {**opts, "experiment_increment_usd": 11}
    operational_file.write_text("OLD_VALIDATOR = False\n")
    with pytest.raises(ValueError, match="frozen experiment protocol changed"):
        runner.run(benchmark, **raised, resume_dir=pilot)
    runner.amend_code(benchmark, pilot, "record fixture operational validator")
    prompt_file.write_text("Changed prompt\n")
    with pytest.raises(ValueError, match="frozen experiment protocol changed"):
        runner.run(benchmark, **raised, resume_dir=pilot)
    prompt_file.write_text("Pinned prompt\n")
    assert runner.run(benchmark, **raised, resume_dir=pilot) == full
    assert json.loads((pilot / "manifest.json").read_text())["personamem"]["receipt"] == founding
    assert receipt_path.read_bytes() == founding_bytes
    assert len(prompts) == 86  # Successful tasks did not send model requests again.
    task_store = TaskStore(pilot / "tasks.sqlite3")
    try:
        task_store.connection.execute("UPDATE tasks SET index_path = ? WHERE kind = 'build'",
                                      (str(historical / "old-gpt-index"),))
        task_store.connection.commit()
        with pytest.raises(ValueError, match="outside its method and snapshot"):
            runner.verify_personamem_indexes(pilot, task_store)
    finally:
        task_store.close()


@pytest.mark.parametrize(("response", "gold", "expected"), [
    ("<final_answer>(a)</final_answer>", "(a)", (True, "(a)")),
    ("<final_answer>(b)</final_answer>", "(a)", (False, "(b)")),
    ("<final_answer>(b)</final_answer>", "(b)", (True, "(b)")),
    ("(B) <final_answer> no choice", " (b) ", (True, "no choice")),
    ("<final_answer>(a)<final_answer> B </final_answer> ", "(b)", (True, "B")),
    ("a and b <final_answer> (C) (C)", "(c)", (True, "(C) (C)")),
    ("(a) and (b)", "a", (False, "(a) and (b)")),
    ("  ", "a", (False, "")),
])
def test_official_extract_answer(response, gold, expected):
    assert runner.official_extract_answer(response, gold) == expected


def stopped_experiment(root, *, unknown=None, reject=True, spent="0.712460928"):
    historical = root / "artifacts/week1"
    experiment = historical / pm.DATASET
    experiment.mkdir()
    baseline = Gateway.personamem_baseline(historical)
    receipt = {"experiment": pm.DATASET, "increment_usd": "1", **baseline,
               "hard_bound_usd": "19.739883200", "protocol": "a" * 64}
    runner.write_json(experiment / "experiment-authorization.json", receipt)
    gateway = Gateway("fake-router", experiment, 1, 1, deepseek_key="fake-deepseek",
                      personamem_receipt=receipt, deepseek_build_methods=pm.METHODS)
    gateway._append({"event": "personamem-experiment-authorized", "receipt": receipt})
    gateway._record_reservation({"call_id": "settled", "cost_quoted_upper_usd": "0.9"})
    gateway._record_completion({"call_id": "settled", "actual_cost_usd": spent, "context": {}})
    if unknown:
        gateway._record_reservation({"call_id": "unknown", "cost_quoted_upper_usd": "0.2"})
        gateway._record_completion({"call_id": "unknown", "actual_cost_usd": None,
                                    "stop_reason": unknown})
    if reject:
        gateway._append({"event": "rejected", "code": "week1_budget_exhausted"})
    return experiment, receipt


SETTLEMENT_ID = "9e2f5a99b157444992b6b14f525bfc48"
SETTLEMENT_UPPER = "0.3049152"
SETTLEMENT_CONTEXT = {
    "dataset": pm.DATASET, "run_id": PERSONAMEM_PILOT, "method": "ours", "stage": "ingestion",
    "group": "2:1621543a17bd464feaf4ba73d83d579d0160987536bde8725ac29131ecf235c3:106",
    "task_id": "build:ours:86c231de1c11f2f3ef8a9b27de1896b79133e1c5d2fe5f92a2a73e5e94634843",
    "unit_id": "0:0", "question_id": "history", "protocol_sha256": "fixture-protocol",
}
OFFICIAL_EXTRACTION = {
    "model": "deepseek-flash", "max_tokens": 4096, "temperature": 0,
    "messages": [{"role": "system", "content": "Extract grounded facts."}],
    "response_format": {"type": "json_schema", "json_schema": {"name": "grounded_facts", "schema": {}}},
}


def isolated_gateway(experiment, receipt, upstream=None, **kwargs):
    return Gateway("fake-router", experiment, 11, 11, deepseek_key="fake-deepseek",
                   personamem_receipt=receipt, deepseek_build_methods=pm.METHODS,
                   transport=httpx.MockTransport(upstream) if upstream is not None else None, **kwargs)


@pytest.fixture
def settlement_experiment(benchmark):
    experiment, receipt = stopped_experiment(benchmark, spent="0.770248526")
    runner.authorize_personamem_increment(benchmark, increment=11, confirm_experiment=True, budget_usd=20)
    gateway = isolated_gateway(experiment, receipt)
    gateway._restore()
    gateway._open_checkpoints()
    gateway.set_context(SETTLEMENT_CONTEXT)
    body = official_build_body("ours", OFFICIAL_EXTRACTION)
    identity, _ = gateway._checkpoint_call(DEEPSEEK_PATH, body)
    reservation = {"call_id": SETTLEMENT_ID, "context": SETTLEMENT_CONTEXT,
                   "provider": "deepseek", "origin": DEEPSEEK_URL, "endpoint": DEEPSEEK_PATH,
                   "model": "deepseek-flash", "cost_quoted_upper_usd": float(SETTLEMENT_UPPER)}
    gateway._reserve_checkpoint(identity, reservation)
    gateway._complete_checkpoint(identity, {**reservation, "latency_seconds": 120.1,
        "actual_cost_usd": None, "usage": None, "http_status": None, "request_id": None,
        "cost_status": "unknown", "failure": "AttemptDeadlineExceeded",
        "stop_reason": "week1_deepseek_billing_unknown"}, None, False)
    gateway._checkpoints.close()
    gateway._save_summary()
    return experiment, receipt


def settle(root):
    return runner.settle_personamem_call(root, SETTLEMENT_ID, SETTLEMENT_UPPER, authorize=True)


def file_snapshot(path):
    return path.read_bytes(), path.stat().st_mtime_ns


def test_personamem_settlement_is_exact_append_only_and_idempotent(benchmark, settlement_experiment,
                                                                 monkeypatch, capsys):
    experiment, receipt = settlement_experiment
    ledger = experiment / "api-ledger.jsonl"
    summary = experiment / "budget-summary.json"
    before = json.loads(summary.read_bytes())
    assert before["spent_usd"] == 0.770248526 and before["reserved_usd"] == 0.3049152
    assert before["stopped"] == "week1_deepseek_billing_unknown"
    original = ledger.read_bytes()
    preserved = [experiment.parent / ledger.name, experiment / "experiment-authorization.json",
                 experiment / PERSONAMEM_INCREMENT_AUDIT, experiment / "api-call-checkpoints.sqlite3"]
    snapshots = [file_snapshot(path) for path in preserved]
    monkeypatch.setattr(runner, "__file__", str(benchmark / "src/week1_runner.py"))
    monkeypatch.setattr(sys, "argv", ["week1_runner", "settle-personamem-call", "--benchmark", "personamem",
        "--call-id", SETTLEMENT_ID, "--confirm-upper-usd", SETTLEMENT_UPPER, "--authorize-conservative-settlement"])
    runner.main()
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "settled" and result["conservative_spent_usd"] == SETTLEMENT_UPPER
    after = json.loads(summary.read_bytes())
    assert after["spent_usd"] == 1.075163726 and after["reserved_usd"] == 0
    assert after["committed_upper_usd"] == before["committed_upper_usd"] == 1.075163726
    assert after["remaining_usd"] == before["remaining_usd"] == "9.924836274"
    assert after["budget_usd"] == after["normal_limit_usd"] == 11 and after["stopped"] is None
    assert after["unknown_cost_calls"] == 0 and after["experiment_receipt"] == receipt
    assert receipt["increment_usd"] == "1" and receipt["baseline_reserved_usd"] == "4.742662528"
    assert receipt["hard_bound_usd"] == "19.739883200"
    published = ledger.read_bytes()
    assert published.startswith(original)
    event = json.loads(published[len(original):])
    assert event["event"] == PERSONAMEM_SETTLEMENT and event["call_id"] == SETTLEMENT_ID
    assert event["cost_status"] == "authorized_conservative_upper" and event["actual_cost_usd"] is None
    assert settle(benchmark)["status"] == "already_settled"
    assert ledger.read_bytes() == published and json.loads(summary.read_bytes()) == after
    assert [file_snapshot(path) for path in preserved] == snapshots

    pilot = experiment / PERSONAMEM_PILOT
    pilot.mkdir()
    TaskStore(pilot / "tasks.sqlite3").close()
    runner.write_json(pilot / "selection.json", {"examples": []})
    runner.write_json(pilot / "manifest.json", {"run_id": PERSONAMEM_PILOT, "benchmark": "personamem",
        "methods": ["ours"], "status": "budget-stopped", "personamem": {"split": "persona-2", "subset_id": pilot.name}})
    stage = runner.report(pilot)["api_stages"]["ours/ingestion"]
    assert stage["confirmed_cost_usd"] == 0 and stage["unknown_cost_calls"] == 0
    assert stage["conservative_spent_usd"] == 0.3049152


OPENROUTER_ESTIMATES = [
    ("9bd52a214c0c412ca87d9ec0060282d4", "b51b2eec3129461b9e314481aa54bacd", "1:0",
     "2026-11-25T04:21:17.524811+00:00", "2026-11-25T04:25:36.906039+00:00"),
    ("320d500040ea41109219a9a170f9b00d", "981fd3e3d81446d8878d3b5074b59d0c", "3:0",
     "2026-11-25T04:29:14.736194+00:00", "2026-11-25T04:33:43.953384+00:00"),
]
ESTIMATE_UPPER = "0.0216576"


@pytest.fixture
def estimate_experiment(benchmark, settlement_experiment):
    experiment, receipt = settlement_experiment
    settle(benchmark)
    gateway = isolated_gateway(experiment, receipt)
    gateway._restore()
    gateway._open_checkpoints()
    for call_id, retry_id, unit, _, _ in OPENROUTER_ESTIMATES:
        context = {**SETTLEMENT_CONTEXT,
                   "group": "2:1621543a17bd464feaf4ba73d83d579d0160987536bde8725ac29131ecf235c3:112",
                   "task_id": "build:ours:e86ca617985690705d7cc065275809070b4f7cf87ea76d8f44d0659c2d2a89c5",
                   "unit_id": unit}
        gateway.set_context(context)
        identity, _ = gateway._checkpoint_call(CHAT, {"model": GPT_MODEL})
        reservation = {"call_id": call_id, "context": context, "endpoint": CHAT,
                       "model": GPT_MODEL, "cost_quoted_upper_usd": float(ESTIMATE_UPPER)}
        completed = {**reservation, "actual_cost_usd": None, "usage": None, "http_status": None,
                     "request_id": None, "resolved_model": None, "upstream_error": None, "stop_reason": None,
                     "cost_status": "unknown", "failure": "AttemptDeadlineExceeded", "latency_seconds": 259.0}
        gateway._reserve_checkpoint(identity, reservation)
        gateway._complete_checkpoint(identity, completed, None, False)
        row = gateway._checkpoints.execute("SELECT * FROM calls WHERE call_id=?", (call_id,)).fetchone()
        gateway._supersede(row)
        retry = {**reservation, "call_id": retry_id}
        gateway._reserve_checkpoint(identity, retry)
        gateway._complete_checkpoint(identity, {**completed, **retry, "actual_cost_usd": 0.01,
            "cost_status": "confirmed", "http_status": 200, "failure": None}, {"usage": {"cost": 0.01}}, True)
    gateway._checkpoints.close()
    rows = runner.records(gateway.ledger)
    for call_id, _, _, reserved_at, completed_at in OPENROUTER_ESTIMATES:
        for row in rows:
            if row.get("call_id") == call_id:
                row["timestamp"] = reserved_at if row["event"] == "reservation" else completed_at
    gateway.ledger.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return experiment, receipt


def test_openrouter_estimates_are_independent_append_only_and_resume(benchmark, estimate_experiment, monkeypatch):
    experiment, receipt = estimate_experiment
    ledger = experiment / "api-ledger.jsonl"
    preserved = [experiment.parent / ledger.name, experiment / "experiment-authorization.json",
                 experiment / PERSONAMEM_INCREMENT_AUDIT, experiment / "api-call-checkpoints.sqlite3"]
    snapshots = [file_snapshot(path) for path in preserved]
    sent = []

    def upstream(request):
        if request.method == "GET":
            return httpx.Response(200, json=catalog(request="0.1"))
        sent.append(request.url.path)
        if len(sent) == 2:
            raise httpx.ReadTimeout("new timeout", request=request)
        return httpx.Response(200, json={"usage": {"cost": 0.05}})

    embedding = {"model": EMBEDDING, "input": ["history"]}

    with isolated_gateway(experiment, receipt, upstream) as gateway:
        summary = gateway.summary()
        assert summary["stopped"] is None
        assert summary["unknown_cost_calls"] == 2
        assert summary["blocking_unknown_cost_calls"] == 0
        assert summary["reserved_usd"] == 2 * float(ESTIMATE_UPPER)
        assert summary["authorized_estimate_spent_usd"] == 0
    assert not sent
    for count, (call_id, *_rest) in enumerate(OPENROUTER_ESTIMATES, 1):
        original = ledger.read_bytes()
        result = runner.settle_personamem_call(benchmark, call_id, ESTIMATE_UPPER, authorize=True)
        assert result["status"] == "settled" and result["authorized_estimate_usd"] == ESTIMATE_UPPER
        assert result["authorized_estimate_spent_usd"] == count * float(ESTIMATE_UPPER)
        assert result["unknown_cost_calls"] == 2 - count
        assert result["blocking_unknown_cost_calls"] == 0
        assert result["reserved_usd"] == (2 - count) * float(ESTIMATE_UPPER)
        assert result["spent_usd"] == float(Decimal("1.095163726") + count * Decimal(ESTIMATE_UPPER))
        assert result["committed_upper_usd"] == 1.138478926 and result["remaining_usd"] == "9.861521074"
        assert result["budget_usd"] == 11
        published = ledger.read_bytes()
        assert published.startswith(original)
        event = json.loads(published[len(original):])
        assert event["event"] == PERSONAMEM_ESTIMATE_SETTLEMENT and event["call_id"] == call_id
        assert event["cost_status"] == "authorized_estimate" and event["actual_cost_usd"] is None
        repeated = runner.settle_personamem_call(benchmark, call_id, ESTIMATE_UPPER, authorize=True)
        assert repeated == {**result, "status": "already_settled"}
        assert ledger.read_bytes() == published
    assert result["stopped"] is None
    assert [file_snapshot(path) for path in preserved] == snapshots

    pilot = experiment / PERSONAMEM_PILOT
    pilot.mkdir()
    TaskStore(pilot / "tasks.sqlite3").close()
    runner.write_json(pilot / "selection.json", {"examples": []})
    runner.write_json(pilot / "manifest.json", {"run_id": PERSONAMEM_PILOT, "benchmark": "personamem",
        "methods": ["ours"], "status": "budget-stopped", "personamem": {"split": "persona-2", "subset_id": pilot.name}})
    stage = runner.report(pilot)["api_stages"]["ours/ingestion"]
    assert stage["confirmed_cost_usd"] == 0.02 and stage["unknown_cost_calls"] == 0
    assert stage["authorized_estimate_spent_usd"] == 0.0433152
    assert stage["conservative_spent_usd"] == 0.3049152

    with isolated_gateway(experiment, receipt, upstream) as gateway:
        monkeypatch.setattr(gateway, "_sleep", lambda *_: None)
        assert gateway.stopped is None
        for unit in ("resume", "later-timeout"):
            set_context(gateway, unit)
            assert gateway._request(MODEL_PATHS[EMBEDDING], embedding)[0] == 200
        assert len(sent) == 3
        assert gateway.stopped is None
        assert gateway.summary()["unknown_cost_calls"] == 1
        assert gateway.summary()["blocking_unknown_cost_calls"] == 0
        set_context(gateway, "other-unit")
        assert gateway._request(MODEL_PATHS[EMBEDDING], embedding)[0] == 200
        assert len(sent) == 4


@pytest.mark.parametrize("case", ["wrong-id", "wrong-amount", "no-authorization", "official-amount",
                                  "provider", "context", "resolved_model", "timestamp", "checkpoint"])
def test_openrouter_estimate_rejects_mismatches(benchmark, estimate_experiment, case):
    experiment, _ = estimate_experiment
    call_id = OPENROUTER_ESTIMATES[0][0]
    upper, authorize = ESTIMATE_UPPER, True
    ledger = experiment / "api-ledger.jsonl"
    checkpoint = experiment / "api-call-checkpoints.sqlite3"
    if case == "wrong-id":
        call_id = OPENROUTER_ESTIMATES[0][1]
    elif case == "wrong-amount":
        upper = "0.0216577"
    elif case == "no-authorization":
        authorize = False
    elif case == "official-amount":
        upper = SETTLEMENT_UPPER
    elif case == "checkpoint":
        with sqlite3.connect(checkpoint) as db:
            db.execute("UPDATE call_attempts SET failure='ReadTimeout' WHERE call_id=?", (call_id,))
    else:
        rows = runner.records(ledger)
        for row in rows:
            if row.get("call_id") != call_id:
                continue
            if case == "provider":
                row.update(provider="deepseek", origin=DEEPSEEK_URL, endpoint=DEEPSEEK_PATH, model="deepseek-flash")
            elif case == "context":
                row["context"]["unit_id"] = "9:0"
            elif case == "timestamp":
                row["timestamp"] = "2026-11-25T04:20:00.000000+00:00"
            elif row["event"] == "completed":
                row["resolved_model"] = GPT_MODEL
        ledger.write_text("".join(json.dumps(row) + "\n" for row in rows))
    paths = [ledger, checkpoint, experiment / "budget-summary.json", experiment.parent / ledger.name]
    before = [file_snapshot(path) for path in paths]
    with pytest.raises(ValueError, match="authorization|authorized PersonaMem OpenRouter|checkpoint evidence"):
        runner.settle_personamem_call(benchmark, call_id, upper, authorize=authorize)
    assert [file_snapshot(path) for path in paths] == before


def test_openrouter_estimate_repeat_recovers_summary_after_publish(benchmark, estimate_experiment, monkeypatch):
    experiment, _ = estimate_experiment
    call_id = OPENROUTER_ESTIMATES[0][0]
    ledger = experiment / "api-ledger.jsonl"
    summary = experiment / "budget-summary.json"
    before = file_snapshot(summary)

    def fail_summary(_):
        raise OSError("injected summary write failure")

    with monkeypatch.context() as patch:
        patch.setattr(Gateway, "_save_summary", fail_summary)
        with pytest.raises(OSError, match="injected summary"):
            runner.settle_personamem_call(benchmark, call_id, ESTIMATE_UPPER, authorize=True)
    assert file_snapshot(summary) == before
    published = file_snapshot(ledger)
    result = runner.settle_personamem_call(benchmark, call_id, ESTIMATE_UPPER, authorize=True)
    assert result["status"] == "already_settled"
    assert file_snapshot(ledger) == published
    refreshed = json.loads(summary.read_bytes())
    assert refreshed["authorized_estimate_spent_usd"] == float(ESTIMATE_UPPER)
    assert refreshed["unknown_cost_calls"] == 1


@pytest.mark.parametrize(("call_id", "upper", "authorize"), [
    ("different-call", SETTLEMENT_UPPER, True),
    (SETTLEMENT_ID, "0.3049153", True),
    (SETTLEMENT_ID, SETTLEMENT_UPPER, False),
])
def test_personamem_settlement_rejects_incorrect_confirmation(benchmark, settlement_experiment, call_id, upper, authorize):
    experiment, _ = settlement_experiment
    paths = [experiment / "api-ledger.jsonl", experiment / "budget-summary.json", experiment.parent / "api-ledger.jsonl"]
    before = [file_snapshot(path) for path in paths]
    with pytest.raises(ValueError, match="explicit authorization"):
        runner.settle_personamem_call(benchmark, call_id, upper, authorize=authorize)
    with pytest.raises(ValueError, match="explicit authorization"):
        Gateway.settle_campaign_call(experiment, SETTLEMENT_ID, SETTLEMENT_UPPER, authorize=True)
    assert [file_snapshot(path) for path in paths] == before


@pytest.mark.parametrize("flags", [
    ["--confirm-shared-budget"], ["--campaign-increment-usd", "10"],
    ["--run-dir", "artifacts/week1/api-ledger.jsonl"], ["--benchmark", "locomo"],
])
def test_personamem_settlement_cli_rejects_other_scopes(benchmark, settlement_experiment, monkeypatch, flags):
    experiment, _ = settlement_experiment
    paths = [experiment / "api-ledger.jsonl", experiment / "budget-summary.json", experiment.parent / "api-ledger.jsonl"]
    before = [file_snapshot(path) for path in paths]
    monkeypatch.setattr(runner, "__file__", str(benchmark / "src/week1_runner.py"))
    monkeypatch.setattr(sys, "argv", ["week1_runner", "settle-personamem-call", "--benchmark", "personamem",
        "--call-id", SETTLEMENT_ID, "--confirm-upper-usd", SETTLEMENT_UPPER, "--authorize-conservative-settlement", *flags])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
    assert [file_snapshot(path) for path in paths] == before


@pytest.mark.parametrize("changes", [
    {"call_id": "different-unknown"}, {"provider": "openrouter"}, {"actual_cost_usd": 0.012},
    {"context": {**SETTLEMENT_CONTEXT, "unit_id": "0:1"}}, {"request_id": "billed-request"},
])
def test_personamem_settlement_rejects_other_ledger_evidence(benchmark, settlement_experiment, changes):
    experiment, _ = settlement_experiment
    # Exercise ledger validation in the absence of an independent checkpoint.
    (experiment / "api-call-checkpoints.sqlite3").unlink()
    ledger = experiment / "api-ledger.jsonl"
    rows = runner.records(ledger)
    for event in rows:
        if event.get("call_id") == SETTLEMENT_ID:
            event.update(changes)
    ledger.write_text("".join(json.dumps(row) + "\n" for row in rows))
    paths = [ledger, experiment / "budget-summary.json", experiment.parent / ledger.name]
    before = [file_snapshot(path) for path in paths]
    with pytest.raises(ValueError, match="authorized unknown reserved PersonaMem extraction"):
        settle(benchmark)
    assert [file_snapshot(path) for path in paths] == before


@pytest.mark.parametrize("failure", ["historical-lock", "isolated-lock", "ledger-publish", "summary-publish"])
def test_personamem_settlement_failure_keeps_commitment(benchmark, settlement_experiment, monkeypatch, failure):
    experiment, receipt = settlement_experiment
    ledger = experiment / "api-ledger.jsonl"
    summary = experiment / "budget-summary.json"
    ledger_before, summary_before = file_snapshot(ledger), file_snapshot(summary)

    def fail_write(*_):
        raise OSError("injected pre-publish failure")

    with monkeypatch.context() as patch:
        if failure.endswith("-lock"):
            directory = experiment if failure == "isolated-lock" else experiment.parent
            with (directory / "gateway.lock").open("r") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with pytest.raises(BlockingIOError):
                    settle(benchmark)
        else:
            patch.setattr(Gateway, "_publish_settlement" if failure == "ledger-publish" else "_save_summary", fail_write)
            with pytest.raises(OSError, match="injected"):
                settle(benchmark)
    assert file_snapshot(summary) == summary_before
    restored = isolated_gateway(experiment, receipt)
    restored._restore()
    assert restored.summary()["committed_upper_usd"] == 1.075163726
    if failure == "summary-publish":
        assert restored.stopped is None and restored.summary()["spent_usd"] == 1.075163726
        assert settle(benchmark)["status"] == "already_settled"
        assert json.loads(summary.read_bytes())["stopped"] is None
    else:
        assert file_snapshot(ledger) == ledger_before
        assert restored.stopped == "week1_deepseek_billing_unknown"
        assert restored.summary()["reserved_usd"] == 0.3049152


def test_personamem_settlement_preserves_other_billing_stop(benchmark, settlement_experiment):
    experiment, receipt = settlement_experiment
    gateway = isolated_gateway(experiment, receipt)
    gateway._restore()
    gateway._record_reservation({"call_id": "separate-unknown", "cost_quoted_upper_usd": "0.2"})
    gateway._record_completion({"call_id": "separate-unknown", "actual_cost_usd": None,
                                "stop_reason": "week1_cost_unknown"})
    result = settle(benchmark)
    assert result["stopped"] == "week1_cost_unknown"
    assert result["spent_usd"] == 1.075163726 and result["reserved_usd"] == 0.2
    assert result["committed_upper_usd"] == 1.275163726 and result["blocking_unknown_cost_calls"] == 1


def test_settled_extraction_replays_with_fresh_reservations_after_read_hang(benchmark, settlement_experiment, monkeypatch):
    experiment, receipt = settlement_experiment
    settle(benchmark)
    attempts = []
    release = Event()
    result = ds_result('{"facts":[]}')

    def upstream(request):
        if request.method == "GET":
            return httpx.Response(200, json=catalog())
        attempts.append(request)
        if len(attempts) == 1:
            release.wait(timeout=5)
        return httpx.Response(200, json=result)

    gateway = isolated_gateway(experiment, receipt, upstream, attempt_deadline_seconds=0.1)
    monkeypatch.setattr(gateway, "_sleep", lambda *_: None)
    try:
        with gateway, runner.routed_clients(
                gateway.url, gateway.local_request_timeout, gateway.local_request_timeout):
            gateway.set_context(SETTLEMENT_CONTEXT)
            with httpx.Client(transport=runner.GatewayTransport(gateway.url, gateway.local_request_timeout)) as http:
                response = http.post(gateway.url + CHAT, json=OFFICIAL_EXTRACTION)
            assert (response.status_code, response.json()) == (200, result)
            assert len(attempts) == 2
            assert all(req.extensions["timeout"]["read"] == 0.1 for req in attempts)
    finally:
        release.set()
    rows = runner.records(gateway.ledger)
    completions = [row for row in rows if row["event"] == "completed" and row.get("provider") == "deepseek"]
    assert len({row["call_id"] for row in completions}) == len(completions) == 3
    assert completions[1]["failure"] == "AttemptDeadlineExceeded" and completions[1]["cost_status"] == "unknown"
    assert all(completions[1][key] is None for key in ("stop_reason", "actual_cost_usd", "usage", "http_status", "request_id"))
    assert sum(row["event"] == PERSONAMEM_SETTLEMENT for row in rows) == 1
    with isolated_gateway(experiment, receipt, upstream) as resumed:
        gateway_summary = resumed.summary()
        expected_spent = Decimal("1.075163726") + deepseek_cost(result, 4096)
        assert gateway_summary["stopped"] is None
        assert gateway_summary["unknown_cost_calls"] == 1
        assert gateway_summary["blocking_unknown_cost_calls"] == 0
        assert gateway_summary["reserved_usd"] == float(SETTLEMENT_UPPER)
        assert gateway_summary["spent_usd"] == float(expected_spent)
        assert gateway_summary["committed_upper_usd"] == float(expected_spent + Decimal(SETTLEMENT_UPPER))
        resumed.set_context(SETTLEMENT_CONTEXT)
        assert resumed._request(CHAT, OFFICIAL_EXTRACTION) == (200, result)
        assert len(attempts) == 2


@pytest.mark.parametrize("failure", [httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.WriteTimeout,
                                      gateway_module.AttemptDeadlineExceeded])
def test_transport_retry_limit_allows_other_units(settlement_experiment, benchmark, monkeypatch, failure):
    experiment, receipt = settlement_experiment
    settle(benchmark)
    sent = []
    waits = []
    result = ds_result('{"facts":[]}')

    def upstream(request):
        if request.method == "GET":
            return httpx.Response(200, json=catalog())
        sent.append(request.url.path)
        if len(sent) <= gateway_module.OFFICIAL_SETTINGS["retries"] + 1:
            raise failure("offline transport interruption")
        return httpx.Response(200, json=result)

    limit = gateway_module.OFFICIAL_SETTINGS["retries"] + 1
    with isolated_gateway(experiment, receipt, upstream) as gateway:
        monkeypatch.setattr(gateway, "_sleep", waits.append)
        gateway.set_context(SETTLEMENT_CONTEXT | {"run_id": "personamem-v1-32k-full", "unit_id": "0:1"})
        with pytest.raises(GatewayError, match=failure.__name__) as error:
            gateway._request(CHAT, OFFICIAL_EXTRACTION)
        assert error.value.code == "week1_upstream_error"
        summary = gateway.summary()
        assert summary["stopped"] is None
        assert summary["allow_unconfirmed_costs"] is False
        assert summary["unknown_cost_calls"] == limit
        assert summary["blocking_unknown_cost_calls"] == 0
        assert summary["reserved_usd"] == float(Decimal(SETTLEMENT_UPPER) * limit)
        assert summary["spent_usd"] == 1.075163726
        assert waits == [gateway_module.backoff_seconds(attempt) for attempt in range(1, limit)]
        gateway.set_context(SETTLEMENT_CONTEXT | {"run_id": "personamem-v1-32k-full", "unit_id": "0:2"})
        assert gateway._request(CHAT, OFFICIAL_EXTRACTION) == (200, result)
        assert gateway.summary()["reserved_usd"] == summary["reserved_usd"]
    assert sent == [DEEPSEEK_PATH] * (limit + 1)
    unknowns = [row for row in runner.records(gateway.ledger)
                if row["event"] == "completed" and row.get("cost_status") == "unknown"
                and row["call_id"] != SETTLEMENT_ID]
    assert len({row["call_id"] for row in unknowns}) == limit
    assert all(row["actual_cost_usd"] is None and not gateway_module.uncharged(row) for row in unknowns)


@pytest.mark.parametrize("repair_completion", [False, True])
def test_resume_keeps_original_full_run_connection_unknown(benchmark, monkeypatch, repair_completion):
    experiment, receipt = stopped_experiment(benchmark, spent="0.95")
    runner.authorize_personamem_increment(benchmark, increment=11, confirm_experiment=True, budget_usd=20)
    original_id = "d81ca8480e524f59927379c26fa9d5d8"
    context = SETTLEMENT_CONTEXT | {"run_id": "personamem-v1-32k-full", "group": "fixture:169"}
    gateway = isolated_gateway(experiment, receipt)
    gateway._restore()
    gateway._open_checkpoints()
    gateway.set_context(context)
    identity, _ = gateway._checkpoint_call(DEEPSEEK_PATH, official_build_body("ours", OFFICIAL_EXTRACTION))
    reservation = {"call_id": original_id, "context": context, "provider": "deepseek", "origin": DEEPSEEK_URL,
                   "endpoint": DEEPSEEK_PATH, "model": "deepseek-flash", "cost_quoted_upper_usd": 0.3049152}
    gateway._reserve_checkpoint(identity, reservation)
    completion = reservation | {
        "cost_status": "unknown", "failure": "RemoteProtocolError", "stop_reason": None,
        "actual_cost_usd": None, "usage": None, "http_status": None, "request_id": None,
    }
    with monkeypatch.context() as patch:
        if repair_completion:
            # SQLite committed the completion before the ledger append was interrupted.
            patch.setattr(gateway, "_record_completion", lambda _: None)
        gateway._complete_checkpoint(identity, completion, None, False)
    gateway._checkpoints.close()
    original = gateway.ledger.read_bytes()
    sent = []
    result = ds_result('{"facts":[]}')

    def upstream(request):
        if request.method == "GET":
            return httpx.Response(200, json=catalog())
        sent.append(request)
        if len(sent) == 1:
            raise httpx.RemoteProtocolError("another disconnect")
        return httpx.Response(200, json=result)

    with isolated_gateway(experiment, receipt, upstream) as resumed:
        monkeypatch.setattr(resumed, "_sleep", lambda _: None)
        assert resumed.stopped is None
        assert resumed.summary()["reserved_usd"] == 0.3049152
        assert resumed.summary()["spent_usd"] == 0.95
        assert resumed.summary()["unknown_cost_calls"] == 1
        assert resumed.summary()["blocking_unknown_cost_calls"] == 0
        resumed.set_context(context | {"unit_id": "0:1"})
        assert resumed._request(CHAT, OFFICIAL_EXTRACTION) == (200, result)
        resumed.set_context(context)
        assert resumed._request(CHAT, OFFICIAL_EXTRACTION) == (200, result)
        assert resumed.summary()["reserved_usd"] == 0.6098304
        assert resumed.summary()["unknown_cost_calls"] == 2
        assert resumed.summary()["blocking_unknown_cost_calls"] == 0
        assert resumed.summary()["spent_usd"] == float(Decimal("0.95") + 2 * deepseek_cost(result, 4096))
    assert len(sent) == 3
    assert gateway.ledger.read_bytes().startswith(original)
    assert [row["event"] for row in runner.records(gateway.ledger) if row.get("call_id") == original_id] == [
        "reservation", "completed",
    ]
    with pytest.raises(ValueError, match="authorized call ID"):
        runner.settle_personamem_call(benchmark, original_id, SETTLEMENT_UPPER, authorize=True)


TOPUP_ID = "abd3b625f57941b5bc59c1280d9c1412"
TOPUP_CONNECTION_ID = "d81ca8480e524f59927379c26fa9d5d8"
TOPUP_CONTEXT = SETTLEMENT_CONTEXT | {"run_id": "personamem-v1-32k-full", "group": "fixture:169"}


@pytest.fixture
def offline_gateway_server(monkeypatch):
    class OfflineServer:
        server_port = 0

        def __init__(self, address, handler):
            pass

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    # These tests call the gateway in-process and mock all upstream requests.
    monkeypatch.setattr(gateway_module, "ThreadingHTTPServer", OfflineServer)


@pytest.fixture
def topup_experiment(benchmark, offline_gateway_server):
    experiment, receipt = stopped_experiment(benchmark, spent="0.95")
    runner.authorize_personamem_increment(benchmark, increment=11, confirm_experiment=True, budget_usd=20)
    gateway = isolated_gateway(experiment, receipt)
    gateway._restore()
    gateway._open_checkpoints()
    gateway._record_reservation({"call_id": "prior-spend", "cost_quoted_upper_usd": 1.653911018})
    gateway._record_completion({"call_id": "prior-spend", "actual_cost_usd": 1.653911018})
    reservation = {"context": TOPUP_CONTEXT, "provider": "deepseek", "origin": DEEPSEEK_URL,
                   "endpoint": DEEPSEEK_PATH, "model": "deepseek-flash", "cost_quoted_upper_usd": 0.3049152}
    unknown = {"cost_status": "unknown", "actual_cost_usd": None, "usage": None, "request_id": None,
               "upstream_error": None}
    gateway.set_context(TOPUP_CONTEXT)
    identity, _ = gateway._checkpoint_call(DEEPSEEK_PATH, official_build_body("ours", OFFICIAL_EXTRACTION))
    connection = reservation | {"call_id": TOPUP_CONNECTION_ID}
    gateway._reserve_checkpoint(identity, connection)
    gateway._complete_checkpoint(identity, connection | unknown | {
        "failure": "RemoteProtocolError", "http_status": None, "stop_reason": None,
    }, None, False)
    gateway._supersede(gateway._checkpoints.execute("SELECT * FROM calls").fetchone())
    billing = reservation | {"call_id": TOPUP_ID}
    gateway._reserve_checkpoint(identity, billing)
    gateway._complete_checkpoint(identity, billing | unknown | {
        "failure": "upstream_http_error", "http_status": 402, "stop_reason": "week1_deepseek_billing_unknown",
    }, None, False)
    runner.write_json(experiment / "budget-summary.json", gateway.summary() | {
        "stopped": "week1_deepseek_billing_unknown", "blocking_unknown_cost_calls": 1,
    })
    gateway._checkpoints.close()
    return experiment, receipt


@pytest.mark.parametrize("retry_status", [200, 402])
def test_topup_resume_preserves_reservations_and_only_retries_pinned_402(topup_experiment, retry_status):
    experiment, receipt = topup_experiment
    ledger = experiment / "api-ledger.jsonl"
    historical = ledger.read_bytes()
    original_receipt = (experiment / "experiment-authorization.json").read_bytes()
    shared = experiment.parent / "api-ledger.jsonl"
    shared_before = shared.read_bytes(), shared.stat().st_mtime_ns
    result = ds_result('{"facts":[]}')
    sent = []

    def upstream(request):
        if request.method == "GET":
            return httpx.Response(200, json=catalog())
        sent.append(request.url.path)
        if len(sent) == 2 and retry_status == 402:
            return httpx.Response(402, json={"error": {"message": "offline insufficient balance"}})
        return httpx.Response(200, json=result)

    expected_spent = Decimal("2.603911018")
    with isolated_gateway(experiment, receipt, upstream) as gateway:
        summary = gateway.summary()
        assert summary["stopped"] is None
        assert summary["spent_usd"] == float(expected_spent)
        assert summary["reserved_usd"] == 0.6098304
        assert summary["unknown_cost_calls"] == 2
        assert summary["blocking_unknown_cost_calls"] == 0
        assert summary["allow_unconfirmed_costs"] is False
        assert ledger.read_bytes() == historical
        gateway.set_context(TOPUP_CONTEXT | {"unit_id": "0:1"})
        assert gateway._request(CHAT, OFFICIAL_EXTRACTION) == (200, result)
        expected_spent += deepseek_cost(result, 4096)
        gateway.set_context(TOPUP_CONTEXT)
        if retry_status == 200:
            assert gateway._request(CHAT, OFFICIAL_EXTRACTION) == (200, result)
            expected_spent += deepseek_cost(result, 4096)
        else:
            with pytest.raises(GatewayError) as error:
                gateway._request(CHAT, OFFICIAL_EXTRACTION)
            assert error.value.status_code == 402
            assert gateway.stopped == "week1_deepseek_billing_unknown"
            gateway.set_context(TOPUP_CONTEXT | {"unit_id": "0:2"})
            with pytest.raises(GatewayError, match="week1_deepseek_billing_unknown"):
                gateway._request(CHAT, OFFICIAL_EXTRACTION)
        assert gateway.summary()["spent_usd"] == float(expected_spent)
        assert gateway.summary()["reserved_usd"] == (0.6098304 if retry_status == 200 else 0.9147456)

    assert sent == [DEEPSEEK_PATH] * 2
    assert ledger.read_bytes().startswith(historical)
    assert (experiment / "experiment-authorization.json").read_bytes() == original_receipt
    assert (shared.read_bytes(), shared.stat().st_mtime_ns) == shared_before
    rows = list(runner.records(ledger))
    for call_id in (TOPUP_CONNECTION_ID, TOPUP_ID):
        reservation, completion = [row for row in rows if row.get("call_id") == call_id]
        assert reservation["event"] == "reservation" and reservation["cost_quoted_upper_usd"] == 0.3049152
        assert completion["event"] == "completed" and completion["cost_status"] == "unknown"
        assert completion["actual_cost_usd"] is None and not gateway_module.uncharged(completion)
    attempts = [row for row in rows if row["event"] == "reservation" and row.get("context") == TOPUP_CONTEXT]
    assert len({row["call_id"] for row in attempts}) == len(attempts) == 3
    assert attempts[-1]["cost_quoted_upper_usd"] == 0.3049152
    assert not any("settlement" in row["event"] for row in rows)

    with isolated_gateway(experiment, receipt, upstream) as resumed:
        resumed.set_context(TOPUP_CONTEXT)
        if retry_status == 200:
            assert resumed._request(CHAT, OFFICIAL_EXTRACTION) == (200, result)
        else:
            assert resumed.stopped == "week1_deepseek_billing_unknown"
            assert resumed.summary()["blocking_unknown_cost_calls"] == 1
            assert resumed.summary()["reserved_usd"] == 0.9147456
            with pytest.raises(GatewayError, match="call will not be repeated"):
                resumed._request(CHAT, OFFICIAL_EXTRACTION)
            resumed.set_context(TOPUP_CONTEXT | {"unit_id": "0:2"})
            with pytest.raises(GatewayError, match="week1_deepseek_billing_unknown"):
                resumed._request(CHAT, OFFICIAL_EXTRACTION)
    assert sent == [DEEPSEEK_PATH] * 2


def test_topup_retry_checks_cap_before_superseding_and_preserves_budget_stop(topup_experiment):
    experiment, receipt = topup_experiment
    gateway = isolated_gateway(experiment, receipt)
    gateway._restore()
    gateway._record_reservation({"call_id": "additional-spend", "cost_quoted_upper_usd": 7.5})
    gateway._record_completion({"call_id": "additional-spend", "actual_cost_usd": 7.5})

    def upstream(request):
        assert request.method == "GET"
        return httpx.Response(200, json=catalog())

    for _ in range(2):
        with isolated_gateway(experiment, receipt, upstream) as resumed:
            resumed.set_context(TOPUP_CONTEXT)
            with pytest.raises(GatewayError) as error:
                resumed._request(CHAT, OFFICIAL_EXTRACTION)
            assert error.value.code == "week1_budget_exhausted"
            assert resumed.summary()["reserved_usd"] == 0.6098304
            assert resumed.summary()["spent_usd"] == 10.103911018
            assert resumed._checkpoints.execute("SELECT call_id FROM calls").fetchone()[0] == TOPUP_ID
    rows = list(runner.records(gateway.ledger))
    assert sum(row["event"] == "rejected" for row in rows) == 2  # Founding cap and current cap.


@pytest.mark.parametrize("failure,status,reason", [
    ("ValueError", 200, "week1_deepseek_billing_unknown"),
    ("upstream_http_error", 402, "week1_cost_unknown"),
])
def test_other_unknown_still_blocks_after_topup(topup_experiment, failure, status, reason):
    experiment, receipt = topup_experiment
    gateway = isolated_gateway(experiment, receipt)
    gateway._restore()
    gateway._record_reservation({"call_id": "unapproved", "cost_quoted_upper_usd": 0.1})
    gateway._record_completion({"call_id": "unapproved", "provider": "deepseek", "failure": failure,
                                "http_status": status, "cost_status": "unknown", "stop_reason": reason})
    restored = isolated_gateway(experiment, receipt)
    restored._restore()
    assert restored.stopped == reason
    assert restored.summary()["blocking_unknown_cost_calls"] == 1
    assert restored.summary()["reserved_usd"] == 0.7098304


@pytest.mark.usefixtures("offline_gateway_server")
def test_official_timeout_reservations_stack_until_budget_exhaustion(benchmark, monkeypatch):
    # Leave headroom for two official answers and their reservations.
    experiment, receipt = stopped_experiment(benchmark, spent="0.95")
    runner.authorize_personamem_increment(benchmark, increment=11, confirm_experiment=True, budget_usd=20)
    ledger = isolated_gateway(experiment, receipt)
    ledger._restore()
    ledger._record_reservation({"call_id": "other-spend", "cost_quoted_upper_usd": "9.4"})
    ledger._record_completion({"call_id": "other-spend", "actual_cost_usd": "9.4"})
    sent = []

    def upstream(request):
        if request.method == "GET":
            return httpx.Response(200, json=catalog())
        sent.append(request)
        raise httpx.ReadTimeout("mocked response hang", request=request)

    route = answer_route(ROOT / runner.PERSONAMEM_ANSWER)
    with isolated_gateway(experiment, receipt, upstream) as gateway:
        monkeypatch.setattr(gateway, "_sleep", lambda *_: None)
        set_context(gateway, "later-answer", stage="answer")
        with pytest.raises(GatewayError, match="exceed the authorized budget") as error:
            gateway.official_answer(route, pm.answer_messages("q", "", []))
        assert error.value.code == "week1_budget_exhausted"
        assert gateway.summary()["spent_usd"] == 10.35
        assert gateway.summary()["reserved_usd"] == float(2 * UPPER)
        assert gateway.summary()["unknown_cost_calls"] == 2
    assert len(sent) == 2
    with isolated_gateway(experiment, receipt, upstream) as restored:
        assert restored.stopped == "week1_budget_exhausted"
        assert restored.summary()["reserved_usd"] == float(2 * UPPER)
        assert restored.summary()["blocking_unknown_cost_calls"] == 0
        set_context(restored, "after-budget-stop", stage="answer")
        with pytest.raises(GatewayError, match="week1_budget_exhausted"):
            restored.official_answer(route, pm.answer_messages("q", "", []))
        assert len(sent) == 2
    assert all(row["event"] != PERSONAMEM_SETTLEMENT for row in runner.records(ledger.ledger))
    summary = runner.authorize_personamem_increment(benchmark, increment=12, confirm_experiment=True, budget_usd=20)
    assert summary["stopped"] is None
    assert summary["spent_usd"] == 10.35
    assert summary["reserved_usd"] == float(2 * UPPER)
    assert summary["remaining_usd"] == str(Decimal(12) - Decimal("10.35") - 2 * UPPER)
    assert summary["unknown_cost_calls"] == 2
    assert summary["blocking_unknown_cost_calls"] == 0


def test_increment_authorization_is_append_only_and_idempotent(benchmark, monkeypatch):
    experiment, receipt = stopped_experiment(benchmark)
    founding = experiment / "experiment-authorization.json"
    ledger = experiment / "api-ledger.jsonl"
    shared_ledger = experiment.parent / "api-ledger.jsonl"
    historical_before = shared_ledger.read_bytes(), shared_ledger.stat().st_mtime_ns
    founding_before = founding.read_bytes(), founding.stat().st_mtime_ns
    ledger_before = ledger.read_bytes()
    opts = dict(increment=11, confirm_experiment=True, budget_usd=20)

    with pytest.raises(ValueError, match="experiment-increment-usd 1"):
        runner.run(benchmark, benchmark="personamem", personamem_split="persona-2",
                   experiment_increment_usd=11, confirm_experiment_budget=True,
                   service_config=runner.PERSONAMEM_SERVICE, answer_config=runner.PERSONAMEM_ANSWER,
                   baseline_build_methods=("mem0", "memorybank"))
    assert ledger.read_bytes() == ledger_before

    def unexpected_route(*args, **kwargs):
        pytest.fail("authorization opened a model route")

    monkeypatch.setattr(Gateway, "_new_client", unexpected_route)
    summary = runner.authorize_personamem_increment(benchmark, **opts)
    assert summary == json.loads((experiment / "budget-summary.json").read_text())
    assert summary["spent_usd"] == 0.712460928
    assert summary["reserved_usd"] == 0
    assert summary["remaining_usd"] == "10.287539072"
    assert summary["combined_committed_upper_usd"] == "19.452344128"
    assert summary["budget_usd"] == summary["normal_limit_usd"] == 11
    assert summary["experiment_hard_bound_usd"] == "29.739883200"
    assert summary["stopped"] is None
    assert summary["experiment_receipt"] == receipt
    ledger_after = ledger.read_bytes()
    assert ledger_after.startswith(ledger_before)
    audit = experiment / PERSONAMEM_INCREMENT_AUDIT
    audit_after = audit.read_bytes()
    assert ledger_after[len(ledger_before):] == audit_after
    event = json.loads(audit_after)
    assert event["experiment_spent_usd"] == "0.712460928"
    assert event["experiment_reserved_usd"] == "0"
    assert event["baseline_reserved_usd"] == "4.742662528"
    assert event["receipt"] == receipt
    assert runner.authorize_personamem_increment(benchmark, **opts) == summary
    assert audit.read_bytes() == audit_after and ledger.read_bytes() == ledger_after
    # Simulate interruption between durable ledger and audit appends.
    audit.unlink()
    with pytest.raises(ValueError, match="increment audit differs"):
        Gateway.personamem_accounting(experiment, receipt)
    assert runner.authorize_personamem_increment(benchmark, **opts) == summary
    assert audit.read_bytes() == audit_after and ledger.read_bytes() == ledger_after
    assert (founding.read_bytes(), founding.stat().st_mtime_ns) == founding_before
    assert (shared_ledger.read_bytes(), shared_ledger.stat().st_mtime_ns) == historical_before
    assert Gateway.personamem_accounting(experiment, receipt) == 11


@pytest.mark.parametrize("partial_second_line", [False, True])
def test_second_increment_authorization_is_append_only_and_recoverable(benchmark, partial_second_line):
    experiment, receipt = stopped_experiment(benchmark)
    founding = experiment / "experiment-authorization.json"
    founding_before = founding.read_bytes(), founding.stat().st_mtime_ns
    ledger = experiment / "api-ledger.jsonl"
    ledger_before = ledger.read_bytes()
    audit = experiment / PERSONAMEM_INCREMENT_AUDIT
    opts = dict(confirm_experiment=True, budget_usd=20)

    with pytest.raises(ValueError, match="requires the existing USD 11 increment"):
        runner.authorize_personamem_increment(benchmark, increment=12.0, **opts)
    assert not audit.exists()
    assert ledger.read_bytes() == ledger_before

    with pytest.raises(ValueError, match="experiment-increment-usd 11 or 12"):
        runner.authorize_personamem_increment(benchmark, increment=16.0, **opts)
    assert not audit.exists()
    assert ledger.read_bytes() == ledger_before

    runner.authorize_personamem_increment(benchmark, increment=11.0, **opts)
    first_line = audit.read_bytes()
    ledger_at_11 = ledger.read_bytes()
    summary = runner.authorize_personamem_increment(benchmark, increment=12.0, **opts)
    assert summary["budget_usd"] == summary["normal_limit_usd"] == 12
    assert summary["experiment_hard_bound_usd"] == "30.739883200"
    audit_at_12 = audit.read_bytes()
    ledger_at_12 = ledger.read_bytes()
    first, second = audit_at_12.splitlines(keepends=True)
    assert first == first_line
    assert ledger_at_12 == ledger_at_11 + second
    event = json.loads(second)
    assert event["previous_increment_usd"] == "11"
    assert event["added_usd"] == "1"
    assert event["new_increment_usd"] == "12"
    assert event["new_hard_bound_usd"] == "30.739883200"
    assert event["authorization"] == "confirm-experiment-budget"

    for cap in (12.0, 11.0):
        assert runner.authorize_personamem_increment(benchmark, increment=cap, **opts) == summary
        assert audit.read_bytes() == audit_at_12
        assert ledger.read_bytes() == ledger_at_12

    with audit.open("r+b") as stream:
        stream.truncate(len(first) + (len(second) // 2 if partial_second_line else 0))
    with pytest.raises(ValueError, match="increment audit differs"):
        Gateway.personamem_accounting(experiment, receipt)
    assert runner.authorize_personamem_increment(benchmark, increment=12.0, **opts) == summary
    assert audit.read_bytes() == audit_at_12
    assert ledger.read_bytes() == ledger_at_12
    assert (founding.read_bytes(), founding.stat().st_mtime_ns) == founding_before
    assert Gateway.personamem_accounting(experiment, receipt) == 12


@pytest.mark.usefixtures("offline_gateway_server")
@pytest.mark.parametrize("reason", ["week1_cost_unknown", "week1_deepseek_billing_unknown"])
@pytest.mark.parametrize("cap", [11, 12])
def test_increment_does_not_clear_unsettled_billing(benchmark, reason, cap):
    experiment, receipt = stopped_experiment(benchmark, unknown=reason)
    summary = runner.authorize_personamem_increment(benchmark, increment=11, confirm_experiment=True, budget_usd=20)
    if cap == 12:
        summary = runner.authorize_personamem_increment(benchmark, increment=12, confirm_experiment=True, budget_usd=20)
    assert summary["stopped"] == reason
    assert summary["reserved_usd"] == 0.2
    assert summary["spent_usd"] == 0.712460928
    assert summary["remaining_usd"] == str(Decimal(cap) - Decimal("0.912460928"))
    with Gateway("fake-router", experiment, cap, cap, deepseek_key="fake-deepseek",
                 personamem_receipt=receipt, deepseek_build_methods=pm.METHODS,
                 transport=httpx.MockTransport(lambda _: httpx.Response(200, json=catalog()))) as gateway:
        assert gateway.stopped == reason
        assert gateway.summary()["spent_usd"] == 0.712460928
        assert gateway.summary()["reserved_usd"] == 0.2


def test_unfounded_raise_and_campaign_flags_are_rejected(benchmark, monkeypatch):
    with pytest.raises(ValueError, match="founding authorization receipt"):
        runner.authorize_personamem_increment(benchmark, increment=11, confirm_experiment=True, budget_usd=20)
    assert not (benchmark / "artifacts/week1" / pm.DATASET).exists()
    with pytest.raises(ValueError, match="new PersonaMem experiment"):
        runner.run(benchmark, benchmark="personamem", personamem_split="persona-2",
                   experiment_increment_usd=11, confirm_experiment_budget=True,
                   service_config=runner.PERSONAMEM_SERVICE, answer_config=runner.PERSONAMEM_ANSWER,
                   baseline_build_methods=("mem0", "memorybank"))
    monkeypatch.setattr(sys, "argv", ["week1_runner", "authorize-experiment-increment",
                                     "--benchmark", "personamem", "--experiment-increment-usd", "11",
                                     "--confirm-experiment-budget", "--campaign-increment-usd", "10"])
    with pytest.raises(SystemExit) as exit:
        runner.main()
    assert exit.value.code == 2


@pytest.mark.parametrize("directory", [PERSONAMEM_PILOT, "other-pilot"])
def test_memorybank_requeue_is_scoped_and_preserves_audit(tmp_path, directory):
    path = tmp_path / directory
    path.mkdir()
    store = TaskStore(path / "tasks.sqlite3")
    groups = {cut: f"2:1621543a17bd464feaf4ba73d83d579d0160987536bde8725ac29131ecf235c3:{cut}"
              for cut in ("126", "113", "120", "122")}
    error = {"retryable": False, "message": "BadRequestError: Error code: 400 "
             "week1_upstream_error GatewayError: upstream request failed (ValueError)"}
    try:
        store.seed([{"dataset": pm.DATASET, "id": cut, "group": group, "sessions": []}
                    for cut, group in groups.items()], ["memorybank"], "protocol")
        success = task_key("build", "memorybank", groups["122"])
        unrelated = task_key("build", "memorybank", groups["120"])
        with store.connection:
            store.connection.execute("UPDATE tasks SET state='success' WHERE task_id=?", (success,))
        for task_id in (*MEMORYBANK_LENGTH_TASKS, unrelated):
            store.fail(task_id, "ingestion", error)
        prior = store.failures()
        expected = {*MEMORYBANK_LENGTH_TASKS, *(task_key("qa", "memorybank", cut)
                                              for cut in MEMORYBANK_LENGTH_TASKS.values())}
        assert set(store.requeue(3, memorybank_length_recovery=True)) == (
            expected if directory == PERSONAMEM_PILOT else set())
        assert store.get(success)["state"] == "success"
        assert store.get(unrelated)["state"] == "failed"
        assert store.failures() == prior
        for task_id, cut in MEMORYBANK_LENGTH_TASKS.items():
            if directory == PERSONAMEM_PILOT:
                assert store.stage(task_id, MEMORYBANK_LENGTH_RECOVERY) is True
                assert store.question("memorybank", cut)["state"] == "pending"
                store.fail(task_id, "ingestion", error)
        assert not store.requeue(3, memorybank_length_recovery=True)
    finally:
        store.close()


def test_capped_summary_recovery_reuses_success_and_preserves_original_charge(benchmark, monkeypatch):
    experiment, receipt = stopped_experiment(benchmark, reject=False, spent="0.6")
    task_id, cut = next(iter(MEMORYBANK_LENGTH_TASKS.items()))
    context = {"run_id": PERSONAMEM_PILOT, "dataset": pm.DATASET, "method": "memorybank",
               "stage": "ingestion", "task_id": task_id, "group": f"2:test:{cut}",
               "unit_id": "full-history", "protocol_sha256": "fixture-protocol"}
    dialogue = {"model": "deepseek-flash", "temperature": 0, "max_tokens": 400,
                "messages": [{"role": "user", "content": "Summarize the dialogue."}]}
    personality = {**dialogue, "messages": [{"role": "user", "content": "Summarize the personality."}]}
    sent = []

    def upstream(req):
        if req.method == "GET":
            return httpx.Response(200, json=catalog())
        sent.append(json.loads(req.content)["messages"][-1]["content"])
        if len(sent) == 1:
            result = ds_result("Dialogue summary")
        else:
            result = ds_result("Capped personality summary", finish="length", prompt=8063)
            result["usage"]["completion_tokens"] = 400
        return httpx.Response(200, json=result)

    def open_gateway(cap):
        return Gateway("fake-router", experiment, cap, cap, deepseek_key="fake-deepseek",
                       personamem_receipt=receipt, deepseek_build_methods=pm.METHODS,
                       transport=httpx.MockTransport(upstream))

    validator = gateway_module.deepseek_answer
    with monkeypatch.context() as patch:
        patch.setattr(gateway_module, "deepseek_answer", lambda result, **_: validator(result))
        with open_gateway(1) as gateway:
            gateway.set_context(context)
            gateway._request(CHAT, dialogue)
            with pytest.raises(GatewayError, match="upstream request failed"):
                gateway._request(CHAT, personality)
            initial_spent = gateway.summary()["spent_usd"]
            gateway._append({"event": "rejected", "code": "week1_budget_exhausted"})

    summary = runner.authorize_personamem_increment(benchmark, increment=11, confirm_experiment=True, budget_usd=20)
    assert summary["spent_usd"] == initial_spent and summary["stopped"] is None
    with open_gateway(11) as gateway:
        gateway.set_context(context)
        gateway._request(CHAT, dialogue)
        with pytest.raises(GatewayError, match="call will not be repeated"):
            gateway._request(CHAT, personality)

        gateway.personamem_recovery_tasks = frozenset({task_id})
        gateway.set_context(context)
        gateway._request(CHAT, dialogue)
        changed = {**personality, "messages": [{"role": "user", "content": "Changed request."}]}
        with pytest.raises(GatewayError, match="frozen call checkpoint"):
            gateway._request(CHAT, changed)
        for _ in range(2):
            gateway.set_context(context)
            gateway._request(CHAT, dialogue)
            assert gateway._request(CHAT, personality)[1]["choices"][0]["finish_reason"] == "length"
        assert gateway.summary()["spent_usd"] == pytest.approx(initial_spent + 0.0028989)
        assert gateway.summary()["reserved_usd"] == 0
        assert gateway._checkpoints.execute("SELECT count(*) FROM call_attempts").fetchone()[0] == 1
    assert sent == ["Summarize the dialogue.", "Summarize the personality.", "Summarize the personality."]


@pytest.mark.parametrize("cap", [11, 12])
def test_bounded_official_full_resume(topup_experiment, benchmark, monkeypatch, cap):
    experiment, receipt = topup_experiment
    if cap == 12:
        runner.authorize_personamem_increment(benchmark, increment=12, confirm_experiment=True, budget_usd=20)
    group_169 = "0:e898d03fec683b1cabf29f57287ff66f8a31842543ecef44b56766844c1c1301:169"
    group_151 = "1:ae5c969c32dafa28ff3f884495f4655de811b061007afaf3307d7b858ff7cfae:151"
    examples = [
        {"dataset": pm.DATASET, "id": question, "group": group, "category": "recall_user_shared_facts",
         "question": f"question {question}", "options": ["(a) one", "(b) two", "(c) three", "(d) four"],
         "source_tokens": units, "sessions": [{"id": 0, "messages": [
             {"role": "user", "content": "history"}] * units}]}
        for question, group, units in (("q0", group_169, 1), ("q1", group_151, 201), ("q3", "3:later:1", 1))
    ]
    monkeypatch.setattr(pm, "load", lambda *_: examples)
    monkeypatch.setattr(pm, "gold_answers", lambda _: {"q0": "(b)", "q1": "(b)"})
    monkeypatch.setattr(runner, "personamem_pilot_pass", lambda *_: True)
    monkeypatch.setattr(runner, "snapshot_authors", lambda *_: None)
    monkeypatch.setattr(runner, "baseline_sources", lambda *_: {})
    monkeypatch.setattr(runner, "report", lambda *_, **__: None)
    for name in ("src", "prompts", "data/week1/envs"):
        (benchmark / name).mkdir(parents=True)
    for name in ("uv.lock", "pyproject.toml"):
        shutil.copyfile(ROOT / name, benchmark / name)
    for method in ("mem0", "memorybank"):
        (benchmark / f"data/week1/envs/{method}-requirements.lock").write_text("test lock")

    opts = dict(benchmark="personamem", personamem_split="full", experiment_increment_usd=cap,
                confirm_experiment_budget=True, service_config=runner.PERSONAMEM_SERVICE,
                answer_config=runner.PERSONAMEM_ANSWER, baseline_build_methods=("mem0", "memorybank"))
    config, route, routes = runner.personamem_configuration(
        benchmark, opts["service_config"], opts["answer_config"], opts["baseline_build_methods"])
    # The founding receipt belongs to the gateway fixture. Use its protocol
    # inputs here while exercising the real full-stage freeze and resume checks.
    source = pm.source_manifest(benchmark)
    protocol = {"data": source, "service": config.model_dump(), "build": routes, "answer": route}
    monkeypatch.setattr(runner, "frozen_files", lambda _: {})
    original_digest = runner.digest
    monkeypatch.setattr(runner, "digest", lambda value: receipt["protocol"]
                        if value == {**protocol, "files": {}} else original_digest(value))
    scope = {"split": "full", "subset_id": "personamem-v1-32k-full", "receipt": receipt}
    full, frozen = runner.freeze_run(benchmark, config, benchmark="personamem", route=route,
                                    baseline_build_methods=opts["baseline_build_methods"],
                                    personamem_scope=scope, personamem_examples=examples)
    selection = (full / "selection.json").read_bytes()
    store = TaskStore(full / "tasks.sqlite3")
    store.seed(examples, pm.METHODS, frozen["protocol_sha256"])
    failed = store.build("ours", group_169)
    blocked = store.question("ours", "q0")
    store.fail(failed["task_id"], "ingestion", {"retryable": True, "message": "ConnectError"})
    assert store.get(blocked["task_id"])["state"] == "blocked"
    assert failed["task_id"] in store.requeue(runner.MAX_TASK_ATTEMPTS, dry_run=True)
    for method in ("mem0", "memorybank"):
        build = store.build(method, group_169)
        index = runner.publish_index(runner.prepare_index_work(full, build, "test", None))
        store.commit_build_unit(build["task_id"], 1, index)
        store.commit_build(build["task_id"], {"history_complete": True, "history_sha256": build["history_sha256"]})

    partial = store.build("ours", group_151)
    index = runner.publish_index(runner.prepare_index_work(full, partial, "0:0", None))
    store.commit_build_unit(partial["task_id"], 1, index)
    store.start(partial["task_id"])
    assert store.get(partial["task_id"])["state"] == "running" and partial["total_units"] == 11
    store.close()

    class MockGateway(Gateway):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(
                lambda request: httpx.Response(200, json=catalog() if request.method == "GET"
                                               else ds_result("<final_answer>(b)</final_answer>")))
            super().__init__(*args, **kwargs)

    class Memory:
        def ingest(self, example):
            assert example["group"] == group_151

        def ingest_unit(self, example, unit):
            self.ingest(example)
            if unit["id"] == "0:0" and len(unit["messages"]) == 20:
                # Mem0 starts from scratch. Ours resumes from the second unit.
                assert claimed[-1]["method"] == "mem0"

        def search(self, *_):
            return []

        def close(self):
            pass

    monkeypatch.setattr(runner, "Gateway", MockGateway)
    for name in ("NativeMemory", "BaselineProcess", "MemoryBankProcess"):
        monkeypatch.setattr(runner, name, lambda *_, **__: Memory())
    original_start = TaskStore.start
    claimed = []

    def record_start(self, task_id):
        task = self.get(task_id)
        assert task["group"] in {group_169, group_151} and task["state"] in {"pending", "running"}
        claimed.append(task)
        original_start(self, task_id)

    monkeypatch.setattr(TaskStore, "start", record_start)
    bounded = {**opts, "resume_dir": full, "personamem_personas": "0,1"}
    with pytest.raises(ValueError, match="requires --personamem-personas"):
        runner.run(benchmark, **opts, resume_dir=full)
    with pytest.raises(ValueError, match="full split selections"):
        runner.run(benchmark, **bounded, max_questions=2)
    wrong_cap = 11 if cap == 12 else 12
    with pytest.raises(ValueError, match=f"experiment-increment-usd {cap} for the authorized cap"):
        runner.run(benchmark, **{**bounded, "experiment_increment_usd": wrong_cap})

    assert runner.run(benchmark, **bounded) == full
    first = next(task for task in claimed if task["task_id"] == partial["task_id"])
    assert (first["state"], first["completed_units"]) == ("pending", 1)
    store = TaskStore(full / "tasks.sqlite3")
    try:
        assert store.get(failed["task_id"])["state"] == "failed"
        assert store.get(blocked["task_id"])["state"] == "blocked"
        assert all(task["state"] == "pending" for task in store.rows() if task["group"] == "3:later:1")
        assert all(task["state"] == "success" for task in store.rows() if task["group"] == group_151)
        assert all(store.question(method, "q0")["state"] == "success" for method in ("mem0", "memorybank"))
    finally:
        store.close()
    after = json.loads((full / "manifest.json").read_text())
    assert after["status"] == "incomplete" and after["budget"]["stopped"] is None
    assert after["budget"]["reserved_usd"] == 0.6098304
    assert after["budget"]["unknown_cost_calls"] == 2
    for field in ("methods", "max_questions", "personamem", "protocol_sha256"):
        assert after[field] == frozen[field]
    assert (full / "selection.json").read_bytes() == selection

    claimed.clear()
    assert runner.run(benchmark, **bounded) == full
    assert not claimed
