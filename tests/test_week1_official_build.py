"""Exercise the build adapters with loopback clients and mocked vendor HTTP."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from src import providers, week1_memorybank as memorybank, week1_runner as runner
from src.week1_answer import DEEPSEEK_URL, GPT_MODEL, deepseek_upper
from src.week1_build import BUILD_TOKENS, build_routes
from src.week1_gateway import Gateway, GatewayError, MODEL_PATHS, ORIGIN
from src.week1_tasks import TaskStore


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/service/vikingjev-deepseek-flash-build.yaml"
CHAT = "/api/v1/chat/completions"
CHUNK = {"id": "chunk", "message_id": "message", "role": "user", "content": "I like tea."}
FACT = {"content": "User likes tea", "topic": "preferences", "scope": "global",
        "source_unit_ranges": [{"first": 0, "last": 3}], "event_status": None,
        "conditions": None, "verification": None, "secondary_entries": []}


def context(gateway, method, *, unit="mock-unit"):
    gateway.set_context({"method": method, "stage": "ingestion", "dataset": "locomo", "task_id": method,
                         "run_id": "mock-run", "unit_id": unit, "protocol_sha256": "mock-protocol"})


def summary_request():
    return {"model": "deepseek-flash", "temperature": 0, "max_tokens": 400,
            "messages": [{"role": "user", "content": "Summarize the history."}]}


def response(content, model="deepseek-flash"):
    return {"id": "mock-result", "object": "chat.completion", "created": 1, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                      "prompt_cache_hit_tokens": 80, "prompt_cache_miss_tokens": 20, "cost": 0}}


@pytest.fixture
def mocked_gateway(tmp_path, monkeypatch):
    base = tmp_path / "ledger"
    base.mkdir()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "mock-build-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "mock-router-secret")
    monkeypatch.setenv("AML_MEMORY_KEY", "mock-service-secret")
    original = Gateway(os.environ["OPENAI_API_KEY"], base)
    original._open_checkpoints()
    original._record_completion({"call_id": "mock-prior", "actual_cost_usd": 0})
    original._checkpoints.close()
    original._save_summary()
    upstream = []
    override = []

    def handle(request):
        if request.method == "GET":
            assert request.url.host == "openrouter.ai"
            assert request.headers["Authorization"] == "Bearer mock-router-secret"
            return httpx.Response(200, json={"data": [
                {"id": model, "context_length": 100000, "pricing": {"prompt": "0", "completion": "0"}}
                for model in MODEL_PATHS]})
        body = json.loads(request.content)
        official = body["model"] == "deepseek-flash"
        assert str(request.url) == (DEEPSEEK_URL + "/chat/completions" if official
                                    else ORIGIN + MODEL_PATHS[body["model"]])
        assert request.headers["Authorization"] == ("Bearer mock-build-secret" if official
                                                     else "Bearer mock-router-secret")
        upstream.append(body)
        assert json.loads(gateway.ledger.read_text().splitlines()[-1])["event"] == "reservation"
        if override:
            return override.pop(0)(request)
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"object": "list", "model": body["model"], "usage": {"cost": 0},
                "data": [{"object": "embedding", "index": i, "embedding": [1.0] + [0.0] * 1023}
                         for i, _ in enumerate(body["input"])]})
        if body.get("max_tokens") == 4096:
            if "grounded" in body["messages"][0]["content"]:
                content = {"facts": [FACT]}
            elif len(body["messages"]) == 1:
                content = {"memory": [{"id": "0", "event": "ADD", "text": "User likes tea"}]}
            else:
                content = {"facts": ["User likes tea"]}
        else:
            content = "summary"
        return httpx.Response(200, json=response(json.dumps(content) if isinstance(content, dict)
                                                 else content, body["model"]))

    gateway = Gateway(os.environ["OPENAI_API_KEY"], base, transport=httpx.MockTransport(handle),
                      deepseek_key=os.environ["DEEPSEEK_API_KEY"], retry_uncertain=True,
                      deepseek_build_methods=BUILD_TOKENS)
    monkeypatch.setattr(gateway, "_sleep", lambda *_: None)
    return gateway, upstream, override


@pytest.fixture
def offline_gateway(mocked_gateway):
    with mocked_gateway[0]:
        yield mocked_gateway


@pytest.fixture
def direct_gateway(mocked_gateway):
    gateway, _, _ = mocked_gateway
    gateway._restore()
    gateway._open_checkpoints()
    gateway._client = gateway._new_client()
    try:
        gateway._pricing()
        yield mocked_gateway
    finally:
        gateway.__exit__()


def test_vikingjev_extraction_uses_json_mode_and_keeps_local_validation(offline_gateway, tmp_path):
    gateway, calls, override = offline_gateway
    config, path = runner.load_build_config(ROOT, CONFIG)
    with runner.routed_clients(gateway.url) as factory:
        native = runner.NativeMemory(ROOT, tmp_path / "index", config, path, extraction_client=factory())
        try:
            long_completion = response(json.dumps({"facts": [FACT]}))
            long_completion["usage"].update(completion_tokens=600, total_tokens=700)
            override.append(lambda _: httpx.Response(200, json=long_completion))
            context(gateway, "ours")
            facts = native.engine.llm.extract("Extract grounded facts.", [], [CHUNK])
            assert facts[0]["content"] == FACT["content"]
            assert native.engine.decision_model.config.name == "typesafe/jev-1.13"
            assert native.engine.directory_selector.config.name == "typesafe/jev-1.13"
            assert native.engine.embedder.config.name == "openai/text-embedding-3-small"
            context(gateway, "ours")
            assert native.engine.llm.extract("Extract grounded facts.", [], [CHUNK]) == facts
            assert len(calls) == 1
            override.append(lambda _: httpx.Response(200, json=response('{"facts":[{"content":"incomplete"}]}')))
            context(gateway, "ours", unit="invalid-fact")
            with pytest.raises(providers.ProviderError, match="invalid output"):
                native.engine.llm.extract("Extract grounded facts.", [], [CHUNK])
            override.append(lambda _: httpx.Response(200, json=response('{"one":"rewritten"}', GPT_MODEL)))
            assert native.engine.llm.rewrite("Rewrite the observation.", [{"id": "one"}]) == {"one": "rewritten"}
            assert calls[-1]["model"] == GPT_MODEL and "thinking" not in calls[-1]
            assert calls[-1]["response_format"]["json_schema"]["name"] == "observation_rewrites"
        finally:
            native.close()
    reservation, charge = map(json.loads, gateway.ledger.read_text().splitlines()[1:3])
    assert reservation["cost_quoted_upper_usd"] == float(deepseek_upper(4096))
    assert charge["actual_cost_usd"] == pytest.approx(0.00072648)
    body = calls[0]
    assert body["max_tokens"] == 4096 and body["temperature"] == 0
    assert body["thinking"] == {"type": "disabled"}
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"][0]["content"].startswith("Extract grounded facts.\nReturn one JSON object")
    assert "source_unit_ranges" in body["messages"][0]["content"]
    assert not {"provider", "tools"} & body.keys()
    assert json.loads(body["messages"][1]["content"])["new_chunks"][0]["content"] == CHUNK["content"]


def test_mem0_worker_extracts_and_updates_through_official_gateway(offline_gateway, tmp_path, monkeypatch):
    if not (ROOT / "data/week1/envs/mem0/bin/python").exists():
        pytest.skip("Pinned Mem0 worker environment is unavailable")
    gateway, calls, _ = offline_gateway
    config, _ = runner.load_build_config(ROOT)
    manifest = {"mem0_prompt_date": "2026-11-03", "build_routes": build_routes(config, ["mem0"])}
    context(gateway, "mem0")
    popen = runner.subprocess.Popen

    def start(*args, env, **kwargs):
        assert "DEEPSEEK_API_KEY" not in env
        assert env["OPENAI_API_KEY"] == "week1-local"
        return popen(*args, env=env, **kwargs)

    monkeypatch.setattr(runner.subprocess, "Popen", start)
    process = runner.BaselineProcess(ROOT, tmp_path / "mem0", "mem0", gateway.url, manifest)
    try:
        row = process.call({"action": "add", "request_id": "one", "messages": [CHUNK]})
        assert row["results"][0]["event"] == "ADD"
    finally:
        process.close()
    chats = [body for body in calls if "messages" in body]
    assert len(chats) == 2
    assert [len(body["messages"]) for body in chats] == [2, 1]
    assert all(body["model"] == "deepseek-flash" and body["max_tokens"] == 4096
               and body["temperature"] == 0 and body["thinking"] == {"type": "disabled"}
               and body["response_format"] == {"type": "json_object"} for body in chats)
    embeddings = [body for body in calls if "input" in body]
    assert embeddings
    assert all(body["model"] == "openai/text-embedding-3-small" and body["dimensions"] == 1024
               for body in embeddings)
    for name in ("worker.log", "worker-state.json"):
        assert b"mock-build-secret" not in (tmp_path / "mem0" / name).read_bytes()


def test_memorybank_summary_preserves_request_and_accounts(offline_gateway):
    gateway, calls, _ = offline_gateway
    context(gateway, "memorybank")
    module = SimpleNamespace(LLMClientSimple=type("AuthorSummary", (), {}))
    config, _ = runner.load_build_config(ROOT)
    model = build_routes(config, ["memorybank"])["memorybank"]["name"]
    with runner.routed_clients(gateway.url) as factory:
        memorybank.install_summary_transport(module, factory(), model)
        assert module.LLMClientSimple().generate_text_simple("original history", 1) == "summary"
    body, = calls
    assert body["thinking"] == {"type": "disabled"}
    assert body["max_tokens"] == 400 and body["temperature"] == 0
    assert body["stop"] == ["<|im_end|>", "¬人类¬"]
    assert (body["top_p"], body["frequency_penalty"], body["presence_penalty"]) == (1, 0.4, 0.2)
    assert body["messages"][-1] == {"role": "user", "content": "original history"}
    reservation, completion = map(json.loads, gateway.ledger.read_text().splitlines()[1:])
    assert reservation["cost_quoted_upper_usd"] == float(deepseek_upper(400))
    assert completion["actual_cost_usd"] == pytest.approx(0.00001848)
    assert gateway.summary()["reserved_usd"] == 0


@pytest.mark.parametrize("cache_hit", [0, 7808])
def test_memorybank_accepts_and_replays_capped_text_summary(direct_gateway, cache_hit):
    gateway, calls, override = direct_gateway
    result = response("Partial personality summary")
    result["choices"][0]["finish_reason"] = "length"
    result["usage"].update(prompt_tokens=8063, completion_tokens=400, total_tokens=8463,
                           prompt_cache_hit_tokens=cache_hit, prompt_cache_miss_tokens=8063 - cache_hit)
    override.extend([lambda _: httpx.Response(200, json=response("Dialogue summary")),
                     lambda _: httpx.Response(200, json=result)])
    dialogue = summary_request()
    personality = {**dialogue, "messages": [{"role": "user", "content": "Summarize personality."}]}
    for _ in range(2):
        context(gateway, "memorybank")
        assert gateway._request(CHAT, dialogue)[1]["choices"][0]["finish_reason"] == "stop"
        assert gateway._request(CHAT, personality) == (200, result)
    assert len(calls) == 2
    state, saved = gateway._checkpoints.execute(
        "SELECT state, response_json FROM calls WHERE ordinal=1").fetchone()
    assert state == "completed"
    assert json.loads(saved) == result
    assert gateway.summary()["reserved_usd"] == 0


@pytest.mark.parametrize("damage", ["blank", "length", "capped_blank", "reasoning", "missing_usage", "invalid_usage"])
def test_reject_bad_official_response_and_keep_unknown_reservation(direct_gateway, damage):
    gateway, _, override = direct_gateway
    result = response("summary")
    if damage == "blank":
        result["choices"][0]["message"]["content"] = " "
    elif damage == "length":
        result["choices"][0]["finish_reason"] = "length"
    elif damage == "capped_blank":
        result["choices"][0]["finish_reason"] = "length"
        result["choices"][0]["message"]["content"] = " "
        result["usage"].update(completion_tokens=400, total_tokens=500)
    elif damage == "reasoning":
        result["choices"][0]["message"]["reasoning_content"] = "unexpected"
    elif damage == "missing_usage":
        del result["usage"]
    else:
        result["usage"]["completion_tokens"] = 401
    override.append(lambda _: httpx.Response(200, json=result))
    context(gateway, "memorybank")
    with pytest.raises(GatewayError):
        gateway._request(CHAT, summary_request())
    unknown = damage.endswith("_usage")
    assert gateway.summary()["reserved_usd"] == (float(deepseek_upper(400)) if unknown else 0)
    if unknown:
        assert gateway.stopped == "week1_deepseek_billing_unknown"


def test_safe_transient_gets_fresh_reservation_and_ambiguous_billing_stops(offline_gateway):
    gateway, calls, override = offline_gateway

    def unsent(request):
        raise httpx.ConnectTimeout("synthetic pre-send failure", request=request)

    override.append(unsent)
    context(gateway, "memorybank")
    assert gateway._request(CHAT, summary_request())[0] == 200
    reservations = [row for row in map(json.loads, gateway.ledger.read_text().splitlines())
                    if row["event"] == "reservation"]
    assert len({row["call_id"] for row in reservations}) == 2
    assert gateway.summary()["reserved_usd"] == 0
    override.append(lambda _: httpx.Response(429, json={"error": {"message": "unknown billing"}}))
    context(gateway, "memorybank", unit="new")
    with pytest.raises(GatewayError, match="upstream request failed"):
        gateway._request(CHAT, summary_request())
    assert gateway.stopped == "week1_deepseek_billing_unknown"
    assert len(calls) == 3
    assert gateway.summary()["reserved_usd"] == float(deepseek_upper(400))


@pytest.mark.parametrize("bad_content", ['{"facts":', '{"facts":[42]}', '{"memory":[]}'])
def test_mem0_rejects_invalid_fact_json(offline_gateway, bad_content):
    gateway, _, override = offline_gateway
    override.append(lambda _: httpx.Response(200, json=response(bad_content)))
    context(gateway, "mem0")
    with pytest.raises(GatewayError):
        gateway._request(CHAT, {"model": "deepseek-flash", "max_tokens": 4096, "temperature": 0,
                         "messages": [{"role": "system", "content": "Extract facts as JSON."},
                                      {"role": "user", "content": "I like tea."}],
                         "response_format": {"type": "json_object"}})
    assert gateway.summary()["reserved_usd"] == 0


def test_campaign_and_unconfigured_context_reject_build_before_reservation(offline_gateway):
    gateway, calls, _ = offline_gateway
    context(gateway, "rag")
    with pytest.raises(GatewayError, match="configured ingestion task"):
        gateway._request(CHAT, summary_request())
    context(gateway, "memorybank")
    with pytest.raises(GatewayError, match="cannot use the GPT build model"):
        gateway._request(CHAT, {**summary_request(), "model": GPT_MODEL})
    gateway._campaign_active = True
    try:
        with pytest.raises(GatewayError, match="campaign funds only official answers") as error:
            gateway._request(CHAT, summary_request())
        assert error.value.code == "week1_campaign_scope"
    finally:
        gateway._campaign_active = False
    assert not calls
    assert len(gateway.ledger.read_text().splitlines()) == 1


def test_default_gpt_chat_remains_openrouter(offline_gateway):
    gateway, calls, _ = offline_gateway
    context(gateway, "amem")
    body = {**summary_request(), "model": GPT_MODEL}
    assert gateway._request(CHAT, body)[0] == 200
    assert "thinking" not in calls[0]


def test_service_yaml_preserves_jev_embedding_and_isolates_storage():
    original = ROOT / "configs/service/vikingjev.yaml"
    old, _ = runner.load_config(original, runner.ServiceConfig)
    new, _ = runner.load_config(CONFIG, runner.ServiceConfig)
    assert new.consolidation.decision_model == old.consolidation.decision_model
    assert new.directory_selector == old.directory_selector
    assert new.consolidation.decision_model.name == new.directory_selector.name == "typesafe/jev-1.13"
    assert new.embedding == old.embedding
    assert new.embedding.name == "openai/text-embedding-3-small"
    isolated = {"llm", "database_dir", "snapshot_dir"}
    assert new.model_dump(exclude=isolated) == old.model_dump(exclude=isolated)
    assert new.database_dir != old.database_dir == "../../data/vikingjev-generic-topics-v5"
    assert new.snapshot_dir != old.snapshot_dir == "../../artifacts/vikingjev-generic-topics/service-v2"
    assert (CONFIG.parent / new.database_dir).resolve() != (original.parent / old.database_dir).resolve()
    assert (CONFIG.parent / new.snapshot_dir).resolve() != (original.parent / old.snapshot_dir).resolve()


def test_config_isolation_and_resume_route_comparison():
    old, path = runner.load_build_config(ROOT)
    new, new_path = runner.load_build_config(ROOT, CONFIG)
    assert path == ROOT / "configs/service/vikingjev.yaml"
    assert new_path == CONFIG
    assert old.model_dump(exclude={"llm", "database_dir", "snapshot_dir"}) == new.model_dump(
        exclude={"llm", "database_dir", "snapshot_dir"})
    assert old.database_dir != new.database_dir and old.snapshot_dir != new.snapshot_dir
    assert old.llm.name == GPT_MODEL
    assert new.llm.name == "deepseek-flash"
    default = build_routes(old)
    runner.verify_build_resume({}, default)
    for routes in (build_routes(new), build_routes(old, ["mem0"]), build_routes(old, ["memorybank"])):
        assert sum(route["provider"] == "deepseek" for route in routes.values()) == 1
        runner.verify_build_resume({"build_routes": routes}, routes)
        for frozen, selected in (({}, routes), ({"build_routes": default}, routes),
                                 ({"build_routes": routes}, default)):
            with pytest.raises(ValueError, match="frozen build model/provider"):
                runner.verify_build_resume(frozen, selected)
    with pytest.raises(ValueError, match="requires the week-one budget gateway"):
        providers.OpenAILLM(new.llm)


def test_memorybank_subprocess_initializes_official_summary_model(offline_gateway, tmp_path, monkeypatch):
    if not (ROOT / "data/week1/memorybank/manifest.json").exists():
        pytest.skip("Pinned MemoryBank worker environment is unavailable")
    gateway, calls, _ = offline_gateway
    config, _ = runner.load_build_config(ROOT)
    model = build_routes(config, ["memorybank"])["memorybank"]["name"]
    popen = memorybank.subprocess.Popen

    def start(*args, env, **kwargs):
        assert "DEEPSEEK_API_KEY" not in env
        assert env["OPENAI_API_KEY"] == "week1-local-gateway"
        return popen(*args, env=env, **kwargs)

    monkeypatch.setattr(memorybank.subprocess, "Popen", start)
    context(gateway, "memorybank")
    path = tmp_path / "memorybank"
    process = memorybank.MemoryBankProcess(ROOT, path, gateway.url, model=model)
    try:
        result = process.ingest({"group": "synthetic", "sessions": [{"id": "s1", "messages": [
            {"role": "user", "content": "[Session date: 2023-05-08]\nI like tea."},
            {"role": "assistant", "content": "[Session date: 2023-05-08]\nI'll remember."},
        ]}]})
        assert result["source_messages"] == 2
    finally:
        process.close()
    summaries = [body for body in calls if "messages" in body]
    assert len(summaries) == 4
    assert all(body["model"] == model and body["thinking"] == {"type": "disabled"} for body in summaries)
    assert any(body.get("model") == memorybank.EMBEDDING_MODEL for body in calls)
    assert b"mock-build-secret" not in (path / "worker.log").read_bytes()


def test_manifest_freezes_build_routes_in_new_directories(tmp_path, monkeypatch):
    for folder in ("src", "prompts", "data/week1/envs"):
        (tmp_path / folder).mkdir(parents=True)
    for name, data in {
        "uv.lock": "", "pyproject.toml": "", "data/week1/prepared.json": "{}",
        "data/week1/selection.json": '{"examples":[]}', "data/week1/envs/mem0-requirements.lock": "",
        "data/week1/envs/memorybank-requirements.lock": "",
    }.items():
        (tmp_path / name).write_text(data)
    monkeypatch.setattr(runner, "baseline_sources", lambda _: {})
    monkeypatch.setattr(runner, "snapshot_authors", lambda *_: None)

    config, _ = runner.load_build_config(ROOT)
    old_dir, old = runner.freeze_run(tmp_path, config)
    new_dir, new = runner.freeze_run(tmp_path, config, baseline_build_methods=["mem0"])
    assert old_dir != new_dir
    assert old["build_routes"]["mem0"]["name"] == GPT_MODEL
    assert new["build_routes"]["mem0"]["name"] == "deepseek-flash"
    assert new["build_routes"] == json.loads((new_dir / "manifest.json").read_text())["build_routes"]
    assert new["protocol_sha256"] != old["protocol_sha256"]
    runner.verify_resume(tmp_path, new_dir, new, config, baseline_build_methods=["mem0"])
    with pytest.raises(ValueError, match="same frozen build model/provider"):
        runner.verify_resume(tmp_path, new_dir, new, config)
    with pytest.raises(ValueError, match="same frozen build model/provider"):
        runner.verify_resume(tmp_path, old_dir, old, config, baseline_build_methods=["mem0"])

    task = {"method": "mem0", "group": "history"}
    parent_index = runner.publish_index(runner.prepare_index_work(old_dir, task, "old", None))
    sentinel = parent_index / "old-store.db"
    sentinel.write_bytes(b"GPT-built state")

    example = {"id": "q1", "dataset": "locomo", "group": "history", "sessions": [
        {"id": "s1", "messages": [CHUNK]},
    ]}
    store = TaskStore(new_dir / "tasks.sqlite3")
    try:
        store.seed([example], ["mem0"], new["protocol_sha256"])
        build = store.build("mem0", example["group"])
        assert build["index_path"] is None
        fresh_index = runner.prepare_index_work(new_dir, build, "fresh", build["index_path"])
    finally:
        store.close()
    assert fresh_index.is_relative_to(new_dir / "indexes")
    assert not fresh_index.is_relative_to(old_dir)
    assert list(fresh_index.iterdir()) == []
    assert sentinel.read_bytes() == b"GPT-built state"
