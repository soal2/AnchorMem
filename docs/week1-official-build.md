# Week-one official DeepSeek memory build

Formal LoCoMo runs can independently switch VikingJev fact extraction, Mem0 fact extraction and memory updates, and MemoryBank summarization to official `deepseek-flash` with thinking disabled. The default build still uses `openai/gpt-4o-mini`. VikingJev consolidation decisions and directory routing still use `typesafe/jev-1.13`, and the conditional observation rewrite after a jev decision still uses GPT. Embeddings remain `openai/text-embedding-3-small` at 1024 dimensions. Retrieval, judging, and the independent official final-answer option retain their existing routes.

This is a different experimental condition from the earlier answer-only DeepSeek contrast. Describe results as a build-model change. Quality equivalence has not been established.

## Selection

These are future-run examples. A paid build run requires separate authorization and eligible shared budget headroom. The historical $20/$18 shared budget remains exhausted, and the $10 official-answer campaign rejects build calls. This change creates no funding increment. Use a fresh run directory for a different build route. For a same-condition resume, repeat the selection flags with the existing `--run-dir`.

```bash
# VikingJev extraction only
.venv/bin/python -m src.week1_runner run --benchmark locomo --methods ours \
  --service-config configs/service/vikingjev-deepseek-flash-build.yaml --confirm-shared-budget

# Mem0 build only
.venv/bin/python -m src.week1_runner run --benchmark locomo --methods mem0 \
  --deepseek-build mem0 --confirm-shared-budget

# MemoryBank summarization only
.venv/bin/python -m src.week1_runner run --benchmark locomo --methods memorybank \
  --deepseek-build memorybank --confirm-shared-budget

# All three build stages, with the default GPT final-answer model
.venv/bin/python -m src.week1_runner run --benchmark locomo --methods ours mem0 memorybank \
  --service-config configs/service/vikingjev-deepseek-flash-build.yaml \
  --deepseek-build mem0 memorybank --confirm-shared-budget
```

The runner creates a new timestamped output directory under `artifacts/week1` with its own indexes and freezes the selected build routes into the protocol fingerprint. Existing GPT-built stores and run directories are read-only for this workflow. The isolated service YAML keeps the original jev, directory selector, and embedding blocks identical and sets separate database and snapshot paths. Resume requires the same frozen build route. Official DeepSeek builds reject `--inherit-run`, and the baseline inheritance validator rejects a requested method when its parent and destination providers differ, before reading or copying a parent index. Legacy manifests without build routes are treated as OpenRouter GPT for this check.

Answer-only replay records the source run's build routes when available. The workers receive model configuration and a dummy loopback credential. The gateway alone authenticates official requests with `DEEPSEEK_API_KEY`. It sends official builds to `https://api.deepseek.com/chat/completions` with `thinking: {"type": "disabled"}`.

## API behavior and accounting

- VikingJev sends the existing extraction prompt and source data with the original schema appended to the system prompt as JSON instructions. Chat Completions uses `json_object` mode, and the existing validator still checks fact fields, temporal values, and source ranges. [DeepSeek JSON Output](https://api-docs.deepseek.com/guides/json_mode/)
- The pinned Mem0 extract and update prompts already request JSON objects. The gateway validates fact strings and memory action structure before returning results to the worker. These pinned paths use no tools. Empty or truncated completions, reasoning or tool output, and invalid JSON fail the request.
- MemoryBank retains its messages, stop sequences, temperature, 400-token cap, and sampling arguments. DeepSeek returns one choice by default and documents that it ignores the two penalty arguments and fixes non-thinking Flash `top_p` at 1.0. [DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)
- The gateway reserves against the 1M-token context at the cache-miss peak rate plus the stage's full output cap. The initial bound is $0.3049152 for a 4096-token request or $0.30048 for a 400-token request. With valid usage, it settles at peak rates of $0.006 per million cached input tokens, $0.30 per million uncached input tokens, and $1.20 per million output tokens. A proven pre-send transient failure can retry with a new reservation. Unknown billing retains its reservation and stops paid requests. [DeepSeek Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing/)
- With separate authorization, a tiny sample should verify live JSON/schema adherence, Mem0 action semantics, summary behavior, and reported token usage against the reservation and settlement. Large reservations can block calls even when their settled cost would be small.

```bash
.venv/bin/python -m pytest -q tests/test_week1_official_build.py tests/test_week1_official_answer.py
```
