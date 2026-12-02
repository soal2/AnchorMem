# Official DeepSeek final answers in the formal week-one runner

`--answer-config configs/evaluation/locomo-dev-deepseek-flash-answer.yaml` switches the final answer to official `deepseek-flash` for LoCoMo with `ours`, `mem0`, or `memorybank`, and for the MemoryBank **dataset** with `ours` or `mem0`. Omit the flag for the original OpenRouter `openai/gpt-4o-mini` answer. The formal runner consumes the YAML's `answer` section. Benchmark selection and the remaining protocol follow the formal runner's existing CLI and service configuration.

Both routes use the same messages, temperature 0, and 512 output tokens. The official route sends `thinking: {"type": "disabled"}` directly in the Chat Completions JSON. This is the same wire parameter the OpenAI SDK sends through `extra_body`. The adapter reads only `DEEPSEEK_API_KEY` for this route and sends it only to `https://api.deepseek.com/chat/completions`. It does not follow redirects or use environment proxies. Memory building, extraction, consolidation, routing, embeddings, retrieval, and judging continue through their original paths when running normally. The DeepSeek request uses the smaller of the runner's attempt deadline and 120 seconds, with up to two transient retries and a separate reservation for each attempt. Empty, incomplete, or reasoning-bearing replies fail validation. [Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/), [thinking guide](https://api-docs.deepseek.com/guides/thinking_mode/)

## Offline preflight

These commands require no API keys and make no model calls. The first reports the historical shared budget stop. The second previews the $10 campaign and validates every requested frozen retrieval. It reports the baseline, increment, remaining balance, hard bound, historical stop, and retrieval hash. Preflight only reads the ledger and does not create an authorization receipt. Replay preflight requires the pinned `o200k_base` tokenizer in the existing tiktoken cache. It exits if the verified cache file is missing.

```bash
answer_cfg=configs/evaluation/locomo-dev-deepseek-flash-answer.yaml
source_run=artifacts/week1/20261105T122803255750Z

.venv/bin/python -m src.week1_runner answer-preflight --benchmark locomo \
  --answer-config "$answer_cfg"

.venv/bin/python -m src.week1_runner answer-preflight --benchmark locomo \
  --methods ours mem0 memorybank --max-questions 1 \
  --answer-only-from "$source_run" --answer-config "$answer_cfg" \
  --budget-usd 20 --campaign-increment-usd 10 --confirm-shared-budget

.venv/bin/python -m unittest discover -s tests -p test_week1_official_answer.py -v
```

For the MemoryBank dataset, substitute `--benchmark memorybank --methods ours mem0` and the source `artifacts/week1/20261103T012529354847Z`. The source must be a closed formal run with committed retrieval for every requested method/question pair. The cap selects the benchmark's source-order prefix. Incomplete source coverage can limit the common prefix. Preflight checks the frozen selection and dataset against current inputs, and checks the question, history, and delivered evidence for each pair. Keep the same source, methods, and question cap for both comparison arms and verify they print the same `retrieval_sha256`.

## Authorized official answer-only runs

The historical shared budget remains exhausted at its $20 hard limit and $18 normal limit. Its ledger carries $13.237952056 spent and $4.742662528 reserved. The single $10 increment is authorized for formal DeepSeek answer-only replays on LoCoMo and the MemoryBank dataset. Ordinary runs, pre-campaign resumes, and the GPT answer arm are outside this authorization. Launch requires both `OPENAI_API_KEY` and a distinct `DEEPSEEK_API_KEY` in the process environment.

The LoCoMo template uses one question per method. Select the comparison's source-order question cap using offline preflight.

```bash
.venv/bin/python -m src.week1_runner run --benchmark locomo \
  --methods ours mem0 memorybank --max-questions 1 \
  --answer-only-from "$source_run" --answer-config "$answer_cfg" \
  --budget-usd 20 --campaign-increment-usd 10 --confirm-shared-budget
```

For MemoryBank use `--benchmark memorybank --methods ours mem0` and its source path above. Both benchmarks draw from the same pool. To resume a new run, replace `--answer-only-from` with `--run-dir <new-run-dir>` and preserve the benchmark, method order, question cap, budget flags, confirmation, and answer config. The new run manifest freezes the campaign receipt and resume uses the balance left in the shared ledger. New manifests freeze the actual answer route. Replay runs also freeze the source and evidence digest and read their own verified copy on resume. They create no indexes, run no memory build or search, and compute fresh answers and scores. MemoryBank runs also generate fresh responses from the original judge. Replay works independently of the source run's answer model or answer completeness.

## Accounting

On first campaign entry, under the existing shared gateway lock, the gateway appends an authorization receipt to `artifacts/week1/api-ledger.jsonl`. The receipt freezes baseline committed as baseline spent plus baseline reserved. The round's hard bound is baseline committed plus $10, currently $27.980614584. Remaining is that bound minus current spent and outstanding reservations. New spend plus new outstanding reservations can consume the full $10 with no separate retry cushion. Campaign completions preserve the historical exhausted stop for legacy readers, and the shared budget summary keeps the $20/$18 limits and exhausted stop.

The gateway reserves one attempt at a time and settles or releases it before any next official answer, GPT judge, or retry. Every attempt uses the shared ledger and call checkpoints. If an attempt cannot be settled or released, the gateway retains the full reservation and stops the campaign, including on resume. A successful HTTP response with missing or invalid billing usage triggers this stop.

Before each DeepSeek POST, the gateway reserves $0.3006144 for one million input tokens at the peak uncached rate plus 512 output tokens at the peak rate. Valid usage settles the reservation at the applicable peak cache-hit, cache-miss, and output rates. The ledger labels the settlement as a peak USD upper bound. Recheck the official USD pricing table before any later authorized invocation. [Official model pricing](https://api-docs.deepseek.com/quick_start/pricing/)

There is no live inference validation. Existing historical runs retain their original code fingerprints and require their original frozen code for ordinary resume. Retrieval replay creates separate run directories and opens the source task database read-only.

## One-time settlement of the authorized timeout

The authorization covers the DeepSeek answer for MemoryBank on LoCoMo question
`conv-26#q0005` in run `20261120T082040396162Z`. A later operator can run this
command from the repository root against the shared ledger, with the gateway
stopped. The command requires no API keys.

```bash
.venv/bin/python -m src.week1_runner settle-campaign-call \
  --call-id 77602488a3ba4c3c8b73fab06fc21552 \
  --confirm-upper-usd 0.3006144 \
  --authorize-conservative-settlement
```

The command records an `official-answer-campaign-conservative-settlement`
event with the original call ID, quoted upper bound, campaign receipt, and
operator confirmation. The original reservation and completion stay in the
ledger. The gateway moves $0.3006144 from reserved to conservative spent and
keeps actual vendor billing unknown. A later vendor bill correction requires
separate authorization and a new audit event. Repeating the same authorized
command reports `already_settled` and adds no charge.

The expected shared-ledger balances after this event are $13.572468772 spent,
$4.742662528 reserved (historical only), and $18.3151313 committed. Remaining
campaign headroom is $9.665483284 and the hard bound is $27.980614584. The
settlement leaves the legacy budget summary at its historical $20/$18 limits
and exhausted stop.

The event resolves only this attempt's stop. Other unknowns, open campaign
reservations, and billing stops still block the gateway. Future unknowns will
stop the campaign and require their own explicit authorization. Once the
campaign clears preflight, the same timed-out request can be retried as a
separately reserved attempt within the existing retry limit. Resume still
requires the frozen `--answer-config`, campaign receipt, and
`--budget-usd 20 --campaign-increment-usd 10 --confirm-shared-budget`. For a run
frozen before this change, the existing `amend-code` workflow can record the
allowed gateway and runner code changes while preserving the frozen protocol
and route fingerprint. Live settlement, code amendment, and resume are
outside the scope of this implementation.
