# Week-one PersonaMem v1 32k

The formal week-one runner supports the official PersonaMem v1 32k data with retrieval-based answering through VikingJev (`ours`), Mem0, and MemoryBank. The persona-2 pilot is a technical gate for a separate evaluation on the complete 32k split. No paid run was started while implementing this change.

## Frozen data

The source is [PersonaMem-v1 on Hugging Face at revision `a8076d5608c93ba2a28983cd78aa99b01a163ae7`](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1/tree/a8076d5608c93ba2a28983cd78aa99b01a163ae7). The [source manifest](../configs/datasets/personamem-v1-32k.json) pins these two files under `data/week1/datasets/personamem-v1-32k/`.

| File | SHA-256 |
|---|---|
| `questions_32k.csv` | `cccd34cf53e0bc4d9536c04cff5ca045156d9a4e227e83327112482840bbc93c` |
| `shared_contexts_32k.jsonl` | `217247ebfec9e8442fc53570c795ab69f21aad08745f7de78d9beab51b122d4a` |

| Frozen subset ID | Questions | Shared contexts | Distinct cuts |
|---|---:|---:|---:|
| `personamem-v1-32k-persona-2-pilot` | 28 | 1 | 8 |
| `personamem-v1-32k-full` | 589 | 37 | 222 |

The downloaded files confirm the prior full-split and pilot counts. The full split contains 20 persona IDs. The pilot filter is `persona_id == "2"` in CSV source order. The existing PersonaMem v2 preparation and evaluator remain separate.

Each question uses exactly `context[:int(end_index_in_shared_context)]`. The index is exclusive and counts messages, including any visible system turns. The loader validates file hashes before use and scopes each history by persona ID, shared context ID (variant), and cut. It passes only source role and content to ingestion. Retrieval receives the user message. The official options enter only the answer prompt. The scoring stage reads `correct_answer` from the pinned CSV after an answer is recorded. Other answer-key fields are excluded from runner inputs. [Official repository README](https://github.com/bowen-upenn/PersonaMem#benchmark-data), [official inference.py](https://github.com/bowen-upenn/PersonaMem/blob/main/inference.py).

## Build, retrieval, and scoring

All three methods independently rebuild each cut in both splits. A committed index is reused for questions at its own cut. Retrieval runs on a disposable copy of that index, so search-side mutations, including MemoryBank recall updates, cannot feed the next question. Ingestion checkpoints can resume completed units within the same method and cut. No method reuses an index across cuts or across the pilot and full split.

- VikingJev ingests the visible roles and text in blocks beginning at source system turns, with the existing 20-message ingestion units. Incremental equivalence across cuts has not been established for a partial ingestion unit, contextual fact extraction, or consolidation.
- Mem0 uses the same source blocks and ingestion units. Its user/assistant adapter receives visible system turns as user-role text explicitly labeled `[History role: system]`. Mem0 extraction and update semantics can depend on batch boundaries and existing memory. Cross-cut incremental equivalence has not been established.
- MemoryBank performs the author summary and index build for the whole visible prefix at every cut. Its dated history adapter uses synthetic ordinal days starting on `2000-01-01`, one day per source block, and sets the memory clock to the last visible block date. Dates provide ordering for the baseline. They do not represent official conversation timestamps. Summary recomputation, forgetting, and index rebuilds can change with the cut, so the runner uses fresh builds.

The build uses official DeepSeek Flash with thinking disabled for VikingJev fact extraction, Mem0 extraction/update, and MemoryBank summarization. VikingJev observation rewrite still uses GPT (`openai/gpt-4o-mini`). Consolidation decisions and directory selection still use `typesafe/jev-1.13` with the existing parameters. Embeddings still use `openai/text-embedding-3-small` with 1,024 dimensions. Final answers use the official DeepSeek Flash endpoint with thinking disabled.

The same multiple-choice prompt template presents the user message and the four official options to every method. Evidence comes from that method's retrieval, up to the existing 16,000-token evidence limit. The official long-context inference instead supplies the full sliced context and appends the question and options. The runner preserves the letter order from `all_options` and accepts its JSON and Python-list encodings. The primary quality metric is four-choice accuracy under the official PersonaMem `extract_answer` rules. Reports recompute it offline from saved answers and the pinned answer key. The official parser accepts a closing `</final_answer>` tag and falls back to scanning the full response when needed. The strict parser and its `score`, `accuracy`, and `invalid_outputs` remain auxiliary fields in `metrics.json`. There is no judge call.

## Offline preparation and scale

From the repository root, use the prepare script without flags to verify already staged files. To fetch missing files, run the same script with `--download`. It fetches only the two pinned public 32k files and verifies their hashes before publishing them. Preflight and dry-run require the existing frozen week-one baseline environments and already cached, hash-verified `o200k_base` and `cl100k_base` tokenizers. Both are read-only and report key presence as booleans.

```bash
.venv/bin/python scripts/prepare_week1_personamem.py
.venv/bin/python -m src.week1_runner preflight --benchmark personamem --personamem-split persona-2
.venv/bin/python -m src.week1_runner dry-run --benchmark personamem --personamem-split persona-2
.venv/bin/python -m src.week1_runner preflight --benchmark personamem --personamem-split full
.venv/bin/python -m src.week1_runner dry-run --benchmark personamem --personamem-split full
```

| Offline count | Persona-2 pilot | Full |
|---|---:|---:|
| Questions per method | 28 | 589 |
| Unique snapshots per method | 8 | 222 |
| Snapshot builds across three methods | 24 | 666 |
| Source tokens across snapshots, per method | 141,883 | 5,316,164 |
| Largest snapshot by source tokens | 19,221 | 29,506 |
| Answer template and choices without evidence, tokens per method | 12,024 | 237,141 |
| Answers across three methods before retries | 84 | 1,767 |

Source tokens sum `o200k_base` counts for each visible message's content, once per snapshot per method. These are local size measurements. Vendor token totals include method-specific prompts, evidence, embedding batches, and retries. Rebuilding repeated prefixes makes full history processing substantially larger than the pilot. A pilot pass authorizes automatic continuation within the same cap and gives no assurance that the full split can finish on the remaining balance.

## Resume the authorized experiment

The original $1 authorization remains the founding receipt and the identity of the existing persona-2 pilot. The authorized $10 addition raises the **same experiment** to a combined **$11 spent plus outstanding reservations** cap. It covers the pilot, full split, retries, Jev, embeddings, GPT observation rewrite, and official DeepSeek build and answer calls. The shared $20/$18 accounting is revalidated read-only. Its $13.997220672 spent and $4.742662528 reserved remain frozen at $18.739883200 committed. The combined hard bound is $29.739883200. At the earlier budget-exhausted stop, the experiment had $0.712460928 spent and $0 reserved, leaving $10.287539072 of headroom after the raise. The separate $10 official-answer campaign is excluded.

From the repository root, record the operational amendment on the existing pilot. This records the capped MemoryBank summary validator, scoped recovery, settlement, and timeout retry changes against the frozen source hashes.

```bash
.venv/bin/python -m src.week1_runner amend-code \
  --run-dir artifacts/week1/personamem-v1-32k/personamem-v1-32k-persona-2-pilot \
  --reason "Record the authorized PersonaMem extraction settlement and retain unknown timeout reservations across bounded retries."
```

The $11 cap is already authorized for this pilot. The increment authorization recorded the new cap in the isolated `api-ledger.jsonl` and `experiment-authorization-increments.jsonl`. Settlement validates those records and the founding $1 receipt.

The operator may conservatively settle the single VikingJev official DeepSeek extraction attempt at cut 106 (`0:0`) that ended in `AttemptDeadlineExceeded`. This local command needs no model credentials.

```bash
.venv/bin/python -m src.week1_runner settle-personamem-call --benchmark personamem \
  --call-id 9e2f5a99b157444992b6b14f525bfc48 \
  --confirm-upper-usd 0.3049152 --authorize-conservative-settlement
```

Settlement appends one `personamem-experiment-conservative-settlement` event to the isolated ledger and refreshes its budget summary. The $0.3049152 is an authorized conservative upper, with vendor billing still unknown. Repeating the command returns `already_settled`. After the settlement, the isolated balances should be:

| Balance | USD |
|---|---:|
| Spent | 1.075163726 |
| Reserved | 0 |
| Committed upper | 1.075163726 |
| Remaining | 9.924836274 |
| Authorized cap | 11 |

The billing stop clears when this was the only outstanding unknown. The founding $1 receipt, its $19.739883200 hard bound and $4.742662528 historical reservation, and the historical shared ledger remain intact.

Resume the same pilot with nonempty, distinct vendor keys in the process environment. The runner reuses successful checkpoints and requeues the budget-stopped task for cut 106 under the same pilot. Recovery remains available for the two audited MemoryBank builds at cuts 126 and 113 and their blocked questions. Each new attempt draws from the same cap.

```bash
.venv/bin/python -m src.week1_runner run --benchmark personamem --personamem-split persona-2 \
  --run-dir artifacts/week1/personamem-v1-32k/personamem-v1-32k-persona-2-pilot \
  --service-config configs/service/vikingjev-deepseek-flash-build.yaml \
  --deepseek-build mem0 memorybank \
  --answer-config configs/evaluation/personamem-v1-32k-deepseek-flash-answer.yaml \
  --budget-usd 20 --experiment-increment-usd 11 --confirm-experiment-budget
```

The runner automatically starts the full split after a finished, complete pilot with all build and QA tasks successful and the frozen receipt, methods, and split intact. Accuracy and strict output format are outside the technical gate. An unfinished, failed, or budget-stopped pilot cannot unlock full. Each split has its own manifest, indexes, and report. Pilot scores are pilot results. Only a completed full-split report can set `official_full_complete`.

To resume an already-started full stage, use the same run options with `--personamem-split full` and `--run-dir artifacts/week1/personamem-v1-32k/personamem-v1-32k-full`. If the process exits after the pilot passes and before creating the full stage, omit `--run-dir` for the first full invocation. Both stages draw from the remaining balance under the same $11 cap. A new experiment must start with the founding $1 cap. After this raise, every run and resume must specify the authorized $11 cap.

All billable routes, including Jev, GPT rewrite, embeddings, DeepSeek build and answers, and each retry, reserve their upper bound before sending. Known charges release unused reservation headroom. For example, the official answer quote is $0.3006144 using the full model context at the peak input rate plus the bounded output.

Eligible transport timeouts with no HTTP status, usage, request ID, or actual cost keep their full reservation. Each bounded retry uses a fresh call ID and reserves its own upper under the same cap. A later success preserves the earlier timeout reservations. Reports show them as unknown costs, and settling any of them requires a separate explicit authorization. Proven unsent connection failures can retry at zero cost. Other unresolved billing evidence can still block paid calls.

The first attempt that cannot reserve its upper stops the stage as `budget-stopped`. A task that runs out of timeout retries stays incomplete, and other tasks may proceed while headroom remains. The official timeout stays at 120 seconds per attempt. The process watchdog and task checkpoints remain active throughout each stage.
