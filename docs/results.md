# Model comparison on EU and Austrian IT law (eu-recht)

*Generated from `evals/results/` (eu-recht, `test` split). The tables are computed from the linked JSON run files; free local models have 0 API money cost. The notes name the run each number comes from.*

## Hardware

AMD Ryzen 5 8640U (6 cores / 12 threads), 16 GB RAM (15.3 GB usable), Windows 11 Home, CPU-only inference via Ollama 0.40.24, Postgres 17 + pgvector in Docker Desktop. Each `test` run unloaded all chat and embedding models beforehand so every row starts cold with no KV-cache carryover.

## Comparison (`test` split)

| Model | Size | Search | Embed | Hit@1 / @5 | Right source | Facts (ans / +quotes) | Correct `not_found` | Wrong `not_found` | Median / slowest | Cost / right ans | Run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 0 (word match) | KeywordSearcher | — | 8/20 / 11/20 | 8/20 (40%) | 4/20 / 4/20 (20%) | 0/5 (0%) | 0/20 (0%) | 0.00s / 0.01s | 0.03s, 0 tok | [`5021f2c`](../evals/results/20261219T140901Z_eu-recht_test_baseline.json) |
| `baseline` | 0 chat + 0.57B (1.2 GB F16) | pg-meaning | bge-m3 | 18/20 / 18/20 | 18/20 (90%) | 14/20 / 14/20 (70%) | 0/5 (0%) | 0/20 (0%) | 0.15s / 0.21s | 0.27s, 0 tok | [`1a81973`](../evals/results/20261219T140918Z_eu-recht_test_baseline.json) |
| `baseline` | 0 chat + 0.60B (0.6 GB Q8_0) | pg-meaning | qwen-embed | 17/20 / 19/20 | 17/20 (85%) | 12/20 / 12/20 (60%) | 0/5 (0%) | 0/20 (0%) | 0.27s / 0.35s | 0.56s, 0 tok | [`4fd10f9`](../evals/results/20261219T140940Z_eu-recht_test_baseline.json) |
| `qwen-2b` | 1.9B (2.7 GB Q8_0) | pg-meaning | qwen-embed | 17/20 / 19/20 | 11/20 (55%) | 10/20 / 11/20 (55%) | 5/5 (100%) | 7/20 (35%) | 28.41s / 40.00s | 41.63s, 2077 tok | [`a4d503b`](../evals/results/20261219T142101Z_eu-recht_test_qwen-2b.json) |
| `gemma-e2b` | 4.6B / E2B (4.6 GB Q4_K_M) | pg-meaning | qwen-embed | 17/20 / 19/20 | 17/20 (85%) | 13/20 / 14/20 (70%) | 5/5 (100%) | 2/20 (10%) | 13.70s / 26.18s | 19.78s, 1965 tok | [`da74f25`](../evals/results/20261219T142732Z_eu-recht_test_gemma-e2b.json) |
| `qwen-4b` | 4.2B (3.3 GB Q4_K_M) | pg-meaning | qwen-embed | 17/20 / 19/20 | 18/20 (90%) | 15/20 / 17/20 (85%) | 5/5 (100%) | 1/20 (5%) | 37.15s / 159.37s | 50.80s, 1750 tok | [`cd17650`](../evals/results/20261219T144629Z_eu-recht_test_qwen-4b.json) |
| `qwen-4b` | 4.2B (3.3 GB Q4_K_M) | pg-meaning | bge-m3 | 18/20 / 18/20 | 15/20 (75%) | 12/20 / 15/20 (75%) | 5/5 (100%) | 3/20 (15%) | 42.65s / 92.45s | 56.79s, 2104 tok | [`0b2b9f5`](../evals/results/20261219T150540Z_eu-recht_test_qwen-4b.json) |

## `dev` ablations

| Setting | Model | Size | Search | Embed | Hit@1 / @5 | Right source | Facts (ans / +quotes) | Correct `not_found` | Wrong `not_found` | Median / slowest | Cost / right ans | Run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Embed: bge-m3 (pg-meaning) | `baseline` | 0 chat + 0.57B (1.2 GB F16) | pg-meaning | bge-m3 | 13/20 / 19/20 | 13/20 (65%) | 11/20 / 11/20 (55%) | 0/5 (0%) | 0/20 (0%) | 0.13s / 0.18s | 0.38s, 0 tok | [`f95d832`](../evals/results/20261219T151015Z_eu-recht_dev_baseline.json) |
| Embed: qwen-embed (pg-meaning) | `baseline` | 0 chat + 0.60B (0.6 GB Q8_0) | pg-meaning | qwen-embed | 16/20 / 19/20 | 16/20 (80%) | 15/20 / 15/20 (75%) | 0/5 (0%) | 0/20 (0%) | 0.26s / 0.35s | 0.46s, 0 tok | [`6556295`](../evals/results/20261219T124613Z_eu-recht_dev_baseline.json) |
| Embed: qwen-embed (pg-both) | `baseline` | 0 chat + 0.60B (0.6 GB Q8_0) | pg-both | qwen-embed | 13/20 / 18/20 | 13/20 (65%) | 12/20 / 12/20 (60%) | 0/5 (0%) | 0/20 (0%) | 0.27s / 0.32s | 0.66s, 0 tok | [`ccf3c27`](../evals/results/20261219T121751Z_eu-recht_dev_baseline.json) |
| Chat: gemma-e2b (thinking off) | `gemma-e2b` | 4.6B / E2B (4.6 GB Q4_K_M) | pg-meaning | qwen-embed | 16/20 / 19/20 | 17/20 (85%) | 14/20 / 15/20 (75%) | 4/5 (80%) | 2/20 (10%) | 13.04s / 30.07s | 20.02s, 2061 tok | [`d29527f`](../evals/results/20261219T130604Z_eu-recht_dev_gemma-e2b.json) |
| Chat: qwen-4b (number check ON, Ollama default presence_penalty=1.5) | `qwen-4b` | 4.2B (3.3 GB Q4_K_M) | pg-meaning | qwen-embed | 16/20 / 19/20 | 19/20 (95%) | 15/20 / 17/20 (85%) | 4/5 (80%) | 0/20 (0%) | 38.07s / 58.82s | 45.54s, 1644 tok | [`ab7edf6`](../evals/results/20261219T132214Z_eu-recht_dev_qwen-4b.json) |
| Ablation: qwen-4b (--no-number-check) | `qwen-4b` | 4.2B (3.3 GB Q4_K_M) | pg-meaning | qwen-embed | 16/20 / 19/20 | 19/20 (95%) | 14/20 / 17/20 (85%) | 4/5 (80%) | 0/20 (0%) | 37.41s / 55.58s | 44.79s, 1586 tok | [`68952f9`](../evals/results/20261219T133908Z_eu-recht_dev_qwen-4b.json) |
| Ablation: qwen-4b (--presence-penalty 0, warm KV cache) | `qwen-4b` | 4.2B (3.3 GB Q4_K_M) | pg-meaning | qwen-embed | 16/20 / 19/20 | 19/20 (95%) | 15/20 / 17/20 (85%) | 4/5 (80%) | 0/20 (0%) | 17.94s / 45.54s | 24.86s, 1578 tok | [`393d665`](../evals/results/20261219T134813Z_eu-recht_dev_qwen-4b.json) |
| Chat: qwen-2b (Ollama default presence_penalty=1.5) | `qwen-2b` | 1.9B (2.7 GB Q8_0) | pg-meaning | qwen-embed | 16/20 / 19/20 | 10/20 (50%) | 7/20 / 8/20 (40%) | 4/5 (80%) | 10/20 (50%) | 29.14s / 93.25s | 64.90s, 3142 tok | [`7a262cb`](../evals/results/20261219T125930Z_eu-recht_dev_qwen-2b.json) |
| Ablation: qwen-2b (--presence-penalty 0) | `qwen-2b` | 1.9B (2.7 GB Q8_0) | pg-meaning | qwen-embed | 16/20 / 19/20 | 5/20 (25%) | 3/20 / 3/20 (15%) | 5/5 (100%) | 14/20 (70%) | 32.60s / 153.15s | 118.85s, 5964 tok | [`0fe1ace`](../evals/results/20261219T140420Z_eu-recht_dev_qwen-2b.json) |

Notes on `dev` choices locked before touching `test`:
- **Number check stays ON.** Turning it off dropped `qwen-4b` answer-text facts from 15/20 (`ab7edf6`) to 14/20 (`68952f9`): on `q16`, it accepted a paraphrased `"35 Millionen EUR"` instead of retrying and writing the verbatim `"35 000 000 EUR"`.
- **Ollama's default `presence_penalty` (`1.5`) stays.** On `qwen-4b`, `presence_penalty=0` (`393d665`) gave identical accuracy to default (`ab7edf6`: 19/20 right source, 17/20 facts) with 0 retries vs 1 (4,516 vs 4,871 output tokens); its lower wall time (17.94s vs 38.07s median) probably came from Ollama reusing the KV-cache prefix from the immediately preceding `qwen-4b` run rather than from `presence_penalty` itself. On `qwen-2b`, `presence_penalty=0` (`0fe1ace`) cut right source in half compared to default (`7a262cb`: 5/20 vs 10/20) and pushed wrong `not_found` from 10/20 to 14/20.
- **Thinking stays OFF on `gemma-e2b` (`reasoning_effort = "none"`), and `max_tokens = 1024` caps runaway loops.** `gemma-e2b` ran with thinking off (`d29527f`: 17/20 right source, 13.04s median). Capping `max_tokens` plus retrying truncated JSON replies (`InvalidJsonReply`) let `qwen-2b` recover cleanly from a quote-repetition loop on `q14` instead of failing the run (recorded as an `invalid_json` retry in `7a262cb`).
- **Search mode stays `pg-meaning`.** Pure vector search beat `pg-both` on `dev` for both `bge-m3` ([`1ea9e96`](../evals/results/20261219T010050Z_eu-recht_dev_baseline.json) 19/20 vs [`af81adb`](../evals/results/20261219T010058Z_eu-recht_dev_baseline.json) 18/20 `hit@5`) and `qwen-embed` (`6556295` 19/20 vs `ccf3c27` 18/20 `hit@5`).

## Most interesting mistakes

- **`q38`** (`qwen-4b`, [run](../evals/results/20261219T144629Z_eu-recht_test_qwen-4b.json)): Search missed KI-VO Art. 113 (returning Art. 6 and Art. 111 instead), and `qwen-4b` cited Art. 111 Abs. 2's 2. August 2030 legacy-system deadline instead of noticing the scope mismatch and returning `not_found`.
- **`q33`** (`qwen-2b`, [run](../evals/results/20261219T142101Z_eu-recht_test_qwen-2b.json)): NIS 2 Art. 30 (voluntary reporting) sat at rank 3 in the prompt, yet `qwen-2b` anchored on rank-1 Art. 23 Abs. 1 (mandatory reporting) and inverted the answer to 'Nein' backed by a real but inapplicable quote.
- **`q33`** (`qwen-4b`, [run](../evals/results/20261219T144629Z_eu-recht_test_qwen-4b.json)): With `qwen-embed`, NIS 2 Art. 30 was in the top-5 hits, but `qwen-4b` altered the wording of its quote on both attempts (`bad_quote` twice) so the verbatim quote check refused the answer as `not_found`.
- **`q39`** (`gemma-e2b`, [run](../evals/results/20261219T142732Z_eu-recht_test_gemma-e2b.json)): All five retrieved passages came from KI-VO Art. 73, yet `gemma-e2b` cited only Abs. 4 and applied its ten-day death deadline to general incidents while omitting the 15-day rule in Abs. 2.
- **`q43`** (`qwen-4b`, [run](../evals/results/20261219T150540Z_eu-recht_test_qwen-4b.json)): `bge-m3` filled all five hits with DORA passages and missed NISG § 24 (`hit@5` false), whereas `qwen-embed` retrieved NISG § 24 at rank 5 and let `qwen-4b` cite the Austrian rule.

## Recommendation

**Default chat model: keep `qwen-4b` (`qwen3.5:4b`, 3.3 GB).** On the held-out `test` split with `qwen-embed` (`cd17650`), `qwen-4b` achieved the highest accuracy — 18/20 (90%) right source, 17/20 (85%) facts (answer + quotes), 5/5 (100%) correct `not_found`, and only 1/20 (5%) wrong `not_found`. For users on CPU-only laptops who prioritize interactive speed over the last 10–15 points of factual completeness, **`gemma-e2b` (`gemma4:e2b`, thinking off, `da74f25`)** is the clear runner-up: nearly 3x faster (13.70s vs 37.15s median, 26.18s slowest) with 17/20 right source and 5/5 correct `not_found`. Do not use `qwen-2b` (`a4d503b`) as default — it is both slower than `gemma-e2b` (28.41s median) and much less accurate (11/20 right source, 7/20 wrong `not_found`).

**Recommended embedding model: consider switching `default_embed` to `qwen-embed` (`qwen3-embedding:0.6b`, 0.6 GB)** in a follow-up change alongside updating the README and Docker docs. Slightly ahead on retrieval and half the disk size of `bge-m3` (0.6 GB vs 1.2 GB): on `dev`, `qwen-embed` beat `bge-m3` on `hit@1` (16/20 in `6556295` vs 13/20 in `f95d832`) while tying `hit@5` (19/20); on `test`, `hit@5` was 19/20 (`4fd10f9`) vs 18/20 (`1a81973`, within single-question noise), while end-to-end with `qwen-4b` the gap was larger (`cd17650` vs `0b2b9f5`: 18/20 vs 15/20 right source, 17/20 vs 15/20 facts, 1/20 vs 3/20 wrong `not_found`).

## What these questions cannot tell us

- 25 test questions (20 answerable, 5 unanswerable) are small: a single question shifts any percentage by 5 points (or 20 points on `not_found`), so differences of 1–2 questions are within noise.
- All questions are clean, single-turn German questions against five consolidated IT-law texts; they do not measure noisy user typos, English or mixed-language queries, follow-up turns, or other domains.
- Automated `must_contain` string checks catch missing deadlines and fines without an AI judge, but cannot verify legal nuance and can penalize valid wording (for example, `q29` in `cd17650` wrote singular 'Bezirksverwaltungsbehörde' where the rubric expected plural 'Bezirksverwaltungsbehörden', and 'keine weitere Geldstrafe' where it expected 'keine Geldstrafe').
- Only single-law `questions.jsonl` is in the main table; cross-law questions that require combining two statutes are evaluated separately in `evals/eu-recht/multi_law.jsonl`.
- Latencies reflect CPU-only inference on one 16 GB laptop (Ryzen 5 8640U) with cold-loaded models; GPU laptops or warm KV caches should run faster, and concurrent multi-user throughput was not tested.
- Paid cloud models were intentionally excluded (cost guardrail), so these numbers do not tell us how much headroom a frontier cloud model would add on the remaining misses.
