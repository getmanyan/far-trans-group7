# Group 7 "MLegends": FAR-Trans team project (LLM4Rec, HSE University)

Team: Anastasia Getman (Гетман Анастасия), Maria Senenko (Сененко Мария), Dilara Faritova (Фаритова Дилара).

**Final paper:** [Repeat, Then Explore: Behavioural Exploration Beats the Supplied LLM Encoder on FAR-Trans](https://docs.google.com/document/d/1eZbEjtnOOaqqvzqgyhIVp9k9w0HjUz3XzUIuI7IQiuw/edit?tab=t.0)  

**Frozen method commit:** `54edfec` · **official run commit:** `d53935d` · course section: AVITO.

## 1. Task and question

For each evaluated client, a Top-10 list of FAR-Trans assets, scored by nDCG@10 against purchases in the evaluation window.

Final question: does a repeat-plus-explore recommender (the client's own assets in Latest-buy order, remaining slots filled by a behavioural method) beat Latest buy and the supplied LLM Encoder, and does adding an LLM view of the assets to the exploration step improve it further?

## 2. Final method (the one in `predictions.csv`)

Method name in the CSV: `latest_buy_item_knn`. No LLM, no randomness, no fallback.

- Prefix: the client's distinct previously bought eligible assets, in course Latest-buy order (most recent first).
- Fill: the remaining slots by item-based kNN (cosine similarity on the binary customer x asset Buy matrix before the cutoff, score summed over the client's assets weighted by buy count; held assets excluded). Ties: score rounded to 1e-12, then ascending ISIN.
- Chosen on development windows only (1 Apr, 1 Jun, 1 Jul 2021) and frozen before the single official run.

## 3. Official protocol (AVITO)

Cutoff 2021-09-01, purchases in [2021-09-01, 2021-10-31), 1,000 warm users (`users.txt`, SHA-256 `89f73dce48e5...`), 785 eligible assets, repeat purchases allowed, binary nDCG@10, empty truth counted as zero. 149 users have eligible purchases.
Protocol SHA-256 reported by the evaluator: `ed65b0fe223f6c0821d98e7a6bd4fa2cc419d1485d69bab4c49b090348e84b76`.

## 4. Official results (package evaluator `avito_final_evaluate.py`)

| Method | nDCG@10, all 1,000 | nonempty (149) |
|---|---|---|
| **Latest buy + item-kNN (ours)** | **0.06926** | 0.4648 |
| Supplied LLM Encoder | 0.06526 | 0.4380 |
| Encoder control: no-LLM original-text fill | 0.06569 | 0.4409 |
| Supplied LLM Ranker | 0.03392 | 0.2277 |
| Ranker control (= CBF) | 0.03208 | 0.2153 |
| Latest buy | 0.06558 | 0.4401 |
| Latest buy or sell | 0.06427 | 0.4313 |
| Popularity | 0.02080 | 0.1396 |

Ours vs Latest buy: +0.0037, 95% CI [+0.0019, +0.0057] (18 clients better, 0 worse). Ours vs supplied Encoder: +0.0040 [+0.0015, +0.0067].
Unrounded score of `predictions.csv`: 0.06925810783509224 (SHA-256 of the file `a50d9c98f41e...`). Development results (not official) are in the paper, Table 2.

## 5. How to reproduce

Dependencies: Python 3.13, numpy 2.5, scipy 1.18. Course starter: `dryjins/RecSys-LLMs` commit `97a6d45` (identical to the package starter). HW3 used starter commit `f6850861ea20a51e1fb018ee4e5f840c2ac759e0`.
Data: FAR-Trans is not stored here, download it from https://researchdata.gla.ac.uk/1658/ (CC BY 4.0). The evaluator checks the SHA-256 of the four source CSVs.

```bash
# final method -> predictions.csv
python maria_final/final_run.py --course-dir RecSys-LLMs/project --data-dir FAR-Trans \
  --users-file users.txt --cutoff 2021-09-01 --horizon-days 60 --output-dir out/avito_official

# score it (run from the AVITO package folder)
python3 avito_final_evaluate.py --data-dir /path/to/FAR-Trans --predictions predictions.csv
```

Outputs are in `maria_final/out/avito_official/`. The supplied Ranker was run with `maria_final/run_ranker_avito_gpu.py` (Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, bf16, torch 2.8.0, transformers 4.57.6; 278 of 1,000 outputs invalid and served by the fallback).

## 6. Where each member's work is

| Member | Work | Location (commit) |
|---|---|---|
| Maria Senenko | Development comparisons beyond CBF, repeat/new analysis; final method script, freeze, official run; package check and Encoder replay; supplied Ranker run | `maria_final/`, branch `maria/final-dev-comparisons` (`76086dd`, `de34465`, `54edfec`, `d53935d`, `ce07cab`) |
| Dilara Faritova | Research question and final design; pre-registered LLM matched-control ablation; exact reproduction of the hybrid | `dilara_final/`, branch `dilara/final-llm-ablation` (`68b94ec`) |
| Anastasia Getman | HW2 closed-schema extractor and rule control (`639173d`); HW3 attribute-weight ablation (`82ef64a`); independent reproduction of the development comparisons; independent evaluator run and recomputation of the headline statistics | `anastasia_hw2/`, `anastasia_hw3/`, `anastasia_final/` |

Earlier phases: HW2 (`anastasia_hw2/`, `dilara_hw2/`, branch `maria/hw2-paraphrase-encoder`) and HW3 encoder studies (branches `maria/hw3-encoder-ablation` `75e4c17`, `dilara/hw3-retry-ablation` `2e4a253`).

## 7. Independent checks (`anastasia_final/`)

- `evaluator_output.txt`: output of the official evaluator on the submitted `predictions.csv`.
- `verify_paper_stats.py` and `verify_paper_stats_output.txt`: recompute Latest buy, the paired comparison with Latest buy, repeat/new counts, the free-slot case and the Latest-buy prefix property from the raw data using the course starter.
Performed together with Claude in a chat that is not exported.

## 8. AI usage

Claude (Anthropic) was used for code, analysis and drafting under the team's direction (commits carry a Co-Authored-By trailer). Anastasia's HW3 work also used Codex, and OpenCode (model Big Pickle) for a replay check; the exported session is in her HW3 submission. See the paper's "Use of AI tools" for what was and was not re-run.

## 9. Limitations

One official window with 149 buyers; the gain over Latest buy rests on 18 clients. nDCG@10 measures agreement with purchases, not suitability or profit. Item-kNN cannot recommend assets without earlier buyers. Timing was measured on our own hardware.
