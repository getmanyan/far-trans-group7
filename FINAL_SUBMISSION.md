# Group 7 — AVITO final submission

**Final method:** Latest buy + item-kNN (`latest_buy_item_knn`). No LLM.
**Frozen before the official run:** commit [`54edfec`](https://github.com/getmanyan/far-trans-group7/commit/54edfec28c0d95a66704503bfecaa731ace748c2) (`maria_final/final_run.py`).
**Official run:** commit [`d53935d`](https://github.com/getmanyan/far-trans-group7/commit/d53935d274e2ffa01507358448f054d0b022409c); check against the official package: [`ce07cab`](https://github.com/getmanyan/far-trans-group7/commit/ce07cab5c14481e2454abd4fc6ef47281c2e9375).
**Paper:** `group7_final_paper.pdf` (submitted separately).

## Result on the official 1,000 AVITO users

| Method | nDCG@10 (all 1,000) | nonempty (149) |
|---|---|---|
| **Latest buy + item-kNN (ours)** | **0.06925810783509224** | 0.46481951567176005 |
| Supplied LLM Encoder | 0.06525523165570854 | 0.43795457487052714 |
| Encoder control (no-LLM original-text fill) | 0.06569308303093623 | 0.44089317470427 |
| Supplied LLM Ranker (`llmrank`) | 0.034644058199752525 ¹ | 0.23251045771645992 |
| Ranker control (original candidate order) | 0.03207602198859759 (= CBF) | 0.21527531535971536 |
| Latest Buy | 0.06558024052531937 | 0.44013584245180787 |
| Latest Buy or Sell | 0.06426977017007388 | 0.43134073939646894 |
| CBF | 0.03207602198859759 | 0.21527531535971536 |
| Popularity | 0.020800467154009163 | 0.13960045069804808 |

Our score is from the package evaluator (`maria_final/out/avito_official/evaluator_output_official_avito_final_evaluate.txt`).
Paired bootstrap (2,000 resamples): vs Latest buy +0.0037 [+0.0019, +0.0057], 18 users up / 0 down;
vs supplied Encoder +0.0040 [+0.0015, +0.0067] (`paired_vs_supplied_baselines.json`).

## Run command

```bash
git clone https://github.com/dryjins/RecSys-LLMs && (cd RecSys-LLMs && git checkout 97a6d453ef4de83f18ee2587e2e39b72f3663539)
# FAR-Trans CSVs from https://researchdata.gla.ac.uk/1658/ ; users.txt from the AVITO package
python maria_final/final_run.py --course-dir RecSys-LLMs/project --data-dir FAR-Trans \
  --users-file users.txt --cutoff 2021-09-01 --horizon-days 60 --output-dir out/avito_official
python3 avito_final_evaluate.py --data-dir FAR-Trans --predictions out/avito_official/predictions.csv   # from the package folder
```

- Configuration: prefix = own previously bought eligible assets in course Latest-buy order; fill = item-item cosine
  on the binary customer x asset Buy matrix (all customers, before the cutoff), score = similarity weighted by the
  user's buy counts, held assets excluded; ties: score rounded to 1e-12, then ISIN. No hyperparameters, no randomness.
- Dependencies: Python 3.10+ (run with 3.13.18), numpy (2.5.3), scipy (1.18.1). The course starter at RecSys-LLMs
  97a6d45 is byte-identical to `far_trans_starter/starter.py` in the AVITO package.
- Model revision: none (no LLM). Fallback policy: none needed; every user gets ten distinct eligible assets
  (0 fallbacks).
- Timing (2 vCPU, Linux): recommendation generation 0.47 s; item similarity 0.04 s; data loading and Latest-buy
  preparation 9.60 s; end-to-end 10.11 s (`run_meta.json`).
- `predictions.csv`: `maria_final/out/avito_official/predictions.csv`, header `method,user_id,rank,ISIN`,
  10,000 rows, SHA-256 `a50d9c98f41e402fb62e5bda51fcd0bf2175ece7212940dee10d4332c6524672`.

## Supplied baselines (run by us with the package commands)

- Encoder: `hybrid.py --encoder-only` with the bundled rewrites; all six scores equal `reference_metrics/encoder.json`
  to 1e-12 (`maria_final/out/avito_official/supplied_encoder_replay/`).
- Ranker: ¹ predictions published by Team 5 (`alinadmitrakova10/far-trans-llm4rec`, commit `99d1f84`), produced with
  the unchanged package command and the pinned torch 2.11.0 / transformers 4.57.6 (292 fallbacks); re-scored by us
  with the package evaluator and checked against each user's 50 CBF candidates. Our own Colab T4 run of the same
  command stopped at 695/1,000 users when the free GPU quota ran out. Details, paired tests and a resumable notebook:
  `maria_final/out/avito_official/supplied_ranker/`. Ours vs Ranker: +0.0346 [+0.0259, +0.0433].

## Development evidence and ablation

- Development comparisons: `maria_final/compare_dev.py`, commits `76086dd`, `de34465`.
- LLM matched-control ablation (development only): branch `dilara/final-llm-ablation`, commit `68b94ec`.
- Official diagnostics (after the freeze, nothing tuned): `maria_final/official_analysis.py` →
  `repeat_new_and_failure_cases.json`; `maria_final/official_paired.py` → `paired_vs_supplied_baselines.json`.
