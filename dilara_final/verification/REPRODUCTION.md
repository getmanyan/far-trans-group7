# Reproduction check — Latest Buy + item-kNN (development window)

Phase 1 deliverable for branch `dilara/final-llm-ablation` (base commit `de34465`).
This file only verifies Maria's development comparison; it changes none of her code,
results or the official AVITO evaluation.

## What is reproduced

The `latest_buy` and `lb+item_knn` rankings from
`maria_final/out/dev_0601/summary.json`, on Maria's development protocol:

| Item | Value |
|---|---|
| Cutoff | `2021-06-01` |
| Evaluation window | `2021-06-01` → `2021-07-01` (30 days) |
| Cohort | all warm users (`select_users(..., 'warm', 0, None)`) |
| Users | 10,404 (`users_sha256 = d469fd3e…5038ab`) |
| Eligible assets | 767 |
| Training customers / pairs | 10,457 / 38,041 |
| Metric | binary nDCG@10, unrounded mean over all users, empty truth = 0 |
| Tie-break | ascending ISIN after rounding scores to 12 decimals |

## Exact command

```bash
python3 maria_final/compare_dev.py \
  --course-dir /Users/dafaritova/Downloads/RecSys-LLMs-HW2-faritova/project \
  --data-dir  /Users/dafaritova/Downloads/FAR-Trans \
  --generations maria_hw3/inputs/hw2_generations.jsonl \
  --output-dir dilara_final/out/dev_0601_repro
```

Environment: macOS, Python 3.9.6, numpy 2.0.2, scipy 1.13.1.
Reference summary was produced on Linux/Python 3.13.18; per-user nDCG values are
identical, so the published means are reproduced exactly with `math.fsum`.

## Result

| Method | Reference `ndcg_all` | Reproduced (`math.fsum`) | Match |
|---|---|---|---|
| `latest_buy` | 0.05263282198045577 | 0.05263282198045577 | exact |
| `lb+item_knn` | **0.053646245634848336** | **0.053646245634848336** | exact |
| `lb+original_text_cbf` | 0.0519383408259465 | 0.0519383408259465 | exact |
| `lb+llmrec_encoder` | 0.051988033242869686 | 0.051988033242869686 | exact |
| `llm_vs_control_inside_hybrid` | +4.969241692e-05 (CI −1.16e-04…+2.28e-04) | identical | exact |

The expected all-user `nDCG@10 = 0.053646245634848336` for Latest Buy + item-kNN is
reproduced bit-for-bit. A naive Python `sum(...)` differs from the published value by
`4.2e-17` (one ulp); `math.fsum` removes that accumulation-order noise.

## User set, configuration and tie-breaking

- `users_sha256` is identical to the reference manifest.
- `cutoff`, `end_exclusive`, `horizon_days`, `users`, `eligible_assets`,
  `training_customers`, `training_pairs`, `params` (k_users=50, PPR restart=0.5,
  ALS 32/0.1/10.0/12/seed 42) and `llm_invalid_outputs=0` all match.
- Tie-breaking is the committed `de34465` behaviour:
  `np.lexsort((ISIN, -round(score, 12)))` → higher score first, ascending ISIN on ties;
  the Latest-Buy prefix is ordered by `(-date.toordinal(), ISIN)`.

## Caveats found during verification

1. **Stale script hash.** The committed `summary.json` records
   `script_sha256 = 569cd623…` but the committed `maria_final/compare_dev.py` hashes to
   `0a42e2f5…`; the manifest was produced by an earlier script revision. Per-user scores
   still reproduce with the committed script, so the numbers are valid, but the manifest
   hash is not trustworthy as a commit fingerprint.
2. **`user_knn` / `lb+user_knn` are not bit-reproducible.** They pick 50 neighbours with
   `np.argpartition` over many tied zero similarities; the choice is not ISIN-stable and
   varies across numpy/BLAS builds (`lb+user_knn` differs by ≈2.1e-04). They are not used
   as reproduction targets and are irrelevant to this ablation.
3. **Development only.** No official AVITO evaluation (`2021-09-01`, 1,000 users) was run
   or inspected during this phase.

## Artifacts

- `dilara_final/out/dev_0601_repro/predictions.csv` — per-user Top-10 for all 16 methods
  (`sha256 f6fb4cf8…`), including `lb+item_knn` and the LLM arm.
- `dilara_final/out/dev_0601_repro/per_user.json` — per-user nDCG records.
- `dilara_final/out/dev_0601_repro/summary.json` — fresh run summary.
- `dilara_final/verification/reproduction_check.json` — machine-readable check output.
