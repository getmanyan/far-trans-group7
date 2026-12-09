# Dilara — final-project task: LLM asset view on top of Latest Buy + item-kNN

Branch `dilara/final-llm-ablation` (base commit `de34465`). This folder holds my individual
final-project experiment for Group 7 (FAR-Trans). It does **not** modify `maria_final/`,
`maria_hw3/` or anyone else's results, and it never runs the official AVITO evaluation.

## Question

Do LLM-derived asset representations add **extra** value for ranking **new** purchases
(assets a user did not buy before the cutoff) **on top of** the behavioural
**Latest Buy + item-kNN** hybrid?

## Layout

```
dilara_final/
  ABLATION_PROTOCOL.md              pre-registered design (frozen before measuring)
  llm_ablation.py                   A/B/C experiment CLI (development-only)
  test_llm_ablation.py              18 stdlib unit tests (synthetic, no model)
  verification/
    check_reproduction.py           verifies Maria's dev baseline
    reproduction_check.json         machine-readable verification
    REPRODUCTION.md                 baseline reproduction write-up
  out/
    dev_0601_repro/                 fresh reproduction of the reference summary
    dev_0601_ablation/              A/B/C results (predictions, per_user, summary)
```

## Environment

macOS, Python 3.9.6, `numpy 2.0.2`, `scipy 1.13.1`. The course `starter.py` / `encoder.py`
are imported read-only from a course checkout; the LLM is **replayed** from the saved HW2
log (no model download, no GPU).

Paths used below (substitute your own):

```bash
COURSE=/Users/dafaritova/Downloads/RecSys-LLMs-HW2-faritova/project  # far-trans + far-trans-llm
DATA=/Users/dafaritova/Downloads/FAR-Trans                            # public CSVs
GENS=maria_hw3/inputs/hw2_generations.jsonl                          # 767 Qwen3-1.7B paraphrases
```

## Step 1 — reproduce Latest Buy + item-kNN (development window)

```bash
python3 maria_final/compare_dev.py \
  --course-dir "$COURSE" --data-dir "$DATA" --generations "$GENS" \
  --output-dir dilara_final/out/dev_0601_repro

python3 dilara_final/verification/check_reproduction.py \
  --reference maria_final/out/dev_0601/summary.json \
  --repro dilara_final/out/dev_0601_repro \
  --output dilara_final/verification/reproduction_check.json
```

Result: all-user nDCG@10 for `lb+item_knn` = **0.053646245634848336** (exact via
`math.fsum`; a naive `sum` differs by 4e-17). User set (`users_sha256`), cutoff/window,
767 assets, 10,457 training customers, 38,041 pairs, params and tie-breaking all match
`de34465`. See `verification/REPRODUCTION.md` for caveats (stale reference script hash;
`user_knn` neighbour ties not bit-reproducible — irrelevant here).

## Step 2 — matched-control A/B/C ablation

```bash
python3 dilara_final/llm_ablation.py \
  --course-dir "$COURSE" --data-dir "$DATA" --generations "$GENS" \
  --output-dir dilara_final/out/dev_0601_ablation
```

Fixed in every arm: same 767 eligible assets, 10,404 warm users, same Latest-Buy repeat
prefix, same candidate membership, same original metadata, same fill budget, same
all-user nDCG@10 metric and ISIN tie-break.

| Arm | Fill score |
|---|---|
| **A** `lb+item_knn` | `item_sim · uv` (behavioural) |
| **B** `lb+knn+orig` | `z(item_knn) + 1·z(content(original metadata))` |
| **C** `lb+knn+orig+llm` | `z(item_knn) + 1·z(content(combine_views(original, LLM)))` |

`z(·)` is per-query z-score over the fill candidate set; zero-variance components add 0.
C differs from B **only** by adding the frozen LLM paraphrase view.

### Results (`dev_0601_ablation/summary.json`)

| Arm | all-user nDCG@10 | nonempty | new-only | repeat-only | new hits |
|---|---|---|---|---|---|
| A `lb+item_knn` | 0.053646246 | 0.4738 | 0.0668 | 0.6877 | 123 |
| B `lb+knn+orig` | 0.053527614 | 0.4728 | 0.0645 | 0.6877 | 120 |
| C `lb+knn+orig+llm` | 0.053641962 | 0.4738 | 0.0667 | 0.6877 | 127 |

Paired per-user bootstrap (1,000 resamples, seed 42):

| Contrast | Δ nDCG@10 | 95% CI | up / down |
|---|---|---|---|
| **C vs B (primary)** | **+0.000114** | **[−0.000040, +0.000275]** | 21 / 4 |
| C vs A (secondary) | −0.000004 | [−0.000357, +0.000345] | 37 / 48 |
| B vs A (context) | −0.000119 | [−0.000488, +0.000239] | 37 / 51 |

Pre-declared weight sensitivity (`C − B`): +0.000138 at `w=0.5`, +0.000114 at `w=1.0`,
+0.000049 at `w=2.0`. **All 95% CIs include 0.**

Mechanism: C and B give different Top-10 lists for 61.8% of users, but the mean Top-10
overlap is 96.4%; the point estimate is a tiny reshuffle, not a systematic gain. New hits
fall entirely on `warm_5plus` assets (0 on cold/rare), exactly where behavioural item-kNN
is already strong and where only 3 + 4 of all new-purchase pairs occur on cold/rare assets.

## Conclusion (measured, not assumed)

On the development window, the LLM-derived asset view **does not show a statistically
reliable benefit** for ranking new assets on top of Latest Buy + item-kNN:

- primary **C vs B**: Δ = +0.000114, 95% CI [−0.000040, +0.000275] — includes 0;
- **C vs A**: Δ = −0.000004, CI includes 0 — the treatment is statistically
  indistinguishable from the pure behavioural hybrid;
- all CIs include 0 across the pre-declared weight grid.

The honest reading is "no measured benefit"; the small positive C-vs-B point estimate is
not evidence of a gain. This is consistent with the reference
`llm_vs_control_inside_hybrid` (mean +4.97e-05, CI includes 0). No claim of an LLM gain is
made.

## Tests

```bash
python3 -m unittest dilara_final/test_llm_ablation.py -v
```

Covers prefix order/exclusivity, ISIN tie-breaking, zero-variance fusion fallback,
control-independence vs treatment-dependence on the LLM view, the nDCG edge cases, the
official-cutoff guard, and replay-log integrity.

## Scope safeguards

- Development cutoff `2021-06-01` only; the CLI refuses `cutoff >= 2021-09-01` and
  `horizon > 60`, so the official AVITO evaluation cannot be used for tuning here.
- LLM outputs are replayed from the frozen HW2 log (767 assets, 0 invalid); no new calls.
- `w`, metric, candidate set and tie-break were fixed in `ABLATION_PROTOCOL.md` before
  measurement; the sensitivity grid is reported, not used to cherry-pick.
- No files outside `dilara_final/` are changed.
