# Pre-registered protocol — does an LLM-derived asset representation help on top of Latest Buy + item-kNN?

Branch: `dilara/final-llm-ablation`, base commit `de34465`.
Author: Dilara Faritova (Group 7, individual final-project task).
Status: frozen **before** any measurement of the LLM treatment.

This experiment is **development-only**. It never runs or reads the official AVITO
evaluation (`cutoff 2021-09-01`, horizon 60, 1,000 users). No parameter is chosen on
official scores.

## Question

Do LLM-derived asset representations add *extra* value for ranking **new** purchases
(assets the user has not bought before the cutoff) when placed on top of the strong
behavioral hybrid **Latest Buy + item-kNN**?

## Fixed protocol (identical in every arm)

Everything below is held constant so that only the use of the LLM representation differs:

- Data: public FAR-Trans CSVs, cutoff `2021-06-01`, evaluation window
  `[2021-06-01, 2021-07-01)` (30 days), repeats counted, exact duplicates and negative
  transaction IDs excluded by the course `starter.load_data`.
- Cohort: **all warm users** `starter.select_users(profiles, history, 'warm', 0, None)`
  (10,404 users; `users_sha256 = d469fd3e…5038ab`).
- Eligible universe: 767 assets with as-of metadata and a positive close before cutoff.
- Training signal: binary customer×asset Buy matrix over **all** customers with pre-cutoff
  Buys (10,457 customers, 38,041 pairs), identical to `maria_final/compare_dev.py`.
- Repeat prefix: for each user, their own distinct bought assets in **Latest-Buy order**
  (the `latest_buy` ranking filtered to owned assets), exactly as `lb+item_knn`.
- Candidate membership: all 767 eligible assets minus the repeat prefix (exclusive).
- Fill budget: `10 − |prefix|` slots.
- Original information: the same as-of metadata (`encoder.source_text`) is available in
  every arm. The LLM view is only *added* in the treatment; it never replaces the source.
- Metric: binary nDCG@10, **unrounded mean over all 10,404 users**, empty truth = 0.
  Diagnostics: nonempty mean, new-only nDCG@10 on users with new purchases, repeat-only
  nDCG@10, new/repeat hit counts, and new hits by asset pre-cutoff-popularity bucket.
- Tie-break: ascending ISIN after rounding scores to 12 decimals (`np.lexsort`).

## Arms

| Arm | Method name | Fill score |
|---|---|---|
| **A** behavioral | `lb+item_knn` | `item_sim · uv` (item-item cosine on the binary buy matrix, weighted by user buy counts) |
| **B** matched no-LLM control | `lb+knn+orig` | `standardize(item_knn) + w · standardize(content(original metadata))` |
| **C** LLM treatment | `lb+knn+orig+llm` | `standardize(item_knn) + w · standardize(content(combine_views(original, LLM paraphrase)))` |

- `content(·)` is count-weighted history cosine (`encoder.history_scores`).
- `combine_views` is the course Encoder rule: L2-normalise original and generated views
  separately, concatenate with `original:`/`generated:` namespaces, L2-normalise again.
- LLM text is produced by **replaying** the frozen HW2 Qwen3-1.7B paraphrases
  (`maria_hw3/inputs/hw2_generations.jsonl`, 767 assets, 0 invalid). No new generation.

## Fusion (fixed in advance, not tuned)

- Standardise each score component across the per-user fill candidate set:
  `z = (x − mean) / std`; if `std == 0` the component contributes 0.
- Primary fusion weight `w = 1.0` (equal weight after standardisation).
- A pre-declared sensitivity grid `w ∈ {0.5, 1.0, 2.0}` is reported for transparency but is
  **not** used to select the claimed result.
- Arm A uses the raw item-kNN ordering (no standardisation) so it exactly reproduces the
  reference `lb+item_knn`.

## Hypotheses

- **Primary H1 (matched control):** C ≠ B on all-user nDCG@10. Because B and C share the
  prefix, candidates, original metadata, fusion weight and metric, any difference isolates
  the LLM paraphrase representation.
- **Secondary H2:** C ≠ A on all-user nDCG@10 (content plus behaviour vs behaviour only).
- **Exploratory:** C vs B on new-only nDCG@10 and on new hits for cold/rare assets, where
  behavioural item-kNN is weakest.

Paired per-user bootstrap, 1,000 resamples, seed 42 (same scheme as the reference). Report
mean Δ, 95% CI (2.5/97.5 percentiles), and up/down user counts. A result is called a
benefit only if the relevant 95% CI excludes 0 in the favourable direction; otherwise the
honest conclusion is "no measured benefit".

## Non-goals / safeguards

- No official AVITO scoring; the CLI refuses a cutoff ≥ `2021-09-01`.
- No tuning of `w`, the metric, the candidate set or tie-break after seeing results.
- No edits to `maria_final/` or `maria_hw3/`; all new code lives under `dilara_final/`.
- No claim of an LLM gain is made before the C-vs-B measurement is computed and reported.
