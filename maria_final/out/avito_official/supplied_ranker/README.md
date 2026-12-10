# Supplied LLM Ranker on the official AVITO users

**Score used in the paper:** `llmrank` nDCG@10 = **0.034644058199752525** (nonempty 0.23251045771645992),
from the official package evaluator run by us on the Ranker predictions published by Team 5
(repository `alinadmitrakova10/far-trans-llm4rec`, branch `codex/avito-official-runs`, commit `99d1f84`,
file `final/submission/avito_official/ranker_predictions.csv`, SHA-256
`f4140580e0904d60d27ffdf50283b5dbb7f5007955070eef0e1845ea54bf2de6`) -> `evaluator_output_team5_ranker_predictions.txt`.

That run used the package command unchanged: `ranker.py`, Qwen/Qwen3-1.7B revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, 50 CBF candidates, `--on-invalid fallback`, torch 2.11.0,
transformers 4.57.6 (the pinned versions), CPU float32; 292 of 1,000 responses invalid and served by the
fallback (original candidate order). Our checks: all 1,000 lists contain only that user's 50 CBF candidates
(rebuilt with the package code); 304 lists equal the original candidate order (>= 292 fallbacks).

Matched control for the Ranker (original order of the same candidates = CBF top-10): 0.03207602198859759.
Ranker - control = +0.0026 [-0.0012, +0.0063], 14 users up / 6 down; ours - Ranker = +0.0346
[+0.0259, +0.0433], 92 up / 9 down (`paired_vs_supplied_ranker.json`, 2,000 bootstrap resamples).

**Our own run (not completed).** On 10 December we ran the same package command (rebuilt from public sources,
every file SHA-256-identical to the package; `--allow-download`) on a Colab T4 GPU (torch 2.14.1, bf16). It
processed 695 of 1,000 users in 231 minutes (about 20 s per user) before the Colab GPU usage limit ended the
session; the intermediate outputs were lost with the session, so no score is reported from it. A resumable
batched notebook for re-running it is `AVITO_Ranker_resumable.ipynb`; running the batches on our local copy with
a stub model reproduces the package baseline scores exactly (batching does not change per-user outputs).
