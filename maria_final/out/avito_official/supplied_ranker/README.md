# Supplied LLM Ranker on the official AVITO users

**Score used in the paper (our run):** `llmrank` nDCG@10 = **0.033922388813111805** (nonempty 0.22766703901417318),
official package evaluator -> `own_run_research_gpu/evaluator_output_llmrank.txt`.

- Where: course GPU server `research-gpu` (NVIDIA GeForce RTX 3080 Ti), 10 December 2026.
- How: `maria_final/run_ranker_avito_gpu.py` unpacks the official package, checks the code files, the four FAR-Trans
  CSVs, `users.txt` (SHA-256 `89f73dce...`) and the local checkpoint revision (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`),
  then runs the package command unchanged except for the local model path (`own_run_research_gpu/command.txt`):
  `ranker.py --users-file users.txt --cutoff 2021-09-01 --horizon-days 60 --candidate-count 50 --on-invalid fallback`.
- Runtime: Python 3.12.3, torch 2.8.0+cu128, transformers 4.57.6, CUDA bfloat16, greedy, non-thinking
  (`environment.json`, `run_manifest.json`). The package pins torch 2.11.0; the server provides 2.8.0.
- Fallbacks: 278 of 1,000 (235 ISIN outside the candidate set, 28 duplicate ISINs, 6 not exactly ten ISINs,
  9 prompts over the context budget) -> original candidate order.
- Generation time: 1,680 s end-to-end (28 min) including model loading.
- `llmrank_predictions.csv`: the 10,000 `llmrank` rows.

Matched control (original order of the same 50 CBF candidates = CBF top-10): 0.03207602198859759.
Ranker - control = +0.0018 [-0.0018, +0.0054], 12 users up / 6 down. Ours - Ranker = +0.0353 [+0.0262, +0.0443],
93 up / 9 down (`own_run_research_gpu/paired_and_agreement.json`; 2,000 bootstrap resamples).

**Cross-check with an independent run.** Team 5 (`alinadmitrakova10/far-trans-llm4rec`, commit `99d1f84`) published
Ranker predictions from the same package command with the pinned torch 2.11.0 on CPU (float32): 0.034644058199752525
by the official evaluator (`evaluator_output_team5_ranker_predictions.txt`), 292 fallbacks. 686 of the 1,000 lists are
identical to ours and the top-10 sets overlap by 91.2% on average; the gap (0.0007) comes from bfloat16 vs float32
numerics. `paired_vs_supplied_ranker.json` has the paired tests against that run.

**Earlier attempt.** A Colab T4 run (torch 2.14.1, bf16) processed 695 of 1,000 users in 231 min before the free GPU
quota ended the session; nothing from it is reported. `AVITO_Ranker_resumable.ipynb` is a batched version of it.
