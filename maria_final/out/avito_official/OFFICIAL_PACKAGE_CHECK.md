# Check against the official AVITO package (FAR_Trans_AVITO_Final.zip)

Done after the official run (d53935d); nothing in the method was changed.

- `users.txt` from the package is byte-identical to the list used in d53935d
  (sha256 `89f73dce48e55e87cc897e741ea64c7cab9bce92fffe1514626fd3494d0a5f62`).
- FAR-Trans source CSVs match `protocol.json` `source_sha256`.
- Official evaluator `avito_final_evaluate.py` on `predictions.csv`:
  nDCG@10 = **0.06925810783509224** (nonempty 0.46481951567176005, 149 / 1000 users)
  -> `evaluator_output_official_avito_final_evaluate.txt` (identical to the course-script value).
- Supplied LLM Encoder, run with the package command (`hybrid.py --encoder-only`, bundled
  Qwen3-1.7B rewrites, revision 70d244cc...): `latest_llm_encoder_fill` = 0.06525523165570854;
  all six scores equal `reference_metrics/encoder.json` to 1e-12 -> `supplied_encoder_replay/`.
  End-to-end wall time of the replay on 2 vCPU: 10.4 s.
- Supplied LLM Ranker: not run here (no GPU and the model weights cannot be downloaded in this
  environment); to be run with the package command on a GPU (Colab T4) and added separately.

| Method (official 1,000 users) | nDCG@10 |
|---|---|
| **Latest buy + item-kNN (ours, final)** | **0.06925810783509224** |
| latest_original_text_fill (matched no-LLM fill) | 0.06569308303093623 |
| Latest Buy | 0.06558024052531937 |
| Supplied LLM Encoder | 0.06525523165570854 |
| Latest Buy or Sell | 0.06426977017007388 |
| CBF | 0.03207602198859759 |
| Popularity | 0.020800467154009163 |
| Supplied LLM Ranker | pending |
