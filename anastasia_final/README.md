# anastasia_final: independent checks of the official AVITO result

- `evaluator_output.txt`: output of the package evaluator `avito_final_evaluate.py` on the submitted `predictions.csv` (SHA-256 `a50d9c98f41e...`). Unrounded nDCG@10 = 0.06925810783509224; 149 users with purchases, nonempty mean 0.46481951567176005.
- `verify_paper_stats.py`: recomputes, from the raw FAR-Trans data and the course starter, Latest buy, the paired comparison with Latest buy (18 up / 0 down, seed-42 bootstrap CI), repeat/new purchase counts, the 92 clients with ten or more held assets, the free-slot failure case and the Latest-buy prefix property.
- `verify_paper_stats_output.txt`: its output.

Run (Python 3.10+, standard library only):

```bash
python3 verify_paper_stats.py --data-dir /path/to/FAR-Trans \
  --package-dir /path/to/FAR_Trans_AVITO_Final --predictions /path/to/predictions.csv
```
