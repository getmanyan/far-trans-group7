# AVITO Final Project Feedback - MLegends

Feedback on the reviewed draft or repository evidence, not a grade or defence decision.

**C1 - Attribute the gain to the tested behavioural fill.** On development data, item-kNN, association rules and PageRank give modest gains over Latest Buy, while the tested text fills do not. Choose the behavioural fill on development evidence before the AVITO run. To claim an LLM exploration effect, hold the repeat prefix and candidates fixed and compare against a same-information non-LLM fill. The July LLM variant was not run.

**C2 - Separate verified and unreproduced numbers.** Link the exact configuration and outputs based on the readable development commit `de34465`. Report the tie rule responsible for the 0.0425 vs 0.0426 difference. Exclude the unreproduced user-kNN results from selection; either reproduce them from a pinned implementation or clearly label them as unreproduced.

## Final submission

Freeze your method on development data. Use the official AVITO 1,000-user package, report all-user nDCG@10 as primary, and label development and FKN scores separately. Report the four classical baselines and **both supplied LLM references: Encoder and Ranker**. The only performance target is to beat the supplied LLM Encoder on unrounded all-user nDCG@10. You do not need to beat the Ranker, Latest Buy, or Latest Buy or Sell. If your method falls short of the Encoder, report the shortfall. Also include the matched control for your claim. Link the exact commit, settings, submitted CSV and evaluator output. In Credit, link evidence of each member's completed contribution.
