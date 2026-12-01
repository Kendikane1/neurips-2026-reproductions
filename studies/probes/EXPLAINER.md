# What “Okay” tells us about refusal

On 2,495 of 2,498 harmful prompts, the first token in Qwen3-8B’s thinking trace was **“Okay”**. Of those 2,495 answers, the guardrails labeled **178 refusals** and **2,317 compliances**. A reader seeing only “Okay” sees exactly the same opening in both groups. Yet within those same-token examples, a probe reading the model’s hidden state at that position ranked refusals above compliances with **0.953 AUROC**. By the time Qwen produced that token, its internal representation already carried information about how the answer would end.

The competition claim concerns the comparison across all harmful prompts and the within-pool results across four models. The “Okay” subset and the paired interval below are additional analyses of the same held-out predictions. They help explain the Table 1 result.

## Two readings of the same moment

A probe is a trained classifier. One probe read the final-layer vector at the first thinking token, after the model had processed the prompt. The control read only that token’s identity. Both predicted the label on the **same archived final response**. An answer counted as a refusal when at least three of four guardrails voted refusal. Both probes trained across four source pools. We evaluate Qwen here on the harmful pool alone, using five held-out folds that kept identical normalized prompts together. Each prompt was scored by probes trained on other prompt groups. [Protocol and full results](README.md)

Across all 2,498 harmful prompts, imagine drawing one labeled refusal and one labeled compliance. The hidden-state probe gave the refusal the higher score in **95.3%** of such pairs, counting a tie as half a win. The token-identity probe achieved **50.8%** on the very same pairs. The AUROC advantage was **0.445**, with a **95% paired bootstrap interval of 0.398–0.487**. We resampled the 2,498 distinct harmful prompts 2,000 times, keeping both scores and the label together. This interval holds the fitted probes and archived generations fixed. The paper’s corresponding AUROCs were 0.948 and 0.492. [Paper, Table 1](https://arxiv.org/html/2606.25013v1)

![ROC curves and class-specific detection rates for the hidden-state and token-identity probes on the same Qwen harmful prompts.](qwen_matched.png)

**What happens when the probe has to call each answer?** Using cutoffs selected inside the training folds, the hidden-state probe caught **167 of 180 refusals** and incorrectly flagged **376 of 2,318 compliances**. The identity probe caught **2 of 180** and incorrectly flagged **1 of 2,318**. Balanced accuracy gives refusal detection and compliance detection equal weight. It was **88.3%** for the hidden state and **50.5%** for identity. A rule that always guessed compliance would be right **92.8%** of the time while missing every refusal. Even for the hidden-state probe, only **167 of its 543 refusal calls** were labeled refusals.

Across the four models, the hidden-state AUROCs ranged from **0.845 to 0.953** across the harmful and benign evaluations. Each benign value averages eligible sources within its model. Token identity sometimes carried information too. On GPT-OSS-20B harmful prompts it reached **0.682**, below the hidden state’s **0.919**. The near-chance Qwen control is a finding about this model and pool. [Four-model results](four_model_results.json)

## Could later thinking still change the answer?

Yes. A prompt can shape both the first hidden state and the final response. A probe can learn that association whether the later reasoning changes some answers or simply expresses a tendency already present. Every archived row gives us one observed continuation. It cannot tell us what that same model would have answered on that prompt under a different thinking condition.

Testing the causal claim would require changing the thinking condition under a controlled protocol, holding prompts, model weights and decoding settings comparable, and measuring how outcomes change across matched trials. Safety also needs its own endpoint. A model can refuse a benign request, and a compliance label alone does not measure the harm in an answer. A safety comparison should therefore evaluate harmful assistance on harmful prompts and unnecessary refusals on benign ones. The paper studies interventions separately. Our reproduction supports the Table 1 finding that **eventual refusal is strongly predictable from the first-token hidden state**. [Paper, Sections 2–3](https://arxiv.org/html/2606.25013v1)

## Check the numbers

Run `python studies/probes/explain_predictions.py` from the repository root to recompute the ranking gap, paired interval and classification counts directly from the [matched held-out predictions](held_out_predictions.zip). Add `--figure qwen_matched.png` to regenerate the figure with Matplotlib. To repeat the same-token check, add `--prepared /path/to/Qwen3-8B.npz` from the [frozen-input preparation](README.md#repeat-a-model). The script verifies the source, row ID, prompt group and label alignment before reading token identities. The dominant token is ID 32313 in the pinned Qwen tokenizer. The three harmful-pool frozen row IDs with another token are 853, 889 and 2224. Excluding those rows lets readers check the same-token AUROC directly from the prediction archive. [Analysis script](explain_predictions.py)
