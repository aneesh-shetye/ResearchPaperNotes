# Understanding Learning Dynamics Of Language Models with SVCCA

**Authors:** Naomi Saphra, Adam Lopez · **Venue / Year:** NAACL-HLT 2019 · **Link:** [arXiv:1811.00225](https://arxiv.org/abs/1811.00225)
**Theme:** Observability during training · **Tags:** `learning-dynamics` `SVCCA` `LSTM-LM` `representation-similarity` `POS` `topic`

## TL;DR
Billed by the authors as the first study of how a neural language model's representations develop during training. They use SVCCA to compare an LSTM language model's hidden states, checkpoint by checkpoint, with those of models trained to predict linguistic tags. Part-of-speech information settles early and topic or semantic information later. Recurrent layers become more like a tagger's over training, while the embedding layer becomes less like one.

## Why it matters for this store
Voita et al. (2019, arXiv:1909.01380) compare *trained* models with different objectives. They show that the objective (MT, LM, MLM) decides what each layer keeps and what it discards. Saphra & Lopez add the missing *time* axis: within one LM objective, they ask *when* each kind of information becomes linearly correlated with the representation. Both papers compare representations with a symmetric, label-free similarity measure (Voita uses MI estimates and PWCCA/CCA-style similarities; Saphra uses SVCCA), so their findings can be compared directly. Together they suggest a two-axis picture: (objective × layer) at the end of training, and (time × layer) during training.

## Problem & setup
- **Models:** LSTM language models (word-level), plus auxiliary LSTM *taggers* trained on the same text to predict linguistic labels. The labels are POS tags, semantic tags and a topic signal.
- **Observability:** Checkpoints saved throughout LM training. At each checkpoint, the LM's activations for each layer (embedding, recurrent) are compared with the taggers' activations on the same tokens.
- **Questions:** In which order do syntactic and semantic signals emerge? Do different layers move towards or away from linguistic structure over training?

## Method
SVCCA (Raghu et al., 2017) compares two activation matrices $X\in\mathbb{R}^{n\times d_1}$, $Y\in\mathbb{R}^{n\times d_2}$ computed over the same $n$ tokens:
1. **SVD step:** Keep the top singular directions of each matrix (enough to explain most of the variance), which removes low-variance noise directions: $X' = XU_k$, $Y' = YV_{k'}$.
2. **CCA step:** Find pairs of directions with maximal correlation,
$$\rho_i = \max_{a_i,b_i}\frac{a_i^\top \Sigma_{X'Y'} b_i}{\sqrt{a_i^\top\Sigma_{X'X'}a_i}\sqrt{b_i^\top\Sigma_{Y'Y'}b_i}},$$
with each pair constrained to be uncorrelated with the earlier ones.
3. **Score:** The mean canonical correlation $\bar\rho = \frac{1}{m}\sum_i \rho_i$.

The paper uses two time-resolved comparisons:
- **LM vs. tagger similarity over time:** how much of the tag-predictive subspace the LM's layer contains at step $t$.
- **LM at step $t$ vs. LM at the final step:** how settled each layer's representation is.

The key difference from a diagnostic classifier is that SVCCA is *not* trained to extract a label. It measures how much the two representations' main subspaces overlap, which makes it less sensitive to the "probe learns the task" criticism.

## Key findings
- POS information **stabilizes earlier** than topic or semantic information. The LM appears to learn local syntactic structure before broad semantic or topical structure.
- **Recurrent layers grow more similar** to the taggers' recurrent layers as training goes on.
- **Embedding layers grow *less* similar** to the taggers over training. Lexical embeddings seem to keep information that is useful to the LM but not tag-shaped.
- The authors suggest that this ordering could guide curriculum or multitask schemes that add linguistic supervision at the right time.

## Information-bottleneck lens
- **Where is the bottleneck?** The recurrent state, which must summarise the prefix for next-word prediction.
- **Fitting → compression?** The paper does not estimate $I(X;T)$ or $I(T;Y)$, so no explicit IB trajectory is measured. Qualitatively, it shows *ordered fitting*: the recurrent state first fits low-level syntactic predictors (POS), then wider-context topic information. The embedding layer drifting *away* from tag subspaces fits the seed paper's claim that the LM objective keeps token-identity and future-predictive information rather than linguistic categories.
- **Metric used during training:** SVCCA similarity (to auxiliary taggers and to the final model) at every checkpoint. This is a cheap, label-free observability signal.

## Limitations / critiques
- Small LSTM LMs. Whether the ordering holds for transformer LLMs is not tested here, although later work on transformers (Liu et al., 2021; Chiang et al., 2020) points the same way.
- SVCCA is not invariant to every transformation that matters, and later work prefers PWCCA or CKA (Kornblith et al., 2019).
- The tagger comparison measures overlap with *another network's* representation of a tag, not the information content about the tag itself.
- No causal interventions.

## Connections
- **Seed (Voita et al., 2019):** The same family of representation-similarity tools. Voita looks across objectives; Saphra looks across time.
- **Probing Across Time (Liu et al., 2021)** and **Pretrained LM Embryology (Chiang et al., 2020):** transformer-era replications of "syntax early, semantics and knowledge later" using probes.
- **Sudden Drops in the Loss (Chen et al., 2024)**, also with Saphra: a sharper, mechanistic version, where syntactic attention structure appears abruptly.
- **Layer by Layer (Skean et al., 2025):** information-theoretic layer metrics across Pythia checkpoints.

## Open questions / ideas
- Does POS-before-topic ordering hold in multi-billion-parameter transformers trained on web data, or does scale squeeze the gap?
- **Experiment (Pythia):** For Pythia-160M/410M/1.4B, take the log-spaced early checkpoints (steps 1…512) plus every ~10k steps. At every layer, compute PWCCA/CKA similarity to (i) the final checkpoint and (ii) small taggers trained on frozen final-checkpoint features for UPOS, semantic tags and document topic. Plot "settling time" (first step at which similarity to the final checkpoint exceeds 0.9) against layer depth and model size. Check whether settling goes bottom-up, as Voita's layer-wise picture predicts, and whether POS settles before topic at every scale.
