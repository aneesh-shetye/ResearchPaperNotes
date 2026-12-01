# How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings

**Authors:** Kawin Ethayarajh · **Venue / Year:** EMNLP-IJCNLP 2019 · **Link:** [arXiv:1909.00512](https://arxiv.org/abs/1909.00512)
**Theme:** Task-dependent bottlenecks in (pre-LLM) Transformers · **Tags:** `geometry` `anisotropy` `contextuality` `layerwise-analysis` `GPT-2` `BERT` `ELMo`

## TL;DR
The paper measures how context-specific each layer's token representations are in ELMo, BERT and GPT-2, using three cosine-similarity statistics corrected for anisotropy. Representations occupy a narrow cone in every layer, which is extreme in GPT-2's last layer. Upper layers are much more context-specific. On average, a single static vector explains only a small share of the variance in a word's contextualized representations.

## Why it matters for this store
The seed paper uses mutual information to show that, with depth, an LM's token representations lose information about the *identity of the current token* and gain information about the *future*, while MLM first loses and then recovers token identity. Ethayarajh measures the same phenomenon *geometrically*. Falling self-similarity of a word type across contexts in upper layers is the geometric sign of lower $I(\text{token identity}; T_\ell)$. The model comparison (bidirectional LSTM LM, MLM, causal LM) matches the seed paper's focus on the training objective.

## Problem & setup
- **Models:** ELMo (original), BERT-base-cased and GPT-2 small. All layers are examined.
- **Data:** words that occur in many contexts, drawn from several SemEval STS datasets.
- **Question:** are contextualized representations actually context-specific, and how does this change with depth and objective?

## Method
For word $w$ occurring in sentences $s_1..s_n$ at indices $i_1..i_n$, with $f_\ell(s,i)$ the layer-$\ell$ representation:

**Self-similarity:**
$$\mathrm{SelfSim}_\ell(w) = \frac{1}{n^2-n}\sum_{j}\sum_{k\neq j}\cos\big(f_\ell(s_j,i_j), f_\ell(s_k,i_k)\big)$$
**Intra-sentence similarity:** the average cosine between each token in a sentence and the sentence's mean vector.
**Maximum explainable variance (MEV):** for the occurrence matrix $[f_\ell(s_1,i_1),\dots,f_\ell(s_n,i_n)]$ with singular values $\sigma_1\ge\sigma_2\ge\dots$,
$$\mathrm{MEV}_\ell(w) = \frac{\sigma_1^2}{\sum_i \sigma_i^2},$$
the largest share of variance a single static embedding could explain.

**Anisotropy baseline:** the expected cosine between representations of *random* words at the same layer. All measures are reported after subtracting this baseline, since in a highly anisotropic space even unrelated words have high cosine similarity.

## Key findings
- Representations are anisotropic in all non-input layers of all three models. GPT-2's last layer is extreme: random word pairs have nearly perfect cosine similarity.
- Anisotropy-adjusted self-similarity falls with depth, so upper layers are more context-specific.
- In ELMo, words in the same sentence become more similar in upper layers. In GPT-2, words in the same sentence are not much more similar than random words. The models contextualize in different ways.
- Stopwords are among the most context-specific words.
- On average, a static embedding explains only about 5% of the variance in a word's contextualized representations.
- Static embeddings built from the first principal component of a word's contextualized representations, taken from lower layers, outperform GloVe and FastText on many word-vector benchmarks.

## Information-bottleneck lens
- The **bottleneck is about token identity**. With depth, the representation is pushed away from a type-level code toward context-specific codes, which is compression of $X_{\text{token}}$ in the seed paper's sense.
- The **objective sets the geometry**. GPT-2's causal LM collapses the last layer into a narrow cone that serves next-token prediction. That is consistent with the seed paper's claim that the LM objective discards current-token information near the output in favour of the prediction target.
- Measurement is at **inference** only, with no downstream supervision. The "task" is implicit in the pretraining objective.

## Limitations / critiques
- Cosine similarity is not mutual information. High anisotropy can come from a few rogue dimensions, which later work showed dominate cosine statistics, so geometric conclusions may not transfer to information content.
- The paper does not link contextuality to downstream-task performance directly. Its static-embedding benchmarks are only an indirect check.
- It uses small, early models only.

## Connections
- **Seed (Voita et al., 2019):** a geometric counterpart to its MI-based analysis of token identity across layers.
- **BERT Rediscovers the Classical NLP Pipeline:** semantic tasks peak in upper layers, the same layers that are most context-specific.
- **Information-Theoretic Probing for Linguistic Structure:** formalizes "contextual vs. type-level" information as a gain over a type-level control.
- **Understanding Dataset Difficulty with V-Usable Information:** geometry affects *usable* information even when Shannon information is unchanged.

## Open questions / ideas
- Correlate per-layer anisotropy with MI to the input token (seed paper's estimator) across *training checkpoints*. Is anisotropy a training-time sign that the bottleneck is forming?
- Does fine-tuning on a downstream task increase or reduce last-layer anisotropy, and does that depend on the task?
- Recheck with rogue-dimension-robust similarity measures (for example, standardized or rank-based cosine).
