# INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection

**Authors:** Chao Chen, Kai Liu, Ze Chen, Yi Gu, Yue Wu, Mingyuan Tao, Zhihang Fu, Jieping Ye · **Venue / Year:** ICLR 2024 · **Link:** [arXiv:2402.03744](https://arxiv.org/abs/2402.03744)
**Theme:** Observability at inference: layer-wise read-outs, internal-state signals and exploiting the bottleneck at inference · **Tags:** `hallucination-detection` `EigenScore` `semantic-consistency` `covariance` `feature-clipping` `unsupervised`

## TL;DR
INSIDE detects hallucinations from the *spread* of internal sentence embeddings across several sampled answers. EigenScore is the (log-)determinant of the covariance of the middle-layer embeddings of $K$ sampled responses: a large spread means semantic inconsistency, which signals likely hallucination. A test-time **feature-clipping** step truncates extreme activations to reduce overconfident, self-consistent hallucinations.

## Why it matters for this store
INSIDE moves consistency-based uncertainty from output-space text (which loses information through decoding) to the **hidden-state space**, where semantic information is denser. It is an unsupervised internal-state signal of the kind this theme focuses on. In IB terms, it measures the entropy of the representation of the *answer* under the model's own sampling distribution. The authors choose a middle layer as the embedding source, consistent with the seed paper's (Voita et al., 2019) picture that the top layers specialise towards token prediction and middle layers hold richer semantic content.

## Problem & setup
Models: LLaMA-7B, LLaMA-13B, OPT-6.7B. Datasets: open-book conversational QA (CoQA, SQuAD) and closed-book QA (TriviaQA, Natural Questions). Metrics: AUROC and Pearson correlation of the hallucination score with correctness (judged by ROUGE-L or sentence-similarity thresholds).

## Method
Sample $K$ responses to a question. For each response $k$, take the hidden state of the last token at a middle layer, $z_k\in\mathbb{R}^d$, forming $Z = [z_1,\dots,z_K]\in\mathbb{R}^{d\times K}$. Compute the regularised covariance in the $K$-dimensional sample space,
$$
\Sigma = Z^\top J_d Z + \alpha I_K,\qquad J_d = I_d - \tfrac{1}{d}\mathbf{1}\mathbf{1}^\top,
$$
and the **EigenScore**
$$
E(Y\mid x,\theta) = \frac{1}{K}\log\det\Sigma = \frac{1}{K}\sum_{k=1}^{K}\log\lambda_k .
$$
The log-determinant is (up to constants) the **differential entropy** of a Gaussian fitted to the embeddings, so EigenScore is a semantic-entropy estimate in embedding space. **Feature clipping:** keep a memory bank of activations at the embedding layer. At test time, clip each neuron's activation to thresholds given by extreme percentiles of that bank, which suppresses rare extreme features that drive overconfident generations, before sampling.

## Key findings
- By AUROC, EigenScore generally outperforms the baselines considered on most model/dataset combinations. These include logit-based uncertainty (perplexity, length-normalised entropy) and output-text consistency measures (e.g. lexical similarity).
- Middle-layer embeddings are better for EigenScore than the final layer (or the first layers). The paper's layer ablations show a mid-depth sweet spot.
- The choice of token embedding (last token vs pooled) is ablated. The main method uses the last token.
- Feature clipping improves detection further, especially for overconfident hallucinations where sampled answers all agree but are wrong.
- Performance increases with $K$ but saturates at a moderate number of samples.

## Information-bottleneck lens
EigenScore estimates $h(Z\mid x)$, the entropy of the answer representation induced by the model's own stochasticity. Low entropy means the model has "compressed" its belief onto one meaning, while high entropy means it is uncertain. Using the middle layer is an implicit statement about *where the semantic bottleneck lives at inference*. Final layers re-encode toward specific surface tokens (where lexical variation inflates spread), while mid layers abstract over paraphrases and keep meaning. Feature clipping addresses **extreme activations** that dominate the representation geometry (cf. Massive Activations). It is a crude inference-time "bottleneck" that limits how much a few dimensions can steer the output.

## Limitations / critiques
- Needs $K$ samples per query, so it is not cheap (contrast Semantic Entropy Probes).
- Correctness labels rely on ROUGE/similarity thresholds, which are noisy for free-form answers.
- The choice of layer and token and the clipping percentiles are tuned heuristics. The Gaussian or entropy interpretation is loose with $K \ll d$.
- Evaluated on short-answer QA. Long-form generation is not addressed.

## Connections
- **Semantic Entropy Probes:** distils sampling-based semantic uncertainty into a single-pass linear probe. INSIDE keeps sampling but moves it to hidden space.
- **The Internal State of an LLM Knows When It's Lying:** also finds that mid layers carry the most truth-relevant signal, but uses supervised labels.
- **Massive Activations in Large Language Models:** gives a mechanism-level rationale for clipping extreme activations.
- **DoLa:** another use of internal states for factuality, intervening on decoding rather than detecting.
- **Seed paper:** mid-layer semantics vs top-layer token specialisation.

## Open questions / ideas
- Is EigenScore's best layer the same layer where $I(h_\ell; \text{answer meaning})$ peaks, and does it move with task (QA vs translation vs summarisation)?
- **Experiment:** on Mistral-7B-Instruct, sample $K=10$ answers for TriviaQA, WMT EN→DE (correctness = COMET above a threshold) and XSum (correctness = factual-consistency classifier). Compute EigenScore at every layer and plot AUROC vs layer per task. In parallel, measure the per-layer covariance spectrum's effective rank for a fixed prompt. Test whether the AUROC-optimal layer coincides with the layer of minimum effective rank (maximal compression) and whether that layer depends on the task.
