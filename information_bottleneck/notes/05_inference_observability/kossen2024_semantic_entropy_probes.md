# Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs

**Authors:** Jannik Kossen, Jiatong Han, Muhammed Razzak, Lisa Schut, Shreshth Malik, Yarin Gal · **Venue / Year:** arXiv preprint 2024 (also ICML 2024 Workshop on Foundation Models in the Wild) · **Link:** [arXiv:2406.15927](https://arxiv.org/abs/2406.15927)
**Theme:** Observability at inference: layer-wise read-outs, internal-state signals and exploiting the bottleneck at inference · **Tags:** `semantic-entropy` `linear-probe` `uncertainty` `hallucination-detection` `single-pass` `OOD-generalisation`

## TL;DR
Semantic entropy (SE) is a strong but expensive hallucination detector: it needs 5–10 sampled generations clustered by meaning. Semantic Entropy Probes (SEPs) are linear probes on a *single* forward pass's hidden states, trained to predict (binarised) SE. They capture much of SE's detection power at almost no inference cost, and they generalise out of distribution better than probes trained directly on correctness labels.

## Why it matters for this store
SEPs show that a model's **semantic uncertainty is linearly decodable from its hidden states, often before it generates anything**. That is strong evidence that internal states already encode "how many meanings am I spread over", a quantity defined on the output distribution. For this store it is an internal-state signal with a clean information-theoretic target (an entropy). It makes it possible to ask *at which layer and position* the model's own uncertainty becomes linearly available, in the spirit of Voita et al.'s (2019) layer-wise MI curves.

## Problem & setup
Models: Llama-2-7B and 70B, Mistral-7B and Phi-3-mini. Datasets: short-form QA (TriviaQA, SQuAD, BioASQ, NQ-Open), plus a long-form setting. Two read-out positions: **TBG** (the token before generation, i.e. the last prompt token) and **SLT** (the second-last token of the generated answer). Probes are trained for each layer.

## Method
For a prompt $x$, sample $N$ answers $s^{(n)}\sim p(\cdot\mid x)$ and cluster them into meaning classes $c$ by bidirectional entailment. Semantic entropy is
$$
\mathrm{SE}(x) = -\sum_{c} p(c\mid x)\log p(c\mid x),\qquad p(c\mid x) = \sum_{s\in c} p(s\mid x),
$$
(in practice estimated from cluster frequencies or sequence likelihoods). SE is binarised into high/low with a threshold $\gamma^\star$ chosen to best split the scores into two groups (minimising within-group squared error). A logistic-regression probe is then fit on the hidden state $h_\ell$ at TBG or SLT:
$$
\hat p(\text{high SE}\mid h_\ell) = \sigma(w^\top h_\ell + b).
$$
At test time only one forward pass (or only the prompt pass, for TBG) is needed. Baselines: accuracy probes (trained on correctness labels), naive entropy, log-likelihood, full sampling-based SE and *p(True)*.

## Key findings
- SE is linearly predictable from hidden states. Probe AUROC for predicting binarised SE rises through the network and is high in middle-to-late layers.
- **TBG probes work**: uncertainty about the *answer* can be read off the last prompt token before any answer token is generated. SLT probes are generally somewhat stronger.
- For hallucination detection (predicting incorrectness), SEPs approach but do not fully match the roughly 10× costlier sampling-based SE (as the paper's Figure 1 notes for Llama-2-7B).
- SEPs **generalise better OOD** (trained on one QA dataset, tested on another) than accuracy probes, even though accuracy probes do better in distribution. The authors argue that SE is a more model-intrinsic target than dataset-specific correctness labels.
- Training SEPs needs no ground-truth correctness labels, only unlabelled prompts plus sampling.

## Information-bottleneck lens
SEPs give a lower bound on $I(h_\ell; U)$ where $U$ is the model's own semantic uncertainty about its output. The TBG result means that the prompt's last-token representation already summarises the *entropy of the output distribution* at the level of meaning. The network effectively computes a sufficient statistic for "how peaked will my answer be" mid-way through the prompt pass. The layer profile (low early, high in mid-to-late layers) suggests that uncertainty is a computed, abstract feature, routed into the residual stream at depth, much as Voita et al. found that output-related information grows with depth under the LM objective. Task dependence: better OOD generalisation suggests that the uncertainty representation is more *task-invariant* than correctness-related features, which are entangled with dataset-specific content.

## Limitations / critiques
- Binarising SE throws away graded information, and the threshold choice matters.
- SE itself is the target, so SEPs inherit its failure modes (e.g. confidently consistent wrong answers have low SE).
- Linear probes give only a lower bound on the information present. Layer and position selection uses validation data.
- Mostly short-form QA. Long-form results are more limited.

## Connections
- **INSIDE:** also turns semantic consistency into an internal-state signal, but still samples $K$ answers. SEPs remove sampling.
- **The Internal State of an LLM Knows When It's Lying:** a supervised truth probe. SEPs replace truth labels with an unsupervised entropy target and generalise better.
- **Confident Adaptive Language Modeling:** another cheap internal confidence signal, used for compute allocation rather than abstention.
- **Eliciting Latent Predictions… Tuned Lens:** layer-wise read-out of the next-token distribution. SEPs read a *meaning-level* distributional property.
- **Seed paper:** layer-wise growth of output-related information.

## Open questions / ideas
- Does the depth at which SE becomes decodable at TBG track the depth at which the answer itself becomes decodable (via tuned lens or Patchscopes)?
- **Experiment:** on Llama-3-8B-Instruct, compute SE ($N=10$) for 5k TriviaQA, 2k WMT EN→DE and 2k GSM8K prompts. Per layer at TBG, fit (i) an SEP, and (ii) a tuned-lens/Patchscope read-out of the eventual first answer token. Plot, per task, the layer where SEP AUROC reaches 90% of its maximum against the layer where the answer token reaches top-1. If uncertainty becomes available *before* the answer, the model computes "do I know?" ahead of "what is it?". Test whether this ordering holds across tasks.
