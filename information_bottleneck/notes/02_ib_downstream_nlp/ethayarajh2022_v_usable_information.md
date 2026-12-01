# Understanding Dataset Difficulty with $\mathcal{V}$-Usable Information

**Authors:** Kawin Ethayarajh, Yejin Choi, Swabha Swayamdipta · **Venue / Year:** ICML 2022 (Outstanding Paper) · **Link:** [arXiv:2110.08420](https://arxiv.org/abs/2110.08420)
**Theme:** Task-dependent bottlenecks in (pre-LLM) Transformers · **Tags:** `V-information` `usable-information` `PVI` `dataset-difficulty` `annotation-artifacts`

## TL;DR
The paper defines dataset difficulty as the *lack* of $\mathcal V$-usable information: how much information about $Y$ a model family $\mathcal V$ can actually extract from $X$. It introduces **pointwise $\mathcal V$-information (PVI)** to measure the difficulty of individual examples. This allows datasets to be compared for a fixed model, finds mislabeled and hard instances, and, by applying input transformations, reveals annotation artifacts in standard NLP benchmarks.

## Why it matters for this store
Shannon MI cannot describe a "task-dependent bottleneck" in deterministic networks, because invertible processing preserves it (see Pimentel et al.). $\mathcal V$-information (Xu et al., 2020) makes **information relative to a computationally bounded reader**. Processing can *create* usable information, and that is exactly what layers of a Transformer do for a downstream task. This gives a principled way to say that a layer, or a pretraining objective as in the seed paper, has made a task easier, and it relates closely to MDL probing.

## Problem & setup
- **Model families:** mainly fine-tuned pretrained Transformers (e.g., BERT-base; also others such as GPT-2, DistilBERT and BART in comparisons).
- **Datasets:** NLI (SNLI, MultiNLI), CoLA, and other common classification benchmarks.
- **Questions:** how hard is a dataset or instance *for a given model family*? What makes it hard? Are there artifacts?

## Method
For a predictive family $\mathcal V$ (models $f$ that map an input, or the null input $\varnothing$, to a distribution over $Y$):
$$H_{\mathcal V}(Y) = \inf_{f\in\mathcal V}\mathbb E\big[-\log_2 f[\varnothing](Y)\big], \qquad H_{\mathcal V}(Y\mid X) = \inf_{f\in\mathcal V}\mathbb E\big[-\log_2 f[X](Y)\big],$$
$$I_{\mathcal V}(X\to Y) = H_{\mathcal V}(Y) - H_{\mathcal V}(Y\mid X).$$
**Pointwise $\mathcal V$-information** for an instance $(x,y)$, with $g'$ fine-tuned on $(x,y)$ pairs and $g$ fine-tuned on (null input, $y$):
$$\mathrm{PVI}(x\to y) = -\log_2 g[\varnothing](y) + \log_2 g'[x](y),$$
whose average over held-out data estimates $I_{\mathcal V}(X\to Y)$.
**Input transformations** $\tau(x)$, such as hypothesis-only input, shuffled words or keeping only certain tokens, give $I_{\mathcal V}(\tau(X)\to Y)$. Comparing these shows which attributes carry usable information, and so where the artifacts are.

## Key findings
- For BERT-base, SNLI contains more usable information than MultiNLI and CoLA, so SNLI is easier. This matches intuitions that MultiNLI and CoLA are harder.
- PVI estimates are highly correlated across models, seeds and training time on datasets with more usable information (e.g., SNLI).
- Low or negative PVI flags mislabeled or very hard examples.
- Transformations find annotation artifacts. For example, substantial usable information remains in NLI hypotheses alone.
- $\mathcal V$-information, unlike Shannon MI, can increase with computation, which allows comparisons across datasets for a fixed model and across models for a fixed dataset.

## Information-bottleneck lens
- **Bottleneck = reader capacity.** What matters for a downstream task is not whether $Y$ is in $X$ (or in layer $T_\ell$), but whether a model family $\mathcal V$ can *use* it. Replacing $X$ with $T_\ell$ gives a layerwise **usable-information profile** per task, a $\mathcal V$-version of the seed paper's MI curves.
- **Downstream dependence:** $I_{\mathcal V}$ is defined per $(X,Y)$ pair. The same representation can carry high usable information for one task and almost none for another.
- PVI is computed from fine-tuned models, so it reflects *training* (which instances become predictable) and gives *inference*-time per-example scores.
- PVI estimation is, in spirit, close to online MDL codelength. Both measure how much a bounded learner reduces label surprisal.

## Limitations / critiques
- Estimates depend on the fine-tuning recipe and finite data. The infimum over $\mathcal V$ is approximated by a single training run.
- The null-input model $g$ captures only the label prior, so subtler baselines require further transformations.
- Applied to classification, not to generation or open-ended LLM tasks.

## Connections
- **Seed (Voita et al., 2019):** suggests recomputing seed-style layerwise curves with usable information instead of clustering-based MI.
- **Information-Theoretic Probing for Linguistic Structure:** $\mathcal V$-information answers its DPI objection, since usable information can grow with processing.
- **Information-Theoretic Probing with MDL:** a closely related "ease of extraction" measure from the probing side.
- **Designing and Interpreting Probes with Control Tasks:** the probe family is $\mathcal V$, and control tasks test whether $\mathcal V$ is too large.
- **Variational Information Bottleneck for Effective Low-Resource Fine-Tuning / InfoBERT:** PVI can identify the artifact-heavy instances these regularizers aim to discount.
- **How Contextual are Contextualized Word Representations? (same first author):** geometry such as anisotropy affects usable information even when Shannon information is unchanged.

## Open questions / ideas
- Layerwise $\mathcal V$-information for many tasks, across pretraining checkpoints of LM, MLM and MT models, as a direct $\mathcal V$-analogue of the seed paper.
- PVI for generative LLM tasks, using sequence log-likelihood with null or ablated prompts, to monitor which training examples become usable during SFT.
- Formal relation between average online-MDL codelength and $I_{\mathcal V}$ for the same probe family.
