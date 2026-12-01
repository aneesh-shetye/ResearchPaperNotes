# Compression Represents Intelligence Linearly

**Authors:** Yuzhen Huang, Jinghan Zhang, Zifei Shan, Junxian He · **Venue / Year:** COLM 2024 (arXiv Apr 2024) · **Link:** [arXiv:2404.09937](https://arxiv.org/abs/2404.09937)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `compression` `bits-per-character` `evaluation` `scaling` `benchmarks`

## TL;DR
Treating LLMs as lossless compressors, the authors measure compression efficiency as **bits per character (BPC)** on fresh external raw corpora and compare it with average benchmark scores. Across **31 public LLMs** (different organisations, sizes, training recipes) and **12 benchmarks** in three areas — knowledge & commonsense, coding, and mathematical reasoning — downstream ability is **almost linearly** related to compression efficiency, with a **Pearson correlation around −0.95** (lower BPC ↔ higher score), when compression is measured on a corpus matched to the ability area.

## Why it matters for this store
It turns the output-level compression view (Delétang et al., 2023) into a **cheap, label-free observability metric**: compression on a domain corpus predicts downstream ability in that domain. For our IB perspective it raises the question of how much of downstream capability is captured by *end-to-end* predictive compression versus *internal* task-specific bottlenecks — the layer-wise questions raised by the seed paper (Voita et al., 2019, arXiv:1909.01380).

## Problem & setup
- Models: 31 public base LLMs (various families, ~1B to tens of billions of parameters) with different tokenisers and context windows.
- Benchmarks (12) grouped into **knowledge & commonsense**, **coding**, **math reasoning**; intelligence proxy = average score per area.
- Compression corpora: freshly collected raw text matched to each area (e.g. recent web/encyclopedic text, code from recent repositories, math-related text), chosen to minimise contamination with training data.

## Method
BPC of model $\theta$ on corpus $\mathcal{D}$:
$$\mathrm{BPC}(\theta;\mathcal{D}) = \frac{\sum_{x\in\mathcal{D}}\sum_{t}-\log_2 p_\theta(x_t\mid x_{<t})}{\sum_{x\in\mathcal{D}} \#\mathrm{chars}(x)},$$
normalised by characters to be **tokeniser-independent**. Contexts are unified across models (common context window; sliding-window evaluation for long documents). The relation is summarised by a linear fit of average benchmark score vs. BPC and its Pearson $r$.

## Key findings
- Within each area, average benchmark score is **close to linear in BPC**, with Pearson correlation around **−0.95** overall; correlations hold across model families and sizes.
- Linearity is strongest when the compression corpus **matches the ability domain** (e.g. code BPC predicts coding benchmarks); mismatched corpora give weaker correlations.
- The relation holds for **base** models; it is presented as evidence that compression efficiency is a robust, unsupervised indicator of capability and that the compression corpus can serve as a contamination-resistant evaluation.
- Code and data pipelines for computing BPC are released.

## Information-bottleneck lens
- Predictive compression (low cross-entropy) corresponds to high $I(T;Y_{\text{next}})$ at the output; the finding says this aggregate quantity tracks diverse downstream abilities — but only when measured on **task-relevant** data. This is consistent with the IB view that "relevant information" is defined relative to the task variable $Y$.
- It does **not** address where internal bottlenecks sit; combining it with layer-wise analyses (Skean et al., 2025; Cheng et al., 2024) would test whether intermediate-layer quality explains the residual variance.
- Downstream peak at intermediate layers: not studied. Measured at **inference** across many models (a cross-sectional rather than training-time view).

## Limitations / critiques
- Correlation across a model population, not causation; shared confounders (data quality, scale) drive both.
- Benchmarks are mostly multiple-choice/short-form; the linear relation is reported to weaken in some settings (later work questions linearity for code).
- Applies to base models; instruction tuning/RLHF can change benchmark scores without improving BPC.

## Connections
- **Delétang et al., 2023, *Language Modeling Is Compression*:** theoretical/experimental basis for LM-as-compressor.
- **Seed (Voita et al., 2019):** objective-defined information retention; here, output-level compression as capability predictor.
- **Cheng et al., 2024:** earlier onset of the abstraction phase predicts lower perplexity — an internal correlate of compression.
- **Gromov et al., 2024:** knowledge QA and next-token loss can dissociate under pruning — a caution against equating compression with every ability.

## Open questions / ideas
- Do layer-wise measures (ID peak onset, mid-layer entropy) explain benchmark variance beyond BPC?
- Track domain-specific BPC during pre-training as a capability-emergence monitor.
- Does a model's best downstream layer depth correlate with its BPC?
