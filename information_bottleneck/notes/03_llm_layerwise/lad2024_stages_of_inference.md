# The Remarkable Robustness of LLMs: Stages of Inference?

**Authors:** Vedang Lad, Jin Hwa Lee, Wes Gurnee, Max Tegmark · **Venue / Year:** NeurIPS 2025 (poster); arXiv June 2024 (v3 June 2025) · **Link:** [arXiv:2406.19384](https://arxiv.org/abs/2406.19384)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `layer-ablation` `layer-swap` `logit-lens` `stages-of-inference` `robustness`

## TL;DR
Deleting or swapping adjacent layers of pre-trained LLMs, **without any fine-tuning**, preserves **72–95% of the original top-1 prediction accuracy**, with damage concentrated at the **first and last layers** while middle layers are highly interchangeable. From these interventions plus logit-lens-style and component analyses, the authors hypothesise **four universal stages of inference**: (1) detokenization, (2) feature engineering, (3) prediction ensembling, (4) residual sharpening.

## Why it matters for this store
The four stages are an LLM-scale refinement of the seed paper's (Voita et al., 2019, arXiv:1909.01380) LM picture — "first lose information about the current input token, then accumulate information about the next token". Lad et al. make that two-step story into a four-step one and tie each stage to a *measurable* intervention signature, giving an observability handle on where the model's internal bottleneck between "understanding the context" and "committing to a prediction" sits.

## Problem & setup
- Models: Pythia, GPT-2, Qwen 2.5, Llama 3.2 and Microsoft Phi families, across sizes.
- Interventions: (a) **zero-ablate / delete** a single layer (skip its residual update); (b) **swap** two adjacent layers.
- Metrics: next-token top-1 accuracy relative to the unmodified model, KL divergence, loss; plus mechanistic analyses (attention to previous tokens, neuron types, logit-lens predictions).

## Method
The residual stream evolves as $h_{\ell+1}=h_\ell + f_\ell(h_\ell)$. Layer deletion sets $f_\ell\equiv 0$; swapping applies $f_{\ell+1}$ before $f_\ell$. Robustness is measured as
$$\mathrm{Acc}_{\text{rel}} = \Pr_{x}\big[\arg\max_v p_{\text{mod}}(v\mid x)=\arg\max_v p(v\mid x)\big],$$
i.e. agreement of top-1 predictions with the intact model, together with $\mathrm{KL}(p\,\|\,p_{\text{mod}})$. Intermediate predictions are read with the logit lens, $p_\ell = \mathrm{softmax}(W_U\,\mathrm{LN}(h_\ell))$, to track when the next token becomes decodable and how entropy evolves.

## Key findings
- **Remarkable robustness:** single-layer deletion or adjacent swap retains roughly **72–95% of top-1 accuracy** without fine-tuning.
- **Depth asymmetry:** interventions on the **first layer(s)** and on the **last layer(s)** are most destructive; the **middle** is highly robust (consistent with redundancy/ensembling).
- **Stage 1 – Detokenization (early layers):** integrate local context to turn raw (sub)tokens into coherent entity/word representations; heavy local attention.
- **Stage 2 – Feature engineering (early-middle):** build task-/context-relevant features; next-token prediction is not yet linearly decodable.
- **Stage 3 – Prediction ensembling (middle-late):** next-token predictions emerge in the logit lens; many components ("prediction neurons") contribute redundantly, explaining robustness.
- **Stage 4 – Residual sharpening (final layers):** "suppression neurons" and related components remove obsolete/noisy features and calibrate/sharpen the output distribution.
- The stages are presented as a **hypothesis** (note the question mark in the title), supported across families.

## Information-bottleneck lens
- Stage 1 ≈ the seed paper's "forget the current token identity" phase (detokenized, context-mixed representations); stages 3–4 ≈ its "form next-token predictions" phase. The **bottleneck sits between stages 2 and 3**: features are compressed and redundantly encoded so that many layers can be removed in the middle without loss — a signature of an information plateau rather than an incremental build-up.
- Residual sharpening is an explicit *output-side compression*: discarding information irrelevant to the next token (in IB terms, shrinking $I(T;X)$ while preserving $I(T;Y_{\text{next}})$).
- Downstream-task performance is not directly probed, but the picture predicts that **task-general features peak in stage 2 (intermediate layers)** while late layers are prediction-specific — consistent with Skean et al. and Cheng et al.
- Measured at **inference** on trained checkpoints.

## Limitations / critiques
- Stages are inferred from interventions plus selected mechanistic case studies; boundaries are fuzzy and model-dependent.
- Top-1 agreement is a lenient metric; long-form generation/reasoning quality may degrade more.
- Robustness may reflect the residual-stream architecture (small per-layer updates) as much as functional redundancy.

## Connections
- **Seed (Voita et al., 2019):** two-phase LM evolution refined to four stages.
- **Gromov et al., 2024:** complementary pruning evidence — deep layers can be removed with healing.
- **Cheng et al., 2024:** high-ID abstraction phase ≈ feature-engineering stage.
- **Geva et al., 2023; Ferrando & Voita, 2024:** mechanistic flows (subject enrichment, attribute extraction) that instantiate stages 2–3.

## Open questions / ideas
- Do stage boundaries move with the downstream task (factual recall vs. arithmetic vs. ICL)?
- Can stage transitions be detected online (e.g. via logit-lens entropy or ID change-points) as an observability tool?
- How do the stages form during pre-training — sequentially or simultaneously?
