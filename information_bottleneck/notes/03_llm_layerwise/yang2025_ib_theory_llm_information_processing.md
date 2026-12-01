# Exploring Information Processing in Large Language Models: Insights from Information Bottleneck Theory

**Authors:** Zhou Yang, Zhengyu Qi, Zhaochun Ren, Zhikai Jia, Haizhou Sun, Xiaofei Zhu, Xiangwen Liao · **Venue / Year:** arXiv preprint, January 2025 · **Link:** [arXiv:2501.00999](https://arxiv.org/abs/2501.00999)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `information-bottleneck` `task-space` `compression-decompression` `ICL` `fine-tuning`

## TL;DR
Using IB theory, the authors argue that decoder-only LLMs process a task in two phases: an **understanding phase**, in which input information is **compressed into a task-specific space** (e.g. the space spanned by the label/category vectors of a classification task), and a **prediction phase**, in which relevant information is **extracted and decompressed** from that space to produce outputs. They find LLMs compress well but **decompress less effectively**, and propose **IC-ICL** (Information Compression-based In-Context Learning; compressing retrieved demonstrations into the task space, reported to speed inference by over 40%) and **TS-FT** (Task-Space-guided Fine-Tuning with a space-guided loss).

## Why it matters for this store
It is one of the few papers that **explicitly frames decoder-only LLM layer dynamics as an information bottleneck with respect to a downstream task variable**, i.e. exactly the extension of the seed paper (Voita et al., 2019, arXiv:1909.01380) from "pre-training objective" to "downstream task". It also turns the IB analysis into interventions (prompting and fine-tuning) — the "how bottlenecks are established for different downstream tasks" question of this store.

## Problem & setup
- Models: open decoder-only LLMs (e.g. Llama-3.1-8B-class models and others; see paper).
- Tasks: classification-style understanding tasks (e.g. emotion recognition, topic classification) and reasoning benchmarks.
- Task space: built **without training** from representative features — for topic classification, the topic-type vectors serve as basis vectors.

## Method
Classical IB objective for a representation $T$ of input $X$ with target $Y$:
$$\min_{p(t\mid x)}\ I(X;T) - \beta\, I(T;Y).$$
For each layer $\ell$, hidden states $z_\ell$ are projected into the **task space** $\mathcal{S}_Y=\mathrm{span}\{e_{y_1},\dots,e_{y_K}\}$ (embeddings of label/category words). Proxies for $I(X;z_\ell)$ and $I(z_\ell;Y)$ are estimated per layer to trace an LLM information plane across depth.
- **IC-ICL:** compress retrieved demonstrations into task-space representations instead of passing full text, shortening context.
- **TS-FT:** add a task-space-guided loss term during fine-tuning to improve how information is selected/decompressed in the prediction phase.

## Key findings
- Across layers, after an early noisy region, $I(X;z)$ **decreases** while $I(z;Y_{\text{task}})$ **increases** over a band of middle-to-upper layers (reported e.g. for an emotion task over roughly layers 12–28 in a 32-layer model) — the IB compression trajectory, now in depth for a specific downstream task.
- LLMs **compress** task information well in the understanding phase but **decompress** it less effectively in the prediction phase, which limits performance.
- **IC-ICL** improves accuracy and speeds up inference by **over 40%** (authors' report); **TS-FT** gives modest gains over standard fine-tuning (qualitative).

## Information-bottleneck lens
- **Where is the bottleneck?** In the **task space at intermediate-to-upper layers**, where input detail is discarded and task-category information is maximised; output layers must then "decompress" this into vocabulary predictions.
- **Task dependence:** the bottleneck coordinates are *defined by the downstream task* (label vectors), so different tasks induce different compressed subspaces within the same model — the downstream-task analogue of the seed paper's objective dependence. The seed's LM result (lose input identity, then build output) maps to compression (understanding) then decompression (prediction).
- Downstream information is maximal at **intermediate/upper-middle layers** before the final prediction layers.
- Measured at **inference**; TS-FT intervenes during **fine-tuning**.

## Limitations / critiques
- MI estimation in high-dimensional LLM states is notoriously difficult; the task-space projection is a strong simplification that partially presupposes the conclusion.
- Preprint without peer-review record at time of writing; early-layer results are noisy.
- Gains from TS-FT are small; IC-ICL comparisons depend on retrieval setup.

## Connections
- **Seed (Voita et al., 2019):** compress-then-predict mapped to downstream tasks.
- **Wang et al., 2023, *Label Words are Anchors*:** a mechanistic counterpart — demonstrations compressed into label-word positions; IC-ICL is similar in spirit to anchor-based context compression.
- **Chang et al., 2025, *Generalization Ridge*:** matrix-based MI peak of predictive information at upper-middle layers.
- **Lad et al., 2024:** feature engineering → prediction ensembling ≈ compression → decompression.

## Open questions / ideas
- Validate the task-space MI proxies against non-parametric estimators (matrix-based MI, InfoNCE bounds).
- Does instruction tuning improve "decompression", and can that be seen layer-wise?
- Compare task-space bottleneck depth across task types (classification vs. reasoning vs. generation).
