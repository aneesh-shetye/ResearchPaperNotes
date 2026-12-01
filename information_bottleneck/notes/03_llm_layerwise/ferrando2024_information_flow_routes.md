# Information Flow Routes: Automatically Interpreting Language Models at Scale

**Authors:** Javier Ferrando, Elena Voita · **Venue / Year:** EMNLP 2024 (arXiv Feb 2024) · **Link:** [arXiv:2403.00824](https://arxiv.org/abs/2403.00824)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `information-flow` `attribution` `circuits` `Llama-2` `observability`

## TL;DR
The paper represents a transformer's forward pass as a graph whose **nodes are token representations** (per layer/position) and whose **edges are the operations** (attention heads, FFNs, residual) that move information between them. Starting from a prediction, it extracts the **important subgraph top-down** using an attribution score rather than activation patching, recovering circuit-like "information flow routes" **from a single forward pass** — about **100× faster** than patching — which makes it practical to inspect routes for arbitrary predictions in large models such as Llama 2.

## Why it matters for this store
Written by the seed paper's first author (Voita), this is the direct methodological successor to Voita et al. (2019, arXiv:1909.01380): instead of aggregate MI between layers and tokens, it gives a **per-prediction map of where information flows and where it is dropped** in a decoder-only LLM. Route sparsity is an operational notion of an information bottleneck — only a few edges carry the information that reaches the output — and the tool is an inference-time **observability** instrument usable at scale.

## Problem & setup
- Models: primarily Llama 2 (7B), with comparisons to smaller models (e.g. GPT-2) to validate against known circuits (IOI, greater-than).
- Data: diverse prompts, including general text, code and multilingual text, to study domain-specific components.

## Method
Each sublayer output is a sum of contributions; e.g. attention at position $i$, layer $\ell$: $y_i = \sum_j z_{i\leftarrow j}$, where $z_{i\leftarrow j}$ is the (value-weighted, output-projected) contribution of token $j$. Edge importance is the **proximity** of a contribution to the total output (ALTI-style, Ferrando et al., 2022):
$$\mathrm{imp}(z_{i\leftarrow j}, y_i) = \frac{\max\big(0,\ \|y_i\|_1 - \|y_i - z_{i\leftarrow j}\|_1\big)}{\sum_{k}\max\big(0,\ \|y_i\|_1 - \|y_i - z_{i\leftarrow k}\|_1\big)}.$$
Analogous scores are computed for residual and FFN edges (and can be split per attention head). Starting from the final-layer node of the predicted token, the algorithm recursively keeps edges with $\mathrm{imp}>\tau$, yielding a sparse **route graph**.

## Key findings
- Recovers known circuits (e.g. IOI, greater-than in GPT-2) comparable to patching-based discovery, but with **one forward pass** and no counterfactual prompt design (~100× speed-up).
- In Llama 2, some attention heads are **generally important** across predictions, notably **previous-token heads** and **subword-merging heads** — supporting an early "detokenization"/word-formation stage.
- Information flows **similarly for tokens with the same part of speech**, suggesting routes reflect linguistic function.
- Some components specialise to **domains** such as code or multilingual text.
- Routes are sparse: for a given prediction, a small subset of positions and components accounts for most of the attributed contribution, with the residual connection carrying much of the representation forward between layers (qualitative reading; see paper for the detailed analyses, including the role of special tokens such as BOS).

## Information-bottleneck lens
- **Where is the bottleneck?** Routes show that only a sparse subset of positions and components carry prediction-relevant information; most of the context's information is not used for any given prediction — compression is *selective routing*, not uniform shrinking.
- **Task dependence:** different routes (and specialised heads) are active for code, multilingual or POS-specific predictions — the LLM analogue of the seed paper's objective-dependent retention, here at the level of *input/task type within one model*.
- Early layers emphasise local token-merging (forget raw subword identity → word-level units), matching the seed paper's LM "forget the input token" phase.
- Downstream-task layer peaks are not the focus. Measured at **inference**.

## Limitations / critiques
- Attribution via proximity is a linear decomposition heuristic; nonlinearities (LayerNorm, FFN activations) are approximated.
- The threshold $\tau$ trades sparsity against faithfulness; faithfulness checks are limited to known circuits.
- Routes describe information *movement*, not quantities of information in a Shannon sense.

## Connections
- **Seed (Voita et al., 2019):** same author; per-prediction, mechanistic upgrade of layer-level MI analysis.
- **Geva et al., 2023:** attention-knockout information flow for factual recall — a patching-style precursor.
- **Wang et al., 2023, *Label Words are Anchors*:** saliency-based information flow for ICL.
- **Lad et al., 2024:** previous-token/subword-merging heads are concrete mechanisms of the detokenization stage.

## Open questions / ideas
- Aggregate route statistics per layer as an observability dashboard: how route width (number of active edges) changes across depth and training.
- Relate route sparsity to an estimated $I(X;T_\ell)$ — is the narrowest route layer the IB bottleneck?
- Compare routes before/after instruction tuning to see which flows a downstream objective adds or prunes.
