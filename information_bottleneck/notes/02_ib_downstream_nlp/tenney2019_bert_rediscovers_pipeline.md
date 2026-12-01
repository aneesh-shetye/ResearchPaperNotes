# BERT Rediscovers the Classical NLP Pipeline

**Authors:** Ian Tenney, Dipanjan Das, Ellie Pavlick · **Venue / Year:** ACL 2019 · **Link:** [arXiv:1905.05950](https://arxiv.org/abs/1905.05950)
**Theme:** Task-dependent bottlenecks in (pre-LLM) Transformers · **Tags:** `probing` `edge-probing` `layer-localization` `BERT` `scalar-mix`

## TL;DR
Tenney et al. probe frozen BERT layers on eight "edge probing" tasks, which range from part-of-speech (POS) tagging to coreference. They find that the layer where each kind of information is concentrated follows the order of the classical NLP pipeline: POS, then constituents, dependencies, entities, semantic roles and coreference. The localization is soft, though. Information is spread over many layers, and per-example analysis shows that higher layers can revise lower-level decisions.

## Why it matters for this store
The seed paper (Voita et al., 2019, arXiv:1909.01380) tracks *how much* a token representation keeps about its input and output across layers, and shows that this depends on the pretraining objective. Tenney et al. ask the complementary question: *which downstream-relevant variables* (POS, syntax, semantics, discourse) can be decoded at each layer of a masked-LM Transformer. Their layer map is the "what is kept" side of the seed paper's bottom-up picture. Their task-specific layer-weighting tools (scalar mix and cumulative gain) are an early observability method for finding where a downstream task's sufficient statistics live.

## Problem & setup
- **Models:** BERT-base (12 layers) and BERT-large (24 layers), with weights frozen.
- **Tasks:** edge probing (Tenney et al., ICLR 2019). A span-pair classifier predicts labels for one or two spans: POS, constituents, dependencies, entities, semantic role labelling (SRL), coreference, semantic proto-roles (SPR) and relation classification.
- **Question:** where in the depth of the network is each task's information concentrated, and in what order does it appear?

## Method
**Scalar mixing weights.** For each task $\tau$, the probe input is a learned softmax-weighted mix of the layer activations:
$$\mathbf h_{i,\tau} = \gamma_\tau \sum_{\ell=0}^{L} s_\tau^{(\ell)}\, \mathbf h_i^{(\ell)}, \qquad s_\tau = \mathrm{softmax}(a_\tau).$$
The summary statistic is the *center of gravity* $\bar E_s[\ell] = \sum_\ell \ell\, s_\tau^{(\ell)}$.

**Cumulative scoring.** Train a probe $P_\tau^{(\ell)}$ on a scalar mix of layers $0..\ell$. The *differential score* is $\Delta_\tau^{(\ell)} = \mathrm{Score}(P_\tau^{(\ell)}) - \mathrm{Score}(P_\tau^{(\ell-1)})$, the extra task performance gained by adding layer $\ell$. Its *expected layer* is
$$\bar E_\Delta[\ell] = \frac{\sum_{\ell=1}^{L} \ell\,\Delta_\tau^{(\ell)}}{\sum_{\ell=1}^{L} \Delta_\tau^{(\ell)}}.$$
The two statistics differ. Mixing weights show where the probe *chooses to read*, while cumulative scores show where new task-relevant information *first becomes available*.

## Key findings
- The expected-layer ordering matches the classical pipeline. POS appears earliest, then constituents and dependencies, then entities and SRL, with coreference latest.
- Syntactic information is more localized and appears in lower-middle layers. Semantic information (SRL, coreference, SPR) is spread over more layers, including the upper ones.
- Mixing weights and cumulative scores can disagree. A task's information can *first appear* early even when the probe *prefers to read* from a later layer.
- Qualitatively, per-example analysis shows that BERT often settles low-level ambiguities (for example, a POS or entity-type decision) only after higher-level semantic context resolves them. It is a dynamic pipeline, not a strict feed-forward one.

## Information-bottleneck lens
- Each probe task $\tau$ defines a different relevance variable $Y_\tau$. The "bottleneck view" of a layer is therefore task-indexed: the same $\mathbf h^{(\ell)}$ can be a near-sufficient statistic for $Y_{\text{POS}}$ and still be far from sufficient for $Y_{\text{coref}}$.
- The paper does not estimate $I(X;T_\ell)$, so it shows the *relevance* side, $I(T_\ell; Y_\tau)$ approximated by probe accuracy, but not compression. Pairing it with the seed paper's MI curves gives the complete picture.
- All measurements are at inference on a converged model. There is no training-dynamics view, and the downstream task enters only through the probe, not through BERT's own training.

## Limitations / critiques
- Accuracy-based probing conflates what the representation encodes with what the probe can learn (see Hewitt & Liang 2019 and Voita & Titov 2020).
- The center-of-gravity and expected-layer statistics are coarse one-number summaries of what may be multimodal distributions.
- The results are for English and for BERT only. The pretraining objective is not varied, which is the seed paper's main axis.

## Connections
- **Seed (Voita et al., 2019):** for MLM the seed paper finds a "context encoding then token reconstruction" profile. Tenney's middle-layer concentration of syntax and semantics fits the context-encoding phase.
- **Designing and Interpreting Probes with Control Tasks:** says how much to trust the accuracy-based Δ scores.
- **Information-Theoretic Probing with MDL:** replaces accuracy with codelength and could be used to redo the expected-layer analysis.
- **How Contextual are Contextualized Word Representations?:** a geometric account of the same layer trend, in which upper layers are more context-specific.

## Open questions / ideas
- Recompute $\bar E_\Delta[\ell]$ with MDL codelength instead of accuracy. Does the pipeline order survive?
- Track expected layers *during pretraining* to see whether the pipeline emerges bottom-up over training as well as over depth.
- Do decoder-only LLMs show the same ordering, and does the order shift after instruction tuning?
