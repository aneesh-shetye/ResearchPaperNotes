# The Bottom-up Evolution of Representations in the Transformer: A Study with Machine Translation and Language Modeling Objectives

**Authors:** Elena Voita, Rico Sennrich, Ivan Titov · **Venue / Year:** EMNLP-IJCNLP 2019 · **Link:** [arXiv:1909.01380](https://arxiv.org/abs/1909.01380) · [author blog post](https://lena-voita.github.io/posts/emnlp19_evolution.html)
**Theme:** Seed paper · **Tags:** `information-bottleneck` `mutual-information` `layer-wise-analysis` `PWCCA` `MT` `LM` `MLM`

## TL;DR
The same Transformer architecture, trained on the same data with three different objectives (machine translation, left-to-right language modelling, BERT-style masked language modelling), ends up with very different layer-wise representations. Viewed through the Information Bottleneck (IB), each objective decides *what information about the input token is kept and what is thrown away* as the representation moves up the stack: LM forgets the current token and builds the next-token prediction, MT keeps token identity while adding context, and MLM first loses and then *reconstructs* token identity.

## Why it matters for this store
It is the anchor of this collection: it establishes that **the bottleneck is not a property of the architecture but of the training objective (the "downstream task" the representation must serve)**. Every other theme here asks the same question in a different setting — IB theory (what is a bottleneck and how do we measure it?), task-specific NLP models (can we impose or probe it?), LLMs (where does it sit in a decoder-only model trained at scale?), training dynamics (when does it form?), and inference (can we read it out and use it?).

## Problem & setup
- **Question:** How do token representations evolve from layer to layer, and how does this depend on the training objective?
- **Models:** Transformer (base-size, 6 layers) trained with
  - **MT** — encoder of an encoder–decoder translation model (the representations analysed are encoder states of source tokens);
  - **LM** — left-to-right language model (predict the *next* token);
  - **MLM** — BERT-style masked language model (predict the *current*, masked token).
- **Control:** same architecture size and same (source-side) training text across objectives, so differences are attributable to the objective.
- **Analyses:** (1) mutual information between representations and token identity; (2) cross-layer / cross-model similarity with projection-weighted CCA (PWCCA); (3) how much representations change and how much tokens influence each other, as a function of token frequency; (4) qualitative look at what layer-wise representations encode (e.g., which tokens are nearest neighbours).

## Method
**MI estimation.** Representations are continuous, so they are discretised: hidden vectors at layer $\ell$ are clustered (mini-batch $k$-means) and each vector is replaced by its cluster id $C_\ell$. MI is then estimated from co-occurrence counts:

$$
I(X; C_\ell) = \sum_{x, c} p(x, c)\,\log \frac{p(x, c)}{p(x)\,p(c)},
$$

where $X$ is either the **input token** at that position or the **output token** the objective targets (for LM: the next token). Tracking $I(\text{input}; C_\ell)$ and $I(\text{output}; C_\ell)$ over $\ell$ gives an "information plane"-style picture per objective, in the spirit of Tishby & Zaslavsky (2015).

**IB framing.** The IB principle says a good representation $T$ of input $X$ for target $Y$ solves
$$
\min_{p(t\mid x)} \; I(X;T) - \beta\, I(T;Y),
$$
i.e. it keeps information predictive of $Y$ and discards the rest. The paper reads the layer stack as a sequence of increasingly processed $T$'s and asks how each objective's $Y$ shapes the trajectory.

**Similarity.** PWCCA between layers of the same model and between models trained with different objectives measures how much representations change and whether objectives agree at the same depth.

## Key findings
- **LM:** information about the input token *decreases monotonically* with depth while information about the next token increases — the representation progressively forgets the present and forms the future. This is the textbook IB trajectory.
- **MT:** the decrease in input-token information is much milder; translation needs token identity preserved (plus context) all the way up the encoder.
- **MLM:** a two-stage, non-monotonic curve — **context encoding** (input-token information drops as context is mixed in) followed by **token reconstruction** (information about the token increases again in the top layers because the objective is to predict that very token).
- **Cross-objective similarity:** lower layers are relatively similar across objectives; divergence grows with depth, with the LM most different in the upper layers — the objective "takes over" higher in the stack.
- **Token frequency** systematically affects how much a token's representation changes across layers and how strongly it influences/is influenced by other tokens, and the pattern differs by objective.
- Practical corollary: for transfer, *which layer* (and which pretraining objective) to take features from depends on whether the downstream task needs token identity (favours MT/MLM, or intermediate LM layers) or predictive context.

## Information-bottleneck lens
- **Where is the bottleneck?** Not at a fixed architectural point; it is a *gradient* over depth whose shape is set by $Y$ (next token vs. same token vs. translation).
- **Compressed:** for LM, the identity of the current token (irrelevant to the future once its contribution is mixed into the context). **Preserved:** whatever predicts $Y$.
- **Task dependence:** MLM shows that if the target *is* the input token, the bottleneck occurs in the *middle* of the network and is then "undone".
- **When measured:** after training, on held-out data (static/inference-time analysis). Training-time evolution of these curves is *not* studied — a gap followed up in Theme 4.

## Limitations / critiques
- MI via $k$-means discretisation is estimator-dependent (number of clusters, sample size); absolute values are not comparable across settings, only trends (see Saxe et al., 2018; Goldfeld et al., 2019 in Theme 1).
- Small, 6-layer models trained on a single dataset; unclear how it scales to deep decoder-only LLMs (see Theme 3, where intermediate-layer "humps" in intrinsic dimension appear).
- MI (Shannon) ignores decodability; $\mathcal{V}$-information / MDL probing (Xu et al., 2020; Voita & Titov, 2020) address this.

## Connections
- **Theme 1 (IB foundations):** Tishby & Zaslavsky (2015) and Shwartz-Ziv & Tishby (2017) provide the information-plane framing; Saxe et al. (2018) and Goldfeld et al. (2019) caution about MI estimation.
- **Theme 2 (task-dependent bottlenecks in NLP):** Tenney et al. (2019), Ethayarajh (2019), Voita & Titov (2020, MDL probing — same first author), Li & Eisner (2019, IB-specialised embeddings for parsing).
- **Theme 3 (LLMs):** Valeriani et al. (2023), Cheng et al. (2024), Skean et al. (2025) find that intermediate layers of LLMs often carry the most downstream-useful information; Ferrando & Voita (2024) continue the information-flow programme for LLMs.
- **Theme 4 (training):** Saphra & Lopez (2019) and Pythia (Biderman et al., 2023) provide the tools to watch these curves form during training.
- **Theme 5 (inference):** logit/tuned lens read out the "forming the future" process the LM curve describes.

## Open questions / ideas
- Re-run the MI-per-layer analysis on decoder-only LLMs (e.g. Pythia, OLMo) at several scales: does LM still forget monotonically, or do deep models show an MLM-like hump?
- Track $I(\text{input}; C_\ell)$ and $I(\text{next}; C_\ell)$ **over training checkpoints** to see when the bottleneck forms and whether it coincides with known phase transitions (induction heads).
- Replace $k$-means MI with $\mathcal{V}$-information (linear probes) or MDL to get estimator-robust curves, and compare per downstream task (POS, NER, factual recall, reasoning) to locate task-specific bottleneck depths.
- Instruction tuning / RLHF changes the effective objective: does it move the bottleneck?
