# Dissecting Recall of Factual Associations in Auto-Regressive Language Models

**Authors:** Mor Geva, Jasmijn Bastings, Katja Filippova, Amir Globerson · **Venue / Year:** EMNLP 2023 · **Link:** [arXiv:2304.14767](https://arxiv.org/abs/2304.14767)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `factual-recall` `attention-knockout` `information-flow` `logit-lens` `mechanistic`

## TL;DR
For subject–relation queries (e.g. "Beats Music is owned by" → *Apple*), the authors track how information flows to the final position using **attention knockout**. They find two critical propagation points — first from the **relation** positions, then from the **subject** positions — and a three-step mechanism: (1) **early MLPs enrich the subject representation** with many attributes, (2) **relation information propagates** to the last position, (3) the last position **queries the enriched subject and extracts the attribute**, typically via attention heads whose parameters encode subject–attribute mappings.

## Why it matters for this store
This is a task-specific (factual recall) case study of *where* information is accumulated, held and extracted in a decoder-only LM. It refines the seed paper's (Voita et al., 2019, arXiv:1909.01380) coarse LM picture: rather than the representation at the predicting position gradually "forgetting the input and forming the output", the needed information is first **enriched at a different position** (the subject's last token) and only later **pulled** to the output position — a spatially distributed bottleneck.

## Problem & setup
- Models: GPT-2 XL and GPT-J (6B).
- Data: subject–relation–attribute queries from CounterFact-style factual datasets where the model predicts correctly.
- Question: how does the attribute reach the last-position prediction?

## Method
- **Attention knockout:** for layers in a window $[\ell, \ell+k)$, block attention edges from a set of source positions $S$ to the last position $N$ by setting the pre-softmax score to $-\infty$:
$$A^{\ell,h}_{N,j} \leftarrow 0\ \ \forall j\in S\quad(\text{via } M_{N,j}=-\infty),$$
and measure the relative drop in the probability of the predicted token. This localises *when* information from subject vs. relation vs. other positions propagates.
- **Attribute rate:** project the subject's hidden state at layer $\ell$ to the vocabulary, $\mathrm{softmax}(W_U h^\ell_{s})$, and measure how many top-$k$ tokens are attributes related to the subject — tracking **enrichment** across layers.
- Ablating MLP vs. MHSA sublayers at subject positions to see which components drive enrichment; projecting attention-head output-value (OV) matrices to vocabulary to identify heads that encode subject→attribute mappings.

## Key findings
- **Two critical points:** blocking relation→last-position edges hurts at an earlier band of layers; blocking subject→last-position edges hurts at a later band of upper-intermediate layers. Non-subject/non-relation positions matter little.
- **Subject enrichment:** the subject's last-token representation becomes increasingly rich in attribute information across early-to-middle layers; this enrichment depends mainly on **early MLP sublayers**.
- **Attribute extraction:** the last position extracts the attribute via **MHSA**; many heads' parameters directly encode subject–attribute mappings, and extraction happens in a large fraction of predictions.
- This shifts emphasis from mid-layer MLPs alone (prior ROME-style localisation) to **early MLPs + upper-layer attention**.

## Information-bottleneck lens
- **Where is the bottleneck?** A *positional* bottleneck: attribute information is concentrated at the subject's last token by mid-depth, and the output position accesses it only through a few attention edges in upper-intermediate layers. Before that, the last position's representation contains little about the answer.
- **Task dependence:** for factual recall, the "relevant" variable $Y$ (the attribute) is assembled in **early-middle layers** (enrichment = increasing $I(T_{\text{subj}};Y)$, with many irrelevant attributes also included, i.e. *no* compression yet), then **selectively extracted** (compression to the relation-specific attribute) later. This contrasts with the seed paper's monotone picture at a single position.
- Downstream (factual) information peaks at **intermediate layers** at the subject position.
- Measured at **inference**.

## Limitations / critiques
- Studied on GPT-2 XL and GPT-J; mechanisms may differ in larger/instruction-tuned models.
- Knockout is a coarse, window-based intervention; distributed or redundant routes can be missed.
- Restricted to simple one-hop subject–relation queries that the model already answers correctly.

## Connections
- **Seed (Voita et al., 2019):** refines "forget input, form output" into enrich-then-extract across positions.
- **Ferrando & Voita, 2024, *Information Flow Routes*:** attribution-based, single-pass generalisation of this kind of flow analysis.
- **Wang et al., 2023, *Label Words are Anchors*:** analogous "aggregate at anchor positions in shallow layers, read out in deep layers" pattern for ICL.
- **Gromov et al., 2024:** shallow layers store knowledge — consistent with early-MLP enrichment.
- **Lad et al., 2024:** enrichment ≈ feature engineering; extraction ≈ prediction ensembling.

## Open questions / ideas
- Measure $I(T^\ell_{\text{subj}};\text{attributes})$ explicitly across layers to quantify enrichment vs. compression.
- Does the extraction layer shift with model scale or with fine-tuning on QA?
- Observability: can attribute rate be tracked during pre-training to see when facts become "stored"?
