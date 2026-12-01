# Emergence of a High-Dimensional Abstraction Phase in Language Transformers

**Authors:** Emily Cheng, Diego Doimo, Corentin Kervadec, Iuri Macocco, Lei Yu, Alessandro Laio, Marco Baroni · **Venue / Year:** ICLR 2025 (arXiv 2024) · **Link:** [arXiv:2405.15471](https://arxiv.org/abs/2405.15471)
**Theme:** Observability during training · **Tags:** `intrinsic-dimension` `geometry` `abstraction` `Pythia-checkpoints` `layer-wise`

## TL;DR
In five pretrained transformer LMs and three input datasets, the **intrinsic dimension (ID)** of token representations has a clear **peak at intermediate depth**. This peak is much weaker on shuffled / random text and absent in untrained models. Representations in this high-ID phase are the **first full linguistic abstraction** of the input: they are the first that **transfer well to downstream tasks**, and they **predict each other across different LMs**. An **earlier onset** of the phase predicts **better LM performance**. Using Pythia checkpoints, the authors show the ID peak **forms during training**: the ID profile is nearly flat early on and settles within the first part of training.

## Why it matters for this store
ID is a geometric measure of how many degrees of freedom a layer's representation uses, which is a non-parametric proxy for representational capacity or complexity. It complements the MI view of the seed paper (Voita et al., 2019): Voita sees token identity being lost and context information gained in middle layers, and Cheng et al. see that middle-layer stage as an *expansion* in dimensionality where abstract linguistic features are laid out. The training-time analysis shows that this bottleneck / abstraction structure is **learned**, and it gives a cheap per-checkpoint metric.

## Problem & setup
- **Models:** five pretrained causal LMs from different families: OPT-6.7B, Llama-3-8B, Pythia-6.9B, OLMo-7B, Mistral-7B, with Pythia's intermediate checkpoints used for the training-time analysis.
- **Data:** three natural-text corpora, plus shuffled-token controls.
- **Measurements per layer:** ID (GRIDE estimator), linear-probe transfer to linguistic tasks, cross-model representational similarity, and the link between the onset layer of the ID peak and LM performance (e.g. perplexity).

## Method
ID is estimated from nearest-neighbour distance ratios. For the two-NN family, the ratio $\mu_i = r_{2}(i)/r_{1}(i)$ of the distances to a point's second and first neighbours follows a Pareto law with exponent $d$ (the ID),
$$p(\mu\mid d) = d\,\mu^{-d-1},\qquad \hat d = \frac{N}{\sum_i \log\mu_i}.$$
**GRIDE** generalises this to ratios of the $n_2$-th and $n_1$-th neighbours, so that the ID can be estimated at several scales, which makes it robust to noise. The ID is computed for each layer $\ell$ (and, for Pythia, each checkpoint $t$), giving a profile $\hat d(\ell, t)$. The **onset** of the high-ID phase is the first layer where the profile rises into the peak.

## Key findings
- A **high-ID peak at intermediate layers** in every model and dataset studied. It is reduced on shuffled text and missing at initialisation, so it reflects learned linguistic structure.
- **Abstraction:** the peak layers are where (i) syntactic and semantic probe performance first reaches high levels, (ii) representations first transfer well to downstream tasks, and (iii) representations of different LMs best predict each other.
- **Earlier onset ⇒ better LM:** across models, an earlier peak onset is associated with lower perplexity.
- **Over training (Pythia):** early checkpoints have a fairly flat ID profile. The central peak forms as training goes on, the first-layer ID stays about the same while later layers grow in ID, and the profile **converges partway through training** (roughly between 16k and 64k of 143k steps, according to the paper's appendix).

## Information-bottleneck lens
- **Fitting → compression?** Over *depth*: ID first **expands** (abstraction phase), then **contracts** towards the output, consistent with the prediction-oriented later layers in Voita's LM profile. Over *training*: the peak **forms** (fitting of abstract structure) and then stabilises. A late-training compression of the peak is not reported.
- **Tension with "compression valley":** Skean et al. (2025) find *lower* prompt entropy (more compression) mid-depth. The two metrics measure different things: ID is estimated across a *dataset* of token representations, while prompt entropy is the spectrum *within a prompt*. Middle layers can share information across tokens within a context (low within-prompt entropy) while spreading inputs over a high-dimensional abstract manifold (high cross-input ID).
- **Training-time metrics:** the ID profile over checkpoints.

## Limitations / critiques
- ID estimators are sensitive to sample size, scale and noise. GRIDE helps but does not remove these problems.
- The checkpoint analysis is limited to Pythia (the only family with public checkpoints at the time of writing) and placed in an appendix.
- The link to downstream performance is correlational.

## Connections
- **Layer by Layer (Skean et al., 2025):** a complementary mid-depth phenomenon (compression valley) that also forms over Pythia training.
- **Seed (Voita et al., 2019):** a geometric reading of the middle "context-building" stage of the LM profile.
- **Pythia (Biderman et al., 2023):** the checkpoints used.
- **Developmental Landscape (Hoogland et al., 2024):** the LLC as weight-space complexity vs. ID as representation-space complexity.

## Open questions / ideas
- Do the ID peak and the entropy valley form at the same training step? Does either line up with the induction-head or syntactic-attention transitions?
- **Experiment (Pythia / OLMo):** For Pythia-410M/1.4B/6.9B and OLMo-1B/7B, compute GRIDE ID and prompt entropy per layer at every early log-spaced checkpoint and every 4k steps until convergence, on 5k Pile / Dolma sequences plus a shuffled control. Fit a change-point model to the "peak onset layer" over time and test (a) whether onset moves earlier in depth as training proceeds, (b) whether the onset step scales with model size, and (c) whether onset and the entropy valley form together. That would connect geometric complexity and IB-style compression in one figure.
