# Emergence of a High-Dimensional Abstraction Phase in Language Transformers

**Authors:** Emily Cheng, Diego Doimo, Corentin Kervadec, Iuri Macocco, Lei (Jade) Yu, Alessandro Laio, Marco Baroni · **Venue / Year:** ICLR 2025 (arXiv May 2024) · **Link:** [arXiv:2405.15471](https://arxiv.org/abs/2405.15471)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `intrinsic-dimension` `GRIDE` `abstraction` `transfer` `decoder-only`

## TL;DR
Across five pre-trained decoder-only LMs (6.5–8B parameters, 32 layers) and three corpora, the ID profile of hidden states shows a **distinct early-to-middle phase of high intrinsic dimensionality**. Representations in this phase (1) are the first to encode a full linguistic abstraction of the input, (2) are the first to transfer well to downstream tasks, and (3) are most mutually predictable *across different LMs*. An **earlier onset** of this phase predicts **better language-modelling performance**.

## Why it matters for this store
This is the most direct LLM-era geometric counterpart of the seed paper (Voita et al., 2019, arXiv:1909.01380). Voita et al. showed that LM-trained representations first lose input-token identity, then build next-token predictions. Cheng et al. locate, in modern LLMs, a well-defined intermediate phase where *surface-form* information has been replaced by *abstract* (syntactic/semantic) features — the "middle" of the forget-the-input / predict-the-output trajectory — and show it is the phase most useful for downstream tasks.

## Problem & setup
- Models: five open decoder-only LLMs of 6.5–8B parameters with 32 layers and $d=4096$ (popular open ~7B families; see the paper for the exact list).
- Data: three natural-text corpora (sequences of fixed length), plus a **shuffled-token control** that destroys syntax/semantics while keeping unigram statistics.
- Controls: untrained (randomly initialised) models; checkpoints during training for models that release them.

## Method
- **Intrinsic dimension** via **GRIDE** (Denti et al., 2022), a generalisation of TwoNN that uses the ratio of the $2k$-th to $k$-th neighbour distances, $\mu_{i}=r_{i,2k}/r_{i,k}$, allowing ID to be estimated as a function of neighbourhood scale $k$ and thus robust to noise:
$$P(\mu) \propto \frac{(\mu^{d}-1)^{k-1}}{\mu^{d(2k-1)+1}}\quad\Rightarrow\quad \hat d = \arg\max_d \sum_i \log P(\mu_i\mid d).$$
- Representation: last-token (or pooled) hidden state of each layer.
- **Information imbalance** (Glielmo et al., 2022) between layers/models, $\Delta(A\to B)$, measuring how well neighbourhoods in space $A$ predict neighbourhoods in space $B$.
- Linear **probes** for downstream (semantic/syntactic, e.g. topic/sentiment) tasks on each layer.

## Key findings
- A pronounced **ID peak** in early-to-middle layers is present in all models; it is **strongly reduced for shuffled text** and **absent in untrained models** — so it reflects learned linguistic processing, not architecture.
- The peak marks the **first layers where probing for linguistic/semantic properties succeeds**; downstream transfer becomes viable at the onset of the phase.
- Representations in the peak phase are **most similar across different LLMs** (low information imbalance), suggesting a shared abstract code.
- **Earlier onset** of the high-ID phase across models/checkpoints **correlates with lower LM perplexity**.
- During training, the peak grows as the model learns.

## Information-bottleneck lens
- Note the sign: in natural language LLMs, **abstraction coincides with an ID *peak*** (expansion), not a minimum as in Valeriani et al.'s protein/image models. A useful reading: the early layers compress token-level surface variation; the peak phase spreads data over many abstract feature directions (rich $I(T;Y_{\text{task}})$); late layers collapse again onto the next-token prediction manifold.
- Relative to the seed paper: the pre-peak layers correspond to the "forget the input token identity" stage; the post-peak decline corresponds to the "form the next-token prediction" stage, where task-general abstractions are discarded in favour of objective-specific (vocabulary) information.
- Downstream task performance **peaks/becomes viable in intermediate layers**, not at the output.
- Measured at **inference** on trained checkpoints, with some **training-time** evidence (peak emergence, onset vs. perplexity) — a candidate observability signal.

## Limitations / critiques
- ID is a coarse, scale-dependent summary; GRIDE mitigates but doesn't remove estimator choices.
- Probing tasks are relatively simple; "full linguistic abstraction" is an interpretation.
- Model scale range is narrow (all ~7B, 32 layers), limiting conclusions about depth/scale dependence.

## Connections
- **Seed (Voita et al., 2019):** intermediate "abstraction" stage between input forgetting and output formation.
- **Valeriani et al., 2023:** same ID toolkit; opposite sign of the semantic extremum — worth reconciling (modality, objective, estimator scale).
- **Skean et al., 2025:** convergent evidence that intermediate layers are best for downstream embedding tasks.
- **Lad et al., 2024:** the high-ID phase plausibly corresponds to their "feature engineering" stage.
- **Chang et al., 2025, *Generalization Ridge*:** MI-based peak of predictive information at upper-middle layers.

## Open questions / ideas
- Does the location of the peak shift with the downstream task (syntactic vs. semantic vs. factual)?
- Does instruction tuning / RLHF move or sharpen the abstraction phase?
- Can onset-of-peak be used as an early-training diagnostic of eventual model quality?

## Training-dynamics view (merged from Theme 4)
- **Fitting → compression?** Over *depth*: ID first **expands** (abstraction phase), then **contracts** towards the output, consistent with the prediction-oriented later layers in Voita's LM profile. Over *training*: the peak **forms** (fitting of abstract structure) and then stabilises. A late-training compression of the peak is not reported.
- **Tension with "compression valley":** Skean et al. (2025) find *lower* prompt entropy (more compression) mid-depth. The two metrics measure different things: ID is estimated across a *dataset* of token representations, while prompt entropy is the spectrum *within a prompt*. Middle layers can share information across tokens within a context (low within-prompt entropy) while spreading inputs over a high-dimensional abstract manifold (high cross-input ID).
- **Training-time metrics:** the ID profile over checkpoints.


### Training-time experiment ideas
- Do the ID peak and the entropy valley form at the same training step? Does either line up with the induction-head or syntactic-attention transitions?
- **Experiment (Pythia / OLMo):** For Pythia-410M/1.4B/6.9B and OLMo-1B/7B, compute GRIDE ID and prompt entropy per layer at every early log-spaced checkpoint and every 4k steps until convergence, on 5k Pile / Dolma sequences plus a shuffled control. Fit a change-point model to the "peak onset layer" over time and test (a) whether onset moves earlier in depth as training proceeds, (b) whether the onset step scales with model size, and (c) whether onset and the entropy valley form together. That would connect geometric complexity and IB-style compression in one figure.
