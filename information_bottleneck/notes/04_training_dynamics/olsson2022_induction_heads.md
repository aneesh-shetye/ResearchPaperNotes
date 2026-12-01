# In-context Learning and Induction Heads

**Authors:** Catherine Olsson, Nelson Elhage, Neel Nanda, Nicholas Joseph, Nova DasSarma, Tom Henighan, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, et al. (Anthropic), with Jared Kaplan, Sam McCandlish, Chris Olah · **Venue / Year:** Transformer Circuits Thread / arXiv, 2022 · **Link:** [arXiv:2209.11895](https://arxiv.org/abs/2209.11895)
**Theme:** Observability during training · **Tags:** `phase-transition` `induction-heads` `in-context-learning` `mechanistic-interpretability` `training-dynamics`

## TL;DR
*Induction heads* are attention heads that complete patterns of the form $[A][B]\dots[A]\to[B]$. They form during a short **phase change** early in training, and that phase change coincides with a sudden jump in in-context learning (ICL) ability and a visible **bump in the training loss**. The paper gives six complementary lines of evidence that induction heads are the main mechanism of ICL. The evidence is causal for small attention-only models and correlational for large models with MLPs. The phase change appears in models of every size studied, provided they have more than one layer.

## Why it matters for this store
This is the classic example of a *representational reorganisation during LM training* that you can see in coarse training metrics. Voita et al. (2019) show that the LM objective makes upper layers lose information about the current token and gain information about future tokens. Induction heads are a concrete circuit that brings *earlier-context* information into the current position, which changes what the residual stream at position $t$ holds. Any IB-style measurement over LLM checkpoints has to account for this transition.

## Problem & setup
- **Models:** Small attention-only transformers (1–6 layers), small transformers with MLPs, and larger Anthropic LMs, all trained on natural-language data with dense checkpointing.
- **Questions:** When do induction heads form? Does ICL form at the same time? Is the relationship causal?

## Method
- **ICL score:** how much the loss improves later in the context,
$$\text{ICL} = \mathcal{L}(\text{token }500) - \mathcal{L}(\text{token }50),$$
averaged over a dataset (more negative means more in-context learning).
- **Prefix-matching score:** For a repeated random token sequence, the attention a head puts on the token *after* the earlier occurrence of the current token. **Copying score:** whether the head's OV circuit increases the logit of the token it attends to.
- **Per-token-loss PCA:** Project the vector of per-token losses for each checkpoint onto principal components to get a low-dimensional *trajectory of training*. The phase change shows up as a sharp turn.
- **Six arguments:** (1) co-occurrence in time, (2) co-perturbation via an architectural change ("smeared keys") that lets one-layer models form induction heads and moves the phase change, (3) direct ablation in small models, (4) examples of induction heads doing more abstract (fuzzy, translation-like) copying, (5) the mechanism is plausible for small models, (6) continuity from small to large models.

## Key findings
- A **phase change** happens early in training (within the first few billion tokens), during which induction heads form, the ICL score improves sharply, and the training loss shows a bump.
- **One-layer** attention-only models do not show the phase change (induction needs K-composition across two layers). The smeared-key change brings it into one-layer models and moves it earlier in multi-layer models.
- Ablating induction heads in small attention-only models removes most of the ICL ability. For larger models the evidence is correlational.
- Some heads in large models act as more abstract "fuzzy" induction heads (e.g. copying across languages), which links them to general ICL.

## Information-bottleneck lens
- **Fitting → compression?** Not an IB trajectory in the Tishby sense. The phase change is a **shift in what the residual stream at position $t$ encodes**: before it, mostly local, n-gram-like information about the current and previous token; after it, information routed from matching earlier positions (previous-token heads write "my predecessor" into the residual stream, and induction heads read it). In MI terms, $I(h_t; x_{<t}\text{ far context})$ should jump at the transition.
- **Training-time metrics:** ICL score, prefix-matching and copying scores per head, per-token-loss PCA trajectories, and loss bumps. All are cheap per-checkpoint observability signals.

## Limitations / critiques
- Evidence for large models is correlational. Later work shows ICL can also be carried by other mechanisms, and that induction heads can be transient (they form and then fade) in some settings.
- The ICL score is a coarse proxy for "in-context learning".
- The checkpoints of the Anthropic models are not public. Replication relies on Pythia/OLMo.

## Connections
- **Developmental Landscape of ICL (Hoogland et al., 2024):** finds the same stage (previous-token heads, then induction heads) with the LLC, a geometric progress measure.
- **Pythia (Biderman et al., 2023):** public checkpoints where the induction bump is reproducible.
- **Grokking progress measures (Nanda et al., 2023):** the same idea of circuit-based progress measures, applied to algorithmic tasks.
- **Sudden Drops in the Loss (Chen et al., 2024):** an analogous abrupt structure (syntactic attention) in MLMs.
- **Seed (Voita et al., 2019):** the LM objective's "forget the current token, predict the future" profile is what induction heads serve.

## Open questions / ideas
- Does the phase change produce a measurable *jump in mutual information* between the residual stream and distant context tokens, and is it followed by compression of local-token information?
- **Experiment (Pythia):** On Pythia-160M checkpoints at steps 0–10k (dense, log-spaced plus every 1k), compute per head the prefix-matching and copying scores, and per layer an InfoNCE / MINE lower bound on $I(h^{(\ell)}_t; x_{t-k})$ for $k\in\{1, 2, 64, 256\}$. Test whether the long-range MI rises sharply at the same step as the induction bump in the loss, and whether short-range ($k=1$) MI in upper layers falls afterwards, which would be an LM-style bottleneck forming in real time.
