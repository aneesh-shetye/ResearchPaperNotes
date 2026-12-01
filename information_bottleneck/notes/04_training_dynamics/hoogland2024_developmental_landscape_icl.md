# The Developmental Landscape of In-Context Learning

**Authors:** Jesse Hoogland, George Wang, Matthew Farrugia-Roberts, Liam Carroll, Susan Wei, Daniel Murfet · **Venue / Year:** arXiv 2024 (v1). Later revised as *Loss Landscape Degeneracy and Stagewise Development in Transformers* (TMLR) · **Link:** [arXiv:2402.02364](https://arxiv.org/abs/2402.02364)
**Theme:** Observability during training · **Tags:** `singular-learning-theory` `LLC` `developmental-stages` `in-context-learning` `phase-transition`

## TL;DR
Transformer training breaks down into **discrete developmental stages**. The stages are found **without supervision** from (a) the **local learning coefficient (LLC)**, which measures how degenerate the loss landscape is in parameter space, and (b) "essential dynamics", a PCA of the model's outputs in function space. The stage boundaries are critical points of the LLC curve, and they line up with real changes in internal structure and behaviour. Examples are bigram learning, then multigram learning, then previous-token heads, then induction heads in a 2-layer language model, and similar stages in an in-context linear-regression model.

## Why it matters for this store
The LLC is a **task-agnostic, training-time complexity measure** of the model at a checkpoint. It can be read as the effective number of parameters, or the "description length" of the solution. In IB language it is a *weight-space* counterpart to $I(X;T)$: increases mean the model has taken on more complex structure, and decreases mean simplification or compression. It goes beyond the seed paper's end-of-training, activation-based MI picture by giving a principled way to mark **when** representations reorganise.

## Problem & setup
- **Language model:** a 2-layer attention-only transformer trained on natural text (a subset of the Pile), with dense checkpoints.
- **In-context linear regression (ICLR model):** a transformer trained to predict $y$ for a query $x$ from in-context $(x_i,y_i)$ pairs.
- **Goal:** detect stage boundaries automatically and check them against behavioural and mechanistic analyses.

## Method
From singular learning theory (Watanabe), near a local minimum $w^*$ the free energy behaves as $F_n \approx nL_n(w^*) + \lambda(w^*)\log n$, where $\lambda$ is the (local) learning coefficient. A regular model has $\lambda = d/2$; degenerate (singular) solutions have smaller $\lambda$. The LLC is estimated with SGLD sampling from a tempered posterior localised at $w^*$:
$$\hat\lambda(w^*) = n\beta\Big(\mathbb{E}^{\beta}_{w\mid w^*,\gamma}\big[L_n(w)\big] - L_n(w^*)\Big),\qquad \beta = 1/\log n,$$
where $\gamma$ sets the strength of a Gaussian localisation term around $w^*$.
- **Stage detection:** compute $\hat\lambda(w_t)$ along training and mark stage boundaries where the slope of $\hat\lambda(t)$ changes sign or flattens (plateaus).
- **Essential dynamics:** PCA of the model's outputs on a fixed dataset across checkpoints; cusps and turning points in the trajectory confirm the boundaries.
- **Validation:** per-stage behavioural metrics (bigram loss, ICL score) and structural metrics (prefix-matching scores for induction heads, attention patterns).

## Key findings
- **Language model (LM1–LM5):** stages correspond to learning **bigram** statistics, then common **n-grams / skip-grams**, then **previous-token heads**, then **induction heads** (the Olsson et al. phase change), and then convergence.
- **Linear regression (LR stages):** first the best *context-independent* predictor, then robust **in-context learning**, then **specialisation** to the pretraining task distribution, which includes stages where the LLC *decreases* (simplification).
- **Decreasing-LLC stages** exist: the model can become *less* complex while loss keeps falling. This is a weight-space analogue of compression.
- The LLC-based boundaries match the mechanistic stages without being told what to look for.

## Information-bottleneck lens
- **Fitting → compression observed?** Partly, and in an informative way. Most stages *increase* the LLC (the model takes on more structure: fitting), but some stages show **LLC decreasing** while loss improves, which is a form of compression or simplification. So the trajectory is *stagewise and non-monotone* rather than a single fitting-then-compression arc.
- **Where is the bottleneck?** In parameter-space degeneracy: lower $\lambda$ means fewer effective directions are constrained by the data, i.e. a more compressible solution (in an MDL sense, $\lambda\log n$ is the complexity term).
- **Training-time metrics:** $\hat\lambda(t)$, essential-dynamics PCA, and stage-specific behavioural and mechanistic probes.

## Limitations / critiques
- The models are small (2-layer, attention-only LM). LLC estimation is sensitive to SGLD hyperparameters ($\gamma$, step size, chain length).
- Theory assumes the model is near a local minimum, which is not strictly true mid-training.
- The paper was retitled and revised between versions; cite the version you used.

## Connections
- **Induction heads (Olsson et al., 2022):** the induction stage found here is the same phase change.
- **Grokking progress measures (Nanda et al., 2023)** and **Clauw et al. (2024):** other progress measures. The LLC is task-agnostic like O-information but lives in weight space.
- **Critical learning periods (Achille et al., 2019):** Fisher trace vs. LLC, two curvature-based measures of how much information the weights hold.
- **Pythia (Biderman et al., 2023):** where LLC estimation should be scaled up next.
- **Seed (Voita et al., 2019):** the LLC gives a complexity axis next to Voita's MI axis.

## Open questions / ideas
- Does the LLC of individual *layers* (refined, component-wise LLC; Wang et al., 2024/25) give a bottom-up "complexity profile" that matches Voita's per-layer MI profile?
- **Experiment (Pythia):** Estimate the LLC (via `devinterp`, with SGLD tuned on the final checkpoint) on Pythia-70M and -160M at ~40 checkpoints, both for the whole model and restricted to each layer's weights. Mark stage boundaries and compare them with (i) the induction-head bump and (ii) layer-wise InfoNCE estimates of $I(h^{(\ell)};x_t)$. Hypothesis: stages where the LLC falls coincide with upper layers discarding current-token information (Voita's LM-objective compression).
