# Critical Learning Periods in Deep Networks

**Authors:** Alessandro Achille, Matteo Rovere, Stefano Soatto · **Venue / Year:** ICLR 2019 (the arXiv version is titled "Critical Learning Periods in Deep *Neural* Networks") · **Link:** [arXiv:1711.08856](https://arxiv.org/abs/1711.08856)
**Theme:** Observability during training · **Tags:** `critical-periods` `Fisher-information` `information-plasticity` `compression` `CNN`

## TL;DR
Deep networks, like animals, have *critical periods*. A sensory deficit applied early in training (for example blurred images) causes lasting damage that later training on clean data cannot fix, while the same deficit applied later does little harm. The authors track the trace of the Fisher Information Matrix (FIM) of the weights and find that "information in the weights" rises fast early in training and then falls. They call this falling phase a loss of *Information Plasticity*, and it matches the end of the critical period.

## Why it matters for this store
This is the main *training-time* information-theoretic account of a fitting → compression trajectory. Here the compression is measured in the **weights** (through Fisher information), not in activations. The seed paper (Voita et al., 2019) reads compression off **token representations** at the end of training. Achille et al. say *when* that compression locks in and suggest it is driven by optimisation dynamics (SGD noise, learning rate), not only by the objective. For LLMs, this raises the question of whether early pretraining sets a representational bottleneck that later data cannot reshape.

## Problem & setup
- **Models / data:** Mostly image classifiers (e.g. ResNet / All-CNN on CIFAR-10), with fully connected networks for some analyses.
- **Deficit protocol:** Train with corrupted input (blurred images) for the first $t_0$ epochs, then switch to clean data and train to convergence. Measure final test accuracy against $t_0$. Also apply short "windows" of deficit starting at different epochs to map sensitivity over time.
- **Control deficits:** High-level changes such as vertical flips or label permutation, which turn out *not* to cause lasting damage, compared with low-level deficits (blur) that do.

## Method
The network's sensitivity to weight perturbations is measured with the FIM:
$$F(w) = \mathbb{E}_{x\sim \hat p}\,\mathbb{E}_{y\sim p_w(y\mid x)}\big[\nabla_w \log p_w(y\mid x)\,\nabla_w \log p_w(y\mid x)^\top\big].$$
$\operatorname{tr}F$ is used as a proxy for how much information about the training set the weights hold. It is linked to a PAC-Bayes / KL view in which the information in the weights is $\mathrm{KL}(Q(w\mid\mathcal D)\,\|\,P(w))$; for a Gaussian posterior around the optimum this is governed by the curvature that the FIM measures. Per-layer FIM traces give an "effective connectivity" map that shows which layers are still plastic.

## Key findings
- **Critical period:** Removing the blur deficit early gives almost full recovery. Removing it after a certain point leaves a permanent accuracy deficit, and a deficit applied only late does almost no harm. The sensitivity window lies in the early epochs.
- **Fisher trajectory:** $\operatorname{tr}F$ **rises sharply early in training and then declines** while training accuracy keeps improving. The peak lines up with the critical period.
- **Layer-wise plasticity:** During the deficit, the connectivity pattern across layers gets "locked in", and later clean data does not rebuild it.
- **Optimisation matters:** The critical period depends on learning-rate schedule and weight decay. This is consistent with SGD noise driving the compression ("forgetting") phase.
- High-level deficits (flipping, label permutation) do not produce comparable permanent damage. Low-level statistics matter most early.

## Information-bottleneck lens
- **Fitting → compression observed?** Yes, in the weights: memorisation and fitting first (Fisher rising), then compression or forgetting (Fisher falling) while performance keeps improving. This matches the two-phase story of Shwartz-Ziv & Tishby (2017), but it is measured in a way that does not rely on binned activation MI estimators.
- **Where is the bottleneck?** In *weight space*: the information the weights hold about the data. The authors argue that this bounds the information that representations can keep about nuisances (their companion work on invariance and disentanglement).
- **Training-time metrics:** per-layer $\operatorname{tr}F$, and deficit-and-recovery curves.

## Limitations / critiques
- Mostly small vision models. The deficit design has no obvious equivalent in LLM pretraining (it is closest to an early data-distribution shift, such as code-only or shuffled-token data early on).
- $\operatorname{tr}F$ is a coarse scalar that depends on parametrisation. Its link to "information" relies on Gaussian / PAC-Bayes assumptions.
- It is correlational: the Fisher peak and the critical window coincide, but causation is argued, not proven.

## Connections
- **Seed (Voita et al., 2019):** Gives a mechanism (early locking of plasticity) for why the objective decides the final layer-wise information profile.
- **Information-theoretic progress measures for grokking (Clauw et al., 2024):** another info-theoretic phase decomposition; its final "decoupling for compression" phase resembles the falling-Fisher phase here.
- **Developmental Landscape of ICL (Hoogland et al., 2024):** the LLC is another geometric "effective complexity" of the weights, measured over training.
- **Sudden Drops in the Loss (Chen et al., 2024):** briefly suppressing a structure *early* changes the final model, a language-model analogue of a critical period.

## Open questions / ideas
- Do LLMs have critical periods for particular skills (syntax, multilinguality, code)? Does data-mixture curriculum early in pretraining have outsized permanent effects?
- **Experiment (Pythia / OLMo):** Estimate per-layer empirical-Fisher traces (or Hutchinson estimates of the Gauss–Newton trace) on a fixed 1k-sequence batch at each Pythia-410M checkpoint. Look for a rise-then-fall and line its peak up with the induction-head bump (Olsson et al., 2022). Then use OLMo's open training code to resume from early, middle and late checkpoints under a temporary "deficit" (token-shuffled or code-only data for N steps), and measure whether the final perplexity or BLiMP gap closes. This maps an LLM critical period.
