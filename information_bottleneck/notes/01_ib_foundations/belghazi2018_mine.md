# MINE: Mutual Information Neural Estimation

**Authors:** Mohamed Ishmael Belghazi, Aristide Baratin, Sai Rajeswar, Sherjil Ozair, Yoshua Bengio, Aaron Courville, R Devon Hjelm · **Venue / Year:** ICML 2018 (PMLR 80:531–540) · **Link:** [arXiv:1801.04062](https://arxiv.org/abs/1801.04062)
**Theme:** IB foundations & estimating information in deep nets · **Tags:** `MI-estimation` `Donsker-Varadhan` `neural-estimator` `continuous-IB` `variational-bounds`

## TL;DR
Estimates the mutual information between high-dimensional continuous variables by training a neural network "statistics network" $T_\theta$ to maximise the Donsker–Varadhan (DV) lower bound on the KL divergence between the joint distribution and the product of marginals. The estimator scales linearly in dimension and sample size, is trainable by back-propagation, and is strongly consistent. It is used both to *measure* MI and as a differentiable term to *maximise or minimise* MI, including a continuous-variable Information Bottleneck and reducing mode collapse in GANs.

## Why it matters for this store
(Added paper.) Most IB analyses of deep nets need an MI estimator for continuous, high-dimensional representations. MINE and its descendants (InfoNCE-style bounds) are the standard neural tool for this, and the obvious alternative to the discretisation used by Shwartz-Ziv & Tishby (2017) and the seed paper (Voita et al., 2019). Its known limitations (variance, bias, upper limits on what lower bounds can certify) define what an LLM-scale information-plane study can and cannot claim.

## Problem & setup
- Variables $X$, $Z$ with joint $P_{XZ}$ and marginals $P_X$, $P_Z$, observed only through samples.
- $I(X;Z) = D_{\mathrm{KL}}(P_{XZ}\,\|\,P_X\otimes P_Z)$.
- Applications: (i) synthetic Gaussian benchmarks, (ii) maximising MI to fight GAN mode collapse and improve bidirectional adversarial inference, (iii) IB on MNIST with MINE as the information term.

## Method
**Donsker–Varadhan representation.** For any class of functions $T:\mathcal X\times\mathcal Z\to\mathbb R$,
$$
I(X;Z) \;\ge\; \sup_{\theta}\; \mathbb E_{P_{XZ}}\big[T_\theta\big] \;-\; \log \mathbb E_{P_X\otimes P_Z}\big[e^{T_\theta}\big] \;=:\; I_\Theta(X;Z),
$$
with equality when $T$ ranges over all functions (optimum $T^*=\log\frac{dP_{XZ}}{dP_X\otimes P_Z}+c$). A weaker $f$-divergence (NWJ-type) bound $\mathbb E_{P}[T]-\mathbb E_{Q}[e^{T-1}]$ is also discussed. The DV bound is tighter for any fixed $T$.

**Estimation.** Samples from the joint are paired $(x_i,z_i)$. Samples from the product of marginals are obtained by shuffling $z$ across the batch. Gradient ascent on $\widehat{I}_\Theta$ uses a **bias-corrected gradient**: the denominator $\mathbb E[e^{T}]$ in the gradient of the log term is replaced by an exponential moving average, which reduces bias from mini-batching.

**Theory.** Strong consistency (estimate → true MI as the network class and samples grow) and sample-complexity bounds under regularity assumptions.

**IB use.** Replace an intractable $I(X;Z)$ in an IB Lagrangian with a MINE estimate (or the relevant term), allowing deterministic or stochastic continuous encoders.

## Key findings
- MINE tracks true MI accurately on Gaussian benchmarks in moderate dimensions, improving on nonparametric estimators (e.g. KSG) as dimension grows (qualitative).
- As an MI-maximisation regulariser, it reduces mode collapse in GANs and improves inference in bidirectional models.
- As an IB term on MNIST, it is competitive with or better than the variational IB baseline in their comparisons (qualitative).

## Information-bottleneck lens
MINE is an **instrument**, not a bottleneck. It makes the axes of the information plane estimable for continuous representations at training or inference time. It can be attached post hoc to frozen layers, which makes it an observability tool, or used inside the IB objective. In practice the critic's capacity acts as an implicit $\mathcal V$ (cf. Xu et al., 2020), so measured MI partly reflects *usable* information.

## Limitations / critiques
- **High variance and bias**, especially when true MI is large. Later analyses (Poole et al., 2019, "On Variational Bounds of Mutual Information"; McAllester & Stratos, 2020) show that distribution-free high-confidence lower bounds cannot exceed roughly $O(\log N)$ for $N$ samples. Large MI values (common for deep representations) cannot be certified.
- For deterministic encoders of continuous inputs, true MI is infinite (Goldfeld et al., 2019). MINE then returns a finite number governed by critic capacity and optimisation, not by true MI.
- Sensitive to critic architecture, learning rate and batch size, so comparisons across layers/models need care.

## Connections
- **The Information Bottleneck Method** (Tishby et al., 1999): MINE enables its continuous version.
- **Deep Variational Information Bottleneck** (Alemi et al., 2017): an alternative that bounds rate from above with a prior. MINE bounds MI from below.
- **Estimating Information Flow in Deep Neural Networks** (Goldfeld et al., 2019): a rigorous estimator for noisy nets. Both answer "how to measure $I(X;T)$".
- **A Theory of Usable Information** (Xu et al., 2020): explains why critic-limited estimates behave like usable information.
- **Seed:** Voita et al. (2019) could in principle replace $k$-means discretisation with MINE-style estimators, but the bounds' saturation at large MI is a real obstacle for token-identity information (vocabulary-sized entropy).

## Open questions / ideas
- Compare $k$-means MI (seed paper), MINE/InfoNCE, and linear/MLP $\mathcal V$-information on the same LLM layers. Which qualitative trends are estimator-invariant?
- Cheap online MI critics as training-time monitors in LLM pretraining.
