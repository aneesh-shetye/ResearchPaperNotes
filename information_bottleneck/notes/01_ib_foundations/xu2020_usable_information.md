# A Theory of Usable Information Under Computational Constraints

**Authors:** Yilun Xu, Shengjia Zhao, Jiaming Song, Russell Stewart, Stefano Ermon · **Venue / Year:** ICLR 2020 · **Link:** [arXiv:2002.10689](https://arxiv.org/abs/2002.10689)
**Theme:** IB foundations & estimating information in deep nets · **Tags:** `V-information` `usable-information` `probing` `data-processing-inequality` `PAC-bounds`

## TL;DR
Shannon MI ignores whether information can actually be *extracted* by a computationally bounded observer. The paper defines **predictive $\mathcal V$-information**, the information about $Y$ that a predictor family $\mathcal V$ can extract from $X$. Unlike Shannon MI it can be **created by computation**, so it violates the data-processing inequality, which matches the intuition that, for example, decryption or a deep network's layers can make information more usable. It reduces to Shannon MI for an unrestricted family, has PAC-style estimation guarantees in high dimension, and outperforms MI-based methods in structure learning and fair representation learning.

## Why it matters for this store
It resolves a puzzle that runs through the IB literature. By the DPI, layers can only *lose* Shannon information about the input, yet deep representations clearly make task information *more accessible*. $\mathcal V$-information is the formal basis for **probing** (a probe of class $\mathcal V$ measures usable information at a layer), and so for reinterpreting seed-paper-style analyses (Voita et al., 2019) in terms of what a *bounded reader* can decode from each layer. Voita & Titov's MDL probing and later "pointwise $\mathcal V$-information" work build on this idea.

## Problem & setup
- Random variables $X$, $Y$. Predictive family $\mathcal V \subseteq \Omega = \{f: \mathcal X\cup\{\varnothing\}\to\mathcal P(\mathcal Y)\}$, where $f[\varnothing]$ predicts $Y$ with no side information.
- $\mathcal V$ must satisfy **optional ignorance**: for any $f\in\mathcal V$ there is $f'\in\mathcal V$ that ignores $x$ and uses $f[\varnothing]$, so having $X$ can never hurt.
- Applications: Chow–Liu-style structure learning (including gene-regulatory-network inference), video frame ordering, and fair representation learning.

## Method
**Predictive conditional $\mathcal V$-entropy:**
$$
H_{\mathcal V}(Y\mid X) = \inf_{f\in\mathcal V} \mathbb E_{x,y\sim P}\big[-\log f[x](y)\big],
\qquad
H_{\mathcal V}(Y\mid\varnothing) = \inf_{f\in\mathcal V} \mathbb E_{y\sim P}\big[-\log f[\varnothing](y)\big].
$$

**Predictive $\mathcal V$-information:**
$$
I_{\mathcal V}(X\to Y) = H_{\mathcal V}(Y\mid\varnothing) - H_{\mathcal V}(Y\mid X).
$$

Properties:
- **Non-negativity**, and $I_{\mathcal V}(X\to Y)=0$ if $X\perp Y$.
- **Monotonic in $\mathcal V$**: larger families extract more. For $\mathcal V=\Omega$ it equals Shannon $I(X;Y)$.
- **Asymmetric** ($X\to Y$ vs. $Y\to X$ can differ).
- **Can violate the DPI**: $I_{\mathcal V}(t(X)\to Y)$ may exceed $I_{\mathcal V}(X\to Y)$ for a transformation $t$.
- Special cases recover known quantities. For example, with linear-Gaussian families it relates to the coefficient of determination $R^2$.

**Estimation.** Replace expectations by empirical averages and the infimum by training within $\mathcal V$. They give PAC bounds on estimation error in terms of the Rademacher complexity of $\mathcal V$, which avoids the exponential-in-dimension sample complexity of nonparametric Shannon MI estimators.

## Key findings
- A principled information measure that accounts for computational/modelling limits and admits finite-sample guarantees.
- Shows why "information can be created by processing" (e.g. encryption/decryption): computation transforms unusable information into usable information.
- Empirically, $\mathcal V$-information-based structure learning and fairness objectives work better than Shannon-MI-based counterparts in high-dimensional settings (qualitative summary of their experiments).

## Information-bottleneck lens
It gives a **usable-information bottleneck**: a layer may retain Shannon information (it cannot gain it) while changing how much is *usable* by a simple reader. Under this lens, "compression" vs. "construction" along depth both become measurable. For LMs, upper layers make next-token information linearly decodable. In the seed paper's LM result, information about the input token becomes *less usable* while next-token information becomes *more usable*. The measure applies to frozen models at inference (probing), and also across training checkpoints.

## Limitations / critiques
- Results depend on the choice of $\mathcal V$: different probe families give different numbers, and comparisons need a fixed, justified family.
- Optimisation is approximate. The estimate is only as good as training within $\mathcal V$, and finite-data effects can bias it.
- Not a drop-in replacement for IB as a *training* objective in all settings, because the minimisation of $\mathcal V$-information inside a Lagrangian is a min–max problem.

## Connections
- **The Information Bottleneck Method** (Tishby et al., 1999) and **Deep Learning and the Information Bottleneck Principle** (Tishby & Zaslavsky, 2015) rely on Shannon MI and the DPI, which $\mathcal V$-information relaxes.
- **Estimating Information Flow in Deep Neural Networks** (Goldfeld et al., 2019) shows Shannon MI is vacuous for deterministic nets. $\mathcal V$-information remains meaningful there.
- **MINE** (Belghazi et al., 2018) estimates Shannon MI with a neural critic, which in practice also reflects the critic's capacity, an implicit $\mathcal V$.
- **Seed:** Voita et al. (2019) and their follow-up MDL probing are naturally framed as usable information per layer, under a given objective.

## Open questions / ideas
- Track $\mathcal V$-information (linear and small-MLP probes) of current token, next token and task labels across layers and checkpoints of an LLM. This is a usable-information "information plane" for observability.
- Does fine-tuning for a downstream task change Shannon content or only usability (re-encoding information into probe-accessible form)?
