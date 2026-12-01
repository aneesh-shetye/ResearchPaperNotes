# Deep Variational Information Bottleneck

**Authors:** Alexander A. Alemi, Ian Fischer, Joshua V. Dillon, Kevin Murphy · **Venue / Year:** ICLR 2017 · **Link:** [arXiv:1612.00410](https://arxiv.org/abs/1612.00410)
**Theme:** IB foundations & estimating information in deep nets · **Tags:** `VIB` `variational-bounds` `reparameterization` `regularization` `adversarial-robustness`

## TL;DR
Makes the IB objective trainable for deep networks. A variational lower bound on $I(Z;Y)$ and an upper bound on $I(Z;X)$ turn the IB Lagrangian into a loss that resembles a VAE: cross-entropy plus a $\beta$-weighted KL from a stochastic encoder to a fixed prior. VIB-trained classifiers generalise better than several other regularisers and are more robust to adversarial examples.

## Why it matters for this store
The seed paper (Voita et al., 2019) *diagnoses* bottlenecks that arise implicitly from an objective. VIB is the canonical way to *impose* one explicitly with a dial ($\beta$). It is the basis of most "IB layer" methods in NLP (e.g. VIB fine-tuning of pretrained LMs, VIB-based probing and rationale extraction). Its KL term also gives a cheap, built-in **observable**: an upper bound on rate that can be logged during training and inference.

## Problem & setup
- Supervised classification with input $X$, label $Y$, stochastic encoder $p_\theta(z\mid x)$ (a neural net outputting Gaussian mean and covariance), decoder $q_\phi(y\mid z)$.
- Experiments: MNIST (including permutation-invariant MLPs) and ImageNet using a pretrained image model's features as input to the VIB head. Adversarial robustness evaluated against standard attacks.

## Method
IB objective (maximisation form):
$$
\max_{\theta}\; I(Z;Y;\theta) - \beta\, I(Z;X;\theta).
$$

**Lower bound on relevance** (replace the intractable $p(y\mid z)$ by decoder $q(y\mid z)$):
$$
I(Z;Y) \;\ge\; \int p(x,y)\,p(z\mid x)\,\log q(y\mid z)\,dx\,dy\,dz \;+\; H(Y).
$$

**Upper bound on rate** (replace the marginal $p(z)$ by a fixed prior $r(z)$, e.g. $\mathcal N(0,I)$):
$$
I(Z;X) \;\le\; \int p(x)\,p(z\mid x)\,\log\frac{p(z\mid x)}{r(z)}\,dx\,dz \;=\; \mathbb E_{x}\,D_{\mathrm{KL}}\!\big[p(z\mid x)\,\|\,r(z)\big].
$$

Combining these gives the empirical VIB loss (reparameterised $z=f(x,\epsilon)$):
$$
J_{\mathrm{IB}} = \frac{1}{N}\sum_{n=1}^{N} \mathbb E_{\epsilon}\big[-\log q(y_n\mid f(x_n,\epsilon))\big] + \beta\, D_{\mathrm{KL}}\big[p(Z\mid x_n)\,\|\,r(Z)\big].
$$
At test time predictions can average over several samples of $z$.

## Key findings
- VIB-regularised classifiers match or beat other regularisers (e.g. dropout, label smoothing, confidence penalty) on test error in their MNIST comparisons.
- Sweeping $\beta$ traces an empirical information plane (upper-bound rate vs. lower-bound relevance). Intermediate $\beta$ gives the best generalisation, and very large $\beta$ collapses the representation.
- VIB models are noticeably **more robust to adversarial perturbations** than deterministic baselines, with robustness depending on $\beta$.
- The approach scales to ImageNet when applied on top of pretrained features.
- (Exact error rates and $\beta$ values are in the paper. They are not reproduced here.)

## Information-bottleneck lens
The bottleneck is an **explicit stochastic layer $Z$** whose rate is controlled by $\beta$. What is preserved is set by the supervised target $Y$. In the seed paper's terms, choosing the loss sets what $Z$ keeps about the token. Because the encoder is stochastic, $I(X;Z)$ is finite and well defined, which avoids the deterministic-net pathology raised by Saxe et al. (2018). The KL term is measurable during training *and* at inference, per example, as an "information cost" of each input.

## Limitations / critiques
- Both bounds can be loose. The reported "information" is a bound, not an estimate. Tightness depends on prior $r(z)$ and decoder capacity.
- Gaussian encoders with fixed priors restrict the families of bottlenecks. Later work explores learned priors and alternative bounds.
- The rate term is an upper bound, so the empirical information plane may misrepresent true compression.
- Adversarial robustness gains were evaluated against attacks of the time. Adaptive attacks may reduce them.

## Connections
- **The Information Bottleneck Method** (Tishby et al., 1999) is the objective being approximated.
- **Emergence of Invariance and Disentanglement** (Achille & Soatto, 2018) relates activation-level IB (as here) to an IB on the weights, and builds on the closely related Information Dropout.
- **MINE** (Belghazi et al., 2018) gives an alternative, discriminator-based MI estimate that can be used for IB in continuous settings.
- **How Does Information Bottleneck Help Deep Learning?** (Kawaguchi et al., 2023) gives generalisation guarantees that motivate VIB-style regularisers.
- **Seed:** Voita et al. (2019) observe implicit, objective-induced bottlenecks. VIB offers a controlled way to create one and compare.

## Open questions / ideas
- Insert a VIB layer at different depths of a pretrained LM and fine-tune for different downstream tasks. Does the per-token KL reveal which tokens/layers are compressed for which task?
- Use the per-example KL at inference as an observability signal (e.g. for OOD detection or uncertainty) in LLMs.
