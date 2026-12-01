# Opening the Black Box of Deep Neural Networks via Information

**Authors:** Ravid Shwartz-Ziv, Naftali Tishby · **Venue / Year:** arXiv preprint, 2017 · **Link:** [arXiv:1703.00810](https://arxiv.org/abs/1703.00810)
**Theme:** IB foundations & estimating information in deep nets · **Tags:** `information-plane` `training-dynamics` `compression-phase` `SGD` `binning-estimator`

## TL;DR
Puts the information-plane programme of Tishby & Zaslavsky (2015) into practice. It tracks $I(X;T)$ and $I(T;Y)$ for every hidden layer during training of small networks. It reports two distinct phases of SGD: a short **fitting / empirical-error-minimisation** phase in which both quantities grow, and a much longer **compression (representation)** phase in which $I(X;T)$ falls. It attributes compression to the noise-dominated, diffusion-like regime of SGD and reports that converged layers lie close to the IB bound.

## Why it matters for this store
It is the original **observability-during-training** experiment for information bottlenecks. Its claims (compression exists, it follows fitting, SGD noise drives it) are what Saxe et al. (2018) and Goldfeld et al. (2019) test. The seed paper (Voita et al., 2019) inherits both its picture and its main methodological weakness: MI estimated by discretising continuous activations (binning here, $k$-means clustering in Voita et al.).

## Problem & setup
- Small fully connected networks with saturating **tanh** hidden units (sigmoid output), trained with SGD on a synthetic binary classification task with a small, fully enumerable input space. This setup lets the joint distributions be computed over all inputs.
- Many independent runs (different initialisations / splits) are averaged so that trajectories in the information plane can be visualised.
- Training-set size is varied to study the effect on the trajectories.

## Method
**MI by binning.** Each neuron's activation range is discretised into equal-width bins. A layer's representation $T$ becomes a discrete variable, and with a uniform distribution over the finite input set:
$$
I(X;T) = H(T) - \underbrace{H(T\mid X)}_{=0\ \text{(deterministic)}} = H(T), \qquad
I(T;Y) = H(T) - H(T\mid Y),
$$
estimated from empirical frequencies of binned patterns.

**Gradient signal-to-noise analysis.** For each layer, the mean and standard deviation of the stochastic gradients across mini-batches are tracked. Phase 1 has large mean relative to fluctuation (high SNR, "drift"). Phase 2 has small mean and dominant fluctuation (low SNR, "diffusion"). The authors argue that the diffusion phase acts like adding noise to the weights, which maximises the entropy of the weights under the error constraint and thereby compresses representations.

## Key findings
- **Two phases:** a fast fitting phase (both $I(X;T)$ and $I(T;Y)$ rise) followed by a slow compression phase ($I(X;T)$ decreases, $I(T;Y)$ roughly stable) for most layers.
- The phase boundary coincides with the transition from high- to low-SNR gradients.
- Converged layers lie close to the theoretical IB bound for the task, consistent with each layer approximating an IB-optimal encoder for a particular $\beta$.
- Most training epochs are spent on compression. More hidden layers are reported to **shorten** the compression phase, suggesting a computational benefit of depth.
- With small training sets, compression continues past the point that helps and overfitting appears in the information plane.

## Information-bottleneck lens
Bottlenecks are the hidden layers. Compression is claimed to happen **in time during training**, after fitting, not only in depth. In this account it is the label $Y$ that determines what is preserved. Everything is measured during training on the training distribution. There is no inference-time analysis. For LLM observability, it is the template for "log the information-plane coordinates of each layer at checkpoints".

## Limitations / critiques
- **Estimator dependence.** For a deterministic net, binning measures the entropy of a quantised representation, not true MI. Saxe et al. (2018) show that the compression phase appears with double-saturating tanh but not with ReLU, and is sensitive to bin size.
- **Causality with SGD noise** is contested: Saxe et al. obtain similar dynamics with full-batch gradient descent.
- Goldfeld et al. (2019) show the binning "compression" tracks geometric **clustering** of representations.
- Tiny synthetic tasks. Scaling to realistic data and architectures is not demonstrated.
- The generalisation benefit of compression is asserted, not established.

## Connections
- **Deep Learning and the Information Bottleneck Principle** (Tishby & Zaslavsky, 2015) is the theoretical programme tested here.
- **On the Information Bottleneck Theory of Deep Learning** (Saxe et al., 2018) is the main rebuttal.
- **Estimating Information Flow in Deep Neural Networks** (Goldfeld et al., 2019) reinterprets the observed compression as clustering.
- **How Does Information Bottleneck Help Deep Learning?** (Kawaguchi et al., 2023) later puts the compression–generalisation link on firmer ground.
- **Seed:** Voita et al. (2019) show an LM-only "forget the input token" trajectory across *depth*. That is a compression pattern selected by the objective, measured with a similar discretisation estimator.

## Open questions / ideas
- Does a "compression phase" exist in LLM pretraining once MI is measured with an estimator robust to the critiques (noise injection, $\mathcal{V}$-information, MDL probes)?
- Can gradient-SNR transitions be logged cheaply during LLM training and correlated with representation changes (e.g. rising token-identity forgetting in upper layers)?
