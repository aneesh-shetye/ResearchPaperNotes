# Estimating Information Flow in Deep Neural Networks

**Authors:** Ziv Goldfeld, Ewout van den Berg, Kristjan Greenewald, Igor Melnyk, Nam Nguyen, Brian Kingsbury, Yury Polyanskiy · **Venue / Year:** ICML 2019 (PMLR 97:2299–2308) · **Link:** [arXiv:1810.05728](https://arxiv.org/abs/1810.05728)
**Theme:** IB foundations & estimating information in deep nets · **Tags:** `MI-estimation` `noisy-DNN` `clustering` `compression-phase` `differential-entropy`

## TL;DR
In deterministic networks with continuous inputs, $I(X;T_\ell)$ is vacuous: infinite, or constant and independent of the weights. The paper makes MI meaningful by studying **noisy DNNs**, where Gaussian noise is added to every neuron. It develops a rigorous estimator of $I(X;T_\ell)$ for that model with convergence guarantees. With this tool, "compression" of $I(X;T_\ell)$ is shown to be driven by **geometric clustering** of hidden representations. The binning-based compression reported earlier for deterministic nets actually measures this clustering, not information.

## Why it matters for this store
It is the most direct answer to the question of what an information-plane plot of a deterministic network actually measures. The seed paper (Voita et al., 2019) estimates MI by $k$-means clustering of token representations, so by Goldfeld et al.'s analysis its curves are best read as **how tokens cluster across layers** (relative to the input/output token), a geometry measure tied to the objective. That remains interesting, but it should be named correctly.

## Problem & setup
- Feed-forward networks (tanh and ReLU), including the Shwartz-Ziv & Tishby synthetic task and MNIST-scale experiments.
- **Noisy DNN model:** each layer output $T_\ell = S_\ell + Z_\ell$ with $S_\ell = f_\ell(T_{\ell-1})$ and $Z_\ell \sim \mathcal N(0,\beta^2 I)$ independent. Noise is kept during training and testing, so the network *is* this stochastic channel.

## Method
**MI decomposition.** For a noisy layer,
$$
I(X;T_\ell) = h(T_\ell) - h(T_\ell\mid X)
= h(S_\ell + Z_\ell) - \int h(S_\ell + Z_\ell \mid X=x)\,dP_X(x).
$$
Both terms are differential entropies of **Gaussian-convolved** distributions: $h(P * \mathcal N_\beta)$.

**Estimator ("sample propagation").** Given i.i.d. samples $s_1,\dots,s_n$ of $S_\ell$, estimate $h(P*\mathcal N_\beta)$ by the entropy of the Gaussian mixture $\frac1n\sum_i \mathcal N(s_i,\beta^2 I)$ (computed by Monte Carlo). The conditional term is estimated the same way by propagating each input through the earlier noisy layers. They prove the estimator converges with a near-parametric rate in $n$ (constants depend exponentially on dimension) and show it is minimax-optimal in a suitable sense, which is much better than generic nonparametric estimators in high dimension.

**Interpretation via AWGN channel.** $I(X;T_\ell)$ is the rate of an additive-white-Gaussian-noise channel with input distribution $P_{S_\ell}$. If representations of different inputs move into tight, well-separated clusters (at scale $\gg\beta$), the channel output identifies only the cluster, so $I(X;T_\ell)\approx\log(\#\text{clusters})$, which is lower than when points are spread out. Compression therefore corresponds to **clustering**.

## Key findings
- Deterministic DNNs: true $I(X;T)$ is vacuous (constant/infinite), so any observed "compression" is an estimator artefact.
- Noisy DNNs: $I(X;T_\ell)$ does exhibit compression phases. Its rise and fall track **clustering of same-class representations**, as confirmed by visualising representations and by clustering measures.
- Binning MI on deterministic nets closely tracks the same clustering, which explains the earlier observations (and their dependence on tanh saturation, consistent with Saxe et al., 2018).
- Clustering can be measured directly with geometric tools, without information-theoretic estimation.
- Compression/clustering and generalisation are not shown to be causally linked.

## Information-bottleneck lens
The bottleneck is made physical by noise: each layer is a noisy channel with finite capacity. Compression means mapping many inputs into the same noise-resolvable region, i.e. **task-driven clustering** (same class → same cluster). What is preserved is the identity of the cluster, which the training target defines. Measured during training (dynamics) and applicable to a trained model at inference.

## Limitations / critiques
- The noisy-DNN model is not how standard networks (or LLMs) are trained. Applying it post hoc to a deterministic model requires choosing $\beta$, which sets the resolution.
- Constants scale exponentially with dimension, so wide layers remain challenging. Experiments are small.
- The result *dissolves* rather than settles the IB generalisation claim. It does not give a positive theory of when clustering helps.

## Connections
- **Opening the Black Box of Deep Neural Networks via Information** (Shwartz-Ziv & Tishby, 2017): its compression is reinterpreted as clustering.
- **On the Information Bottleneck Theory of Deep Learning** (Saxe et al., 2018) gives an independent critique and also uses noise-based estimators.
- **MINE** (Belghazi et al., 2018) is a learned alternative estimator. **A Theory of Usable Information** (Xu et al., 2020) sidesteps Shannon MI.
- **Seed:** Voita et al. (2019) use $k$-means-based MI. Goldfeld et al. imply these curves quantify clustering structure relative to input/output tokens.

## Open questions / ideas
- Apply noise-injection MI (with $\beta$ matched to the residual-stream scale after LayerNorm) to LLM layers. Do the seed paper's LM vs. MLM vs. MT trends survive?
- Track token-representation clustering metrics (e.g. by token identity vs. next-token identity) across LLM checkpoints as a cheap observability proxy.
