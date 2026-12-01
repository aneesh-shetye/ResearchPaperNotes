# On the Information Bottleneck Theory of Deep Learning

**Authors:** Andrew M. Saxe, Yamini Bansal, Joel Dapello, Madhu Advani, Artemy Kolchinsky, Brendan D. Tracey, David D. Cox · **Venue / Year:** ICLR 2018 (journal version: J. Stat. Mech. 2019, 124020) · **Link:** [OpenReview ry_WPG-A-](https://openreview.net/forum?id=ry_WPG-A-)
**Theme:** IB foundations & estimating information in deep nets · **Tags:** `compression-phase` `critique` `activation-functions` `deep-linear-networks` `MI-estimation`

## TL;DR
A careful re-examination of the "fitting then compression" story of Shwartz-Ziv & Tishby (2017). Compression in the information plane depends on the **nonlinearity**: double-sided saturating tanh units show it, ReLU networks generally do not. No clear causal link is found between compression and generalisation. Compression is not caused by SGD noise, since full-batch gradient descent gives similar dynamics. When inputs contain task-relevant and task-irrelevant parts, the irrelevant information *is* compressed, but *concurrently* with fitting, while total information about the input can still rise.

## Why it matters for this store
It is the key methodological warning for anyone reading information-plane plots, **including the seed paper** (Voita et al., 2019), whose MI estimates also come from discretising deterministic representations. It also gives the more defensible version of the IB claim, task-irrelevant subspaces get compressed, which is the form most relevant to "objective-dependent compression" in LLMs.

## Problem & setup
- Replicates the Shwartz-Ziv & Tishby synthetic task and network with tanh vs. ReLU hidden units. Also uses MNIST.
- **Deep linear networks** in a student–teacher setting, where the MI between input and (noisy) hidden layers can be computed exactly, and generalisation dynamics are analytically understood.
- Compares SGD with full-batch GD.
- A task with designed relevant and irrelevant input dimensions.

## Method
**Two MI estimators** for deterministic networks:
1. *Binning* (as in Shwartz-Ziv & Tishby).
2. *Kernel density / noise-based upper bound* (Kolchinsky & Tracey): treat the hidden layer as $T = h(X) + \epsilon$ with $\epsilon\sim\mathcal N(0,\sigma^2 I)$, so the layer's distribution is a Gaussian mixture over training points, and bound
$$
I(X;T) = H(T) - H(T\mid X), \quad H(T\mid X) = \tfrac{d}{2}\log(2\pi e\sigma^2),
$$
with $H(T)$ upper-bounded by a pairwise-distance (KL-based) estimator over mixture components.

**Analytic linear case.** For $T = W X + \epsilon$ with Gaussian $X$,
$$
I(X;T) = \tfrac12 \log\det\!\Big(I + \tfrac{1}{\sigma^2} W \Sigma_X W^\top\Big),
$$
which can be tracked exactly through training and compared with the train/test error.

**Saturation argument.** For a single tanh unit, as weights grow during training the pre-activations push into saturation. The binned output concentrates in the extreme bins, so the entropy (= binned "MI") drops. ReLU outputs are not bounded, so the same growth does not reduce entropy.

## Key findings
- **Compression depends on the nonlinearity:** tanh networks show the compression phase. ReLU networks (and linear ones) generally show no compression, or monotone increase of $I(X;T)$.
- **Generalisation without compression:** deep linear networks generalise (with the expected overfitting/generalisation dynamics) without any compression. Compression is neither necessary nor indicative of generalisation in their experiments.
- **Not SGD-noise driven:** full-batch GD yields qualitatively similar information-plane trajectories, so stochasticity is not the cause.
- **Relevant vs. irrelevant input:** information about task-irrelevant dimensions is compressed, *simultaneously* with fitting, even though overall $I(X;T)$ may increase.

## Information-bottleneck lens
The bottleneck is reframed. "Compression" seen with binning is largely saturation geometry. The meaningful bottleneck is **selective**: discarding irrelevant directions while relevant information grows. This is close to the seed paper's MT-vs-LM contrast, where the *relevant* part is defined by the objective. Measurements are made during training.

## Limitations / critiques
- Results are on small networks and MNIST-scale data. Transformers and LLMs are not studied.
- The noise-based estimator depends on the chosen noise variance $\sigma^2$. Results can change with $\sigma$ (Goldfeld et al. later make noise part of the model).
- Tishby and co-authors disputed parts of the critique (e.g. estimator choices). The debate was not fully settled by this paper.

## Connections
- **Opening the Black Box of Deep Neural Networks via Information** (Shwartz-Ziv & Tishby, 2017) is the paper being re-examined.
- **Estimating Information Flow in Deep Neural Networks** (Goldfeld et al., 2019) provides a principled noisy-network estimator and explains compression as clustering.
- **A Theory of Usable Information** (Xu et al., 2020) and **MINE** (Belghazi et al., 2018) offer alternative estimators.
- **How Does Information Bottleneck Help Deep Learning?** (Kawaguchi et al., 2023) revisits the generalisation link with the *conditional* quantity $I(X;Z\mid Y)$, which aligns with "compress the irrelevant part" found here.
- **Seed:** Voita et al. (2019) use $k$-means discretisation, so the warnings about estimator artefacts apply. Their objective comparison is still valid as a *relative* comparison under a fixed estimator.

## Open questions / ideas
- In Transformers (GELU/SwiGLU, LayerNorm, residual stream), is any information-plane "compression" a LayerNorm/saturation artefact or genuine selective forgetting?
- Design an LLM probe that separately tracks information about objective-relevant vs. objective-irrelevant features (e.g. current-token identity in an LM) across training checkpoints.
