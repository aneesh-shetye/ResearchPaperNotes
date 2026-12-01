# Emergence of Invariance and Disentanglement in Deep Representations

**Authors:** Alessandro Achille, Stefano Soatto · **Venue / Year:** Journal of Machine Learning Research 19(50):1–34, 2018 (arXiv v1, June 2017, titled "On the Emergence of Invariance and Disentangling in Deep Representations") · **Link:** [arXiv:1706.01350](https://arxiv.org/abs/1706.01350)
**Theme:** IB foundations & estimating information in deep nets · **Tags:** `invariance` `minimal-sufficient-representation` `information-in-weights` `PAC-Bayes` `flat-minima`

## TL;DR
Connects desirable properties of representations to information quantities. **Invariance to nuisances ⇔ minimality** of a sufficient representation. Stacking layers promotes minimality. The information the **weights** retain about the training set controls overfitting and bounds how invariant and disentangled the activations can be. Their proposed regulariser is an IB Lagrangian on the weights with a PAC-Bayes interpretation, and SGD is argued to implicitly bias toward low-information (flat) solutions.

## Why it matters for this store
It separates two bottlenecks that are often conflated: the one on **activations** (what a token representation keeps, as in the seed paper Voita et al., 2019) and the one on **weights** (what the model memorises about its training data). For LLMs both matter: the representation bottleneck shapes task-dependent features, and the weight bottleneck relates to memorisation vs. generalisation. The paper argues the second constrains the first.

## Problem & setup
- Data $x$, task $y$, nuisance $n$ (any variable that affects $x$ but not $y$: $I(n;y)=0$).
- Representation $z$ with Markov chain $y \to x \to z$.
- Definitions: $z$ is **sufficient** if $I(z;y)=I(x;y)$. It is **minimal** if $I(x;z)$ is smallest among sufficient representations. It is **invariant** to $n$ if $I(z;n)=0$.
- Experiments on image classification (e.g. CIFAR-10, including random-label variants) studying the effect of $\beta$ on fitting vs. memorisation.

## Method
**Invariance via minimality.** For a sufficient representation $z$ of $x$ and a nuisance $n$ independent of $y$, they show
$$
I(z;n) \;\le\; I(z;x) - I(x;y),
$$
so minimising $I(z;x)$ among sufficient representations squeezes out nuisance information. A deep network (a chain of layers) can achieve this progressively, and noise-injecting layers help.

**Information in the weights.** For training set $\mathcal D$ and weights $w$ drawn from a posterior $q(w\mid\mathcal D)$, they decompose the expected cross-entropy into an intrinsic error term, a term for the information the weights have about the true task, a KL term, and a harmful **overfitting** term $I(w;\mathcal D\mid\theta)$, the information about the dataset that does not generalise. To control it they propose the **IB Lagrangian for the weights**:
$$
\mathcal L(q(w\mid\mathcal D)) \;=\; H_{p,q}(\mathcal D\mid w) \;+\; \beta\, I(w;\mathcal D),
$$
which, with a Gaussian posterior and prior, takes the form of a (local-reparameterisation) variational / PAC-Bayes objective. They link $I(w;\mathcal D)$ to the flatness of the loss landscape (via Fisher/Hessian-based approximations), which connects SGD's preference for flat minima to low weight information.

**Bridge to activations.** They argue that a small $I(w;\mathcal D)$ leads to activations that are closer to minimal, and hence more invariant and disentangled.

## Key findings
- Invariance and minimality are formally linked. Depth plus noise helps achieve minimality.
- Information in the weights is the quantity that governs overfitting. Controlling it via $\beta$ produces a sharp **phase transition** between memorising and generalising regimes in their experiments (most clearly with random labels).
- Theoretical argument that SGD implicitly regularises weight information through bias toward flat minima.

## Information-bottleneck lens
There are **two bottlenecks**: (i) on activations $z$, which compresses nuisances while keeping $y$-relevant content, and (ii) on weights $w$, which compresses dataset-specific detail. What counts as nuisance is defined relative to the task $y$, so the bottleneck is task-dependent, the same message as the seed paper. Weight information is a training-time quantity. Activation invariance can be probed at inference.

## Limitations / critiques
- Several links (weights → activations, flatness → information) depend on approximations and assumptions (Gaussian posteriors, local quadratic loss), and flatness measures are reparameterisation-sensitive.
- Shannon information in deterministic weights or activations needs noise to be meaningful. The theory leans on stochastic weights/activations.
- Experiments are small-scale vision. LLM-scale validation is absent.

## Connections
- **The Information Bottleneck Method** (Tishby et al., 1999) supplies the minimal sufficient statistic view, extended here to weights.
- **Deep Variational Information Bottleneck** (Alemi et al., 2017) is an activation-level variational IB closely related to the authors' Information Dropout.
- **How Does Information Bottleneck Help Deep Learning?** (Kawaguchi et al., 2023) similarly couples a representation term ($I(X;Z\mid Y)$) with a term about encoder dependence on the training sample.
- **On the Information Bottleneck Theory of Deep Learning** (Saxe et al., 2018) supports the "irrelevant information is compressed" reading.
- **Seed:** Voita et al. (2019) show what the LM objective treats as nuisance (current-token identity) vs. what MT treats as relevant.

## Open questions / ideas
- Can weight-information proxies (e.g. Fisher-based) be tracked during LLM pretraining and related to representation-level forgetting in upper layers?
- In LLMs, which input features act as "nuisances" for next-token prediction, and are they removed with depth as minimality predicts?
