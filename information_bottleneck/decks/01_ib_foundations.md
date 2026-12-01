---
marp: true
theme: default
paginate: true
math: katex
---

# Information Bottleneck Foundations
## & Estimating Information in Deep Nets

Theme 01 of the *Information Bottleneck* literature store
Seed: Voita, Sennrich & Titov (EMNLP 2019), arXiv:1909.01380

---

## Why this theme matters for the seed paper

- Voita et al. read Transformer layers as IB encoders $T_\ell$ of the input token, where **the objective (MT / LM / MLM) sets $Y$**
- Their tool: MI from $k$-means-discretised representations, plotted per layer (an information plane)
- This theme supplies:
  - **The objective:** what an IB-optimal representation is
  - **The debate:** do networks really "compress"? Is it SGD noise or saturation?
  - **The instruments:** how (and whether) $I(X;T)$ can be measured in deterministic nets
  - **The theory:** why compressing *label-irrelevant* information helps generalisation
- Bottom line for LLM observability: choose estimators carefully, and name what they measure

---

## Tishby, Pereira & Bialek (1999): The Information Bottleneck Method

- Relevant information = what $X$ tells about $Y$. Compress $X$ into $T$ ($Y\!-\!X\!-\!T$)
$$\min_{p(t|x)} \; I(X;T) - \beta\, I(T;Y)$$
- Self-consistent solution: $p(t|x)\propto p(t)\exp(-\beta\,D_{\mathrm{KL}}[p(y|x)\,\|\,p(y|t)])$
- The distortion measure *emerges* (a KL between predictive distributions)
- Blahut–Arimoto-style iterations; sweeping $\beta$ traces a concave **information curve** with bifurcations
- **Takeaway:** change $Y$ and the optimal compression of the same $X$ changes. This is the formal core of the seed paper

---

## Tishby & Zaslavsky (2015): DL and the IB Principle

- Layers form a Markov chain $Y\to X\to h_1\to\cdots\to h_m\to\hat Y$
- DPI: $I(X;h_1)\ge I(X;h_2)\ge\cdots$ and $I(h_1;Y)\ge I(h_2;Y)\ge\cdots$
- **Information plane:** plot each layer at $(I(X;h_i),\,I(h_i;Y))$ vs. the IB bound
- Finite-sample arguments make compression relevant to generalisation (informal)
- Speculation: good architectures sit near IB **bifurcation points**
- **Takeaway:** the coordinate system the seed paper uses. Theory only, no experiments

---

## Shwartz-Ziv & Tishby (2017): Opening the Black Box

- Small tanh MLPs on a synthetic binary task; MI by **binning** activations
- Information-plane trajectories over training show two phases:
  1. **Fitting:** $I(X;T)\uparrow$, $I(T;Y)\uparrow$ (fast)
  2. **Compression:** $I(X;T)\downarrow$ (slow, most epochs)
- Phase switch coincides with a gradient-SNR drop (drift → diffusion); compression is attributed to SGD noise
- Converged layers lie near the IB bound

---

## Shwartz-Ziv & Tishby (2017): takeaway

- The first **training-time observability** experiment for information bottlenecks
- But: deterministic net + binning means $I(X;T)=H(\text{binned }T)$, which is an estimator choice, not a fact about information
- The seed paper uses an analogous discretisation ($k$-means), so the same caveat applies
- The next three papers test these claims

---

## Saxe et al. (ICLR 2018): On the IB Theory of DL

- Compression **depends on the nonlinearity**: tanh (double-saturating) compresses; ReLU and linear do not
- Mechanism: saturation concentrates binned outputs, so the binned entropy drops
- Deep linear nets (exact MI, $\tfrac12\log\det(I+\sigma^{-2}W\Sigma_XW^\top)$) **generalise without compression**
- Full-batch GD shows similar dynamics, so SGD noise is not the cause
- Task-irrelevant inputs *are* compressed, **concurrently** with fitting
- **Takeaway:** selective compression of irrelevant information is the defensible claim

---

## Goldfeld et al. (ICML 2019): Estimating Information Flow

- Deterministic nets with continuous $X$: $I(X;T)$ is **vacuous** (infinite or constant)
- **Noisy DNN:** $T_\ell=S_\ell+Z$, $Z\sim\mathcal N(0,\beta^2I)$, so MI becomes meaningful
- Estimator: $h(P*\mathcal N_\beta)$ via the entropy of a Gaussian mixture on samples; provable near-parametric rate
- AWGN view: tight, separated clusters give $I(X;T)\approx\log\#\text{clusters}$
- **Compression = geometric clustering** of same-class representations; binning tracks this clustering
- **Takeaway:** the seed paper's $k$-means MI is best read as *objective-dependent clustering structure*

---

## Belghazi et al. (ICML 2018): MINE *(added)*

- $I(X;Z)=D_{\mathrm{KL}}(P_{XZ}\|P_X\otimes P_Z)$, lower-bounded by Donsker–Varadhan:
$$I(X;Z)\ge\sup_\theta \mathbb E_{P_{XZ}}[T_\theta]-\log\mathbb E_{P_X\otimes P_Z}[e^{T_\theta}]$$
- A neural critic trained by back-prop; marginals obtained by shuffling; bias-corrected gradients
- Scales to high dimension; used for continuous IB and GAN mode collapse
- Caveats: high variance; lower bounds saturate near $O(\log N)$ (McAllester & Stratos 2020)
- **Takeaway:** the go-to neural instrument, but large MI (e.g. token identity) is hard to certify

---

## Alemi et al. (ICLR 2017): Deep Variational IB

- Make IB trainable with a stochastic encoder $p(z|x)$, decoder $q(y|z)$, prior $r(z)$:
$$J=\tfrac1N\textstyle\sum_n \mathbb E_\epsilon[-\log q(y_n|f(x_n,\epsilon))]+\beta\,D_{\mathrm{KL}}[p(Z|x_n)\|r(Z)]$$
- Lower bound on $I(Z;Y)$ plus upper bound on $I(Z;X)$; VAE-like, reparameterised
- Better generalisation than several regularisers on MNIST; more **adversarially robust**; scales to ImageNet features
- **Takeaway:** an explicit, tunable bottleneck, with a per-example KL that is an observable at train *and* inference time

---

## Achille & Soatto (JMLR 2018): Invariance & Disentanglement

- Sufficient + **minimal** representation implies invariance to nuisances:
  $I(z;n)\le I(z;x)-I(x;y)$
- Depth and noise promote minimality
- Second bottleneck **on the weights**: $\mathcal L = H_{p,q}(\mathcal D|w)+\beta\,I(w;\mathcal D)$ (PAC-Bayes link)
- $I(w;\mathcal D)$ governs overfitting; a sharp memorise/generalise transition in $\beta$
- SGD bias toward flat minima corresponds to low weight information
- **Takeaway:** separate *activation* bottlenecks (seed paper) from *weight* bottlenecks (memorisation)

---

## Xu et al. (ICLR 2020): Usable Information ($\mathcal V$-information)

- Information a **bounded predictor family $\mathcal V$** can extract:
$$I_{\mathcal V}(X\to Y)=H_{\mathcal V}(Y|\varnothing)-H_{\mathcal V}(Y|X)$$
- Equals Shannon MI for an unrestricted $\mathcal V$; asymmetric; **can violate the DPI**
- PAC guarantees via Rademacher complexity; works in high dimension
- Formal basis of **probing**: layers can make information *more usable* without adding Shannon information
- **Takeaway:** read the seed paper's LM trend as next-token info becoming usable while input-token info becomes unusable

---

## Kawaguchi et al. (ICML 2023): How Does IB Help DL?

- Generalisation bounds that scale with the **degree of IB**, not parameter count / VC / Rademacher
- Key term is **conditional** MI $I(X;Z_l\mid Y)$, smaller than the conjectured $I(X;Z_l)$
- Dependence improved from exponential to mild; schematically $\text{gap}\lesssim\sqrt{(I(X;Z|Y)+\dots)/n}$
- Holds at any layer $l$; experiments show the bound tracks observed gaps
- IB is *sufficient, not necessary*, consistent with Saxe et al.
- Critique: MI bounds may still be vacuous in realistic setups

---

## Synthesis

- **Compression-phase debate:** compression in binned information planes is driven by saturation and clustering (Saxe; Goldfeld). It is not universal and not SGD-noise-specific
- **What survives:** *selective* compression of label-irrelevant information, i.e. $I(X;Z|Y)\downarrow$ (Saxe; Kawaguchi; Achille & Soatto)
- **Estimators decide the story:** binning / $k$-means (clustering), noise injection (scale $\beta$), MINE (critic-bounded, $O(\log N)$), VIB (bounds only)
- **Usable vs. Shannon information:** depth cannot add Shannon information but can add *usable* information (Xu). Probes measure the latter
- **Seed paper re-read:** objective-dependent *clustering and usability* of token information across layers. The qualitative LM/MT/MLM contrast is likely robust; absolute MI values are not

---

## Open questions (for LLMs, training & inference)

- Which seed-paper trends survive across estimators ($k$-means, noisy-net MI, InfoNCE/MINE, linear/MLP $\mathcal V$-info)?
- Is there a "compression phase" in LLM pretraining, and is it a LayerNorm/saturation artefact?
- What is $Y$ for an LLM: next token, a future span, or a downstream label? How does fine-tuning move the bottleneck?
- Can $I(X;Z_\ell\mid Y_{\text{task}})$ predict the best layer for task heads and generalisation after fine-tuning?
- Cheap online monitors: gradient SNR, clustering metrics, VIB-KL, and probe $\mathcal V$-info logged per checkpoint
- Can weight-information proxies (Fisher / flatness) flag memorisation onset during training?
