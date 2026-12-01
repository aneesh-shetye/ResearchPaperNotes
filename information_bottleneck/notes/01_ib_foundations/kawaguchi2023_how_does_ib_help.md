# How Does Information Bottleneck Help Deep Learning?

**Authors:** Kenji Kawaguchi, Zhun Deng, Xu Ji, Jiaoyang Huang · **Venue / Year:** ICML 2023 (PMLR 202:16049–16096) · **Link:** [arXiv:2305.18887](https://arxiv.org/abs/2305.18887) · [code](https://github.com/xu-ji/information-bottleneck)
**Theme:** IB foundations & estimating information in deep nets · **Tags:** `generalization-bounds` `conditional-MI` `learning-theory` `IB-regularization`

## TL;DR
Gives what the authors call the first rigorous learning-theoretic justification for IB in deep learning. It proves generalisation bounds that **scale with the degree of information bottleneck** of a layer's representation instead of with parameter count, VC dimension, Rademacher complexity, stability or robustness. The key quantity is the *conditional* MI $I(X;Z\mid Y)$, which is smaller than the $I(X;Z)$ in earlier conjectures, and the dependence on it is improved from exponential to roughly square-root/linear inside the bound. The theory says controlling IB is *one* way, not the only or a necessary way, to control generalisation error.

## Why it matters for this store
It answers the question the compression debate (Shwartz-Ziv & Tishby 2017; Saxe et al. 2018) left open: *why* should compression help? The answer is to compress **what is not explained by the label**. This aligns with the seed paper's (Voita et al., 2019) reading that each objective discards information irrelevant to its own target. For LLM fine-tuning, it motivates measuring a layer's residual input information conditioned on the downstream label as a predictor of generalisation.

## Problem & setup
- Supervised learning with training sample $s$ of size $n$. Network split at layer $l$ into an encoder $\phi_l^s$ (learned from $s$) producing $Z_l^s=\phi_l^s(X)$ and a head.
- Goal: bound the generalisation gap (expected loss minus training loss) in terms of information quantities of $Z_l^s$.
- Experiments: various architectures/datasets in which MI terms are estimated and their correlation with observed generalisation gaps is compared with other complexity measures.

## Method
Prior folklore (e.g. Tishby & Zaslavsky, 2015) suggested a bound of the flavour
$$
\text{gap} \;\lesssim\; \sqrt{\frac{2^{\,I(X;Z)}}{n}},
$$
which is exponential in the MI and uses the unconditional quantity.

Kawaguchi et al. prove bounds whose leading term has the form (schematically)
$$
\text{gen. gap} \;\lesssim\; \sqrt{\frac{I(X;Z_l^s\mid Y) \;+\; \mathcal I(\phi_l^S;S) \;+\; \text{lower-order terms}}{n}},
$$
where the first term is the information the representation keeps about the input **beyond the label**, and the second captures how much the learned encoder depends on the particular training sample (an information-in-weights-style term, cf. Achille & Soatto, 2018). See the paper for the exact statements, constants and assumptions. The schematic form above is for orientation.

The proofs combine information-theoretic generalisation analysis with typicality-style arguments for the representation distribution, and they hold for any layer $l$, so the "best" layer for the bound can be chosen.

## Key findings
- Generalisation can be controlled by the **conditional** bottleneck $I(X;Z\mid Y)$: what matters is discarding label-irrelevant input information, not all input information.
- The dependence on MI is improved from exponential (earlier conjectures) to a much milder dependence.
- In their experiments, the IB-based bound tracks measured generalisation gaps across settings better than several parameter-count-based or norm-based complexity measures (qualitative summary).
- IB control is sufficient but not necessary for generalisation, which reconciles with Saxe et al.'s finding that networks can generalise without visible compression.

## Information-bottleneck lens
The bottleneck is at a chosen layer $l$. **Compressed:** input information not predictive of $Y$, i.e. $I(X;Z\mid Y)$. **Preserved:** label information. The task $Y$ explicitly defines what is noise, which is the same objective-dependence as in the seed paper. The quantities are training-time (they depend on the learned encoder and the training sample) but can be estimated on a trained model.

## Limitations / critiques
- Requires estimating conditional MI in high dimension. The practical estimators used are approximate, and conclusions can depend on them (cf. Goldfeld et al., 2019).
- Later work (e.g. arXiv:2402.03254) argues that this and similar MI-based bounds can still be vacuous in realistic setups.
- Deterministic encoders make $I(X;Z\mid Y)$ ill-defined without noise or discretisation assumptions.
- No LLM-scale experiments.

## Connections
- **Deep Learning and the Information Bottleneck Principle** (Tishby & Zaslavsky, 2015) states the conjectured bound improved upon here.
- **On the Information Bottleneck Theory of Deep Learning** (Saxe et al., 2018): "irrelevant info is compressed" is formalised by the conditional term.
- **Emergence of Invariance and Disentanglement** (Achille & Soatto, 2018): the encoder-dependence term parallels information in the weights.
- **Deep Variational Information Bottleneck** (Alemi et al., 2017): a practical regulariser whose motivation this theory supports.
- **Seed:** Voita et al. (2019) show objective-specific discarding, which is a natural empirical counterpart of $I(X;Z\mid Y)$ minimisation.

## Open questions / ideas
- Estimate $I(X;Z_l\mid Y)$ for different layers of a fine-tuned LLM. Is the layer with smallest conditional information also the best layer to attach task heads?
- Track the encoder-dependence term over fine-tuning to detect memorisation onset.
