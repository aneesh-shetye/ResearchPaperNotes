# Information-Theoretic Progress Measures reveal Grokking is an Emergent Phase Transition

**Authors:** Kenzo Clauw, Sebastiano Stramaglia, Daniele Marinazzo · **Venue / Year:** ICML 2024 Workshop on Mechanistic Interpretability (arXiv 2024) · **Link:** [arXiv:2408.08944](https://arxiv.org/abs/2408.08944)
**Theme:** Observability during training · **Tags:** `grokking` `O-information` `synergy` `redundancy` `higher-order-information` `phase-transition`

## TL;DR
The authors propose **higher-order information measures**, specifically the **O-information** (synergy vs. redundancy among many neurons), as *task-agnostic* progress measures for grokking. In fully connected networks trained on modular arithmetic they find three phases: **feature learning** of low-level patterns, **emergence** of a generalising sub-network (a sharp rise in synergy), and **decoupling for compression**. Early synergy peaks can predict whether grokking will happen. Weight decay and weight initialisation can strengthen the emergent phase.

## Why it matters for this store
Of the papers here, this is the most directly *information-theoretic* training-time measurement. The seed paper (Voita et al., 2019) uses *pairwise* MI between a token's representation and the token. Clauw et al. instead measure **multivariate** information structure *within* a layer over training, and they explicitly find a final **compression** phase. The method is a candidate for scaling up to LLM neurons or SAE features across checkpoints.

## Problem & setup
- **Task:** modular arithmetic (the standard grokking setting).
- **Model:** fully connected (MLP) networks, trained with and without weight decay and with different initialisation scales.
- **Measurement:** O-information computed on neuron activations (over the input set) at successive training steps, alongside train/test accuracy.

## Method
For random variables $X = (X_1,\dots,X_n)$ (here, neuron activations), the **O-information** (Rosas et al., 2019) is
$$\Omega(X) = (n-2)\,H(X) + \sum_{i=1}^{n}\big[H(X_i) - H(X_{-i})\big],$$
where $X_{-i}$ is all variables except $X_i$. $\Omega>0$ means **redundancy** dominates (shared information) and $\Omega<0$ means **synergy** dominates (information present only in the joint). It equals total correlation minus dual total correlation, $\Omega = TC(X) - DTC(X)$. Because it scales to many variables, it can be computed on groups of neurons, and tracked over training. The authors also use it to pick out sub-networks (groups of neurons with high synergy) and ablate them to probe causality.

## Key findings
- **Three phases** are visible in the information measures:
  1. *Feature learning:* low synergy and relatively high redundancy, as neurons learn low-level patterns (and the network memorises).
  2. *Emergence:* a rapid **rise in synergy**, as a generalising sub-network forms whose function is only present in the joint activity of several neurons.
  3. *Decoupling / compression:* synergy falls and redundancy rises as the network simplifies, around and after the visible grokking point.
- **Prediction:** early synergy peaks predict whether grokking will eventually occur.
- **Hyperparameters:** weight decay and initialisation strengthen the emergent phase. With low weight decay, an extra delayed, divergent emergence phase appears.
- **Causality (preliminary):** sub-networks found in the emergent phase appear causally related to delayed generalisation.

## Information-bottleneck lens
- **Fitting → compression observed?** Yes, with a twist: *fitting* is split into a redundant, memorising feature-learning phase and a **synergistic emergence** phase. These are followed by **compression** (decoupling), which matches the "cleanup" of Nanda et al. (2023) and the compression phase of Shwartz-Ziv & Tishby (2017).
- **What is measured?** Not $I(X;T)$ or $I(T;Y)$ directly, but how information is *organised* among the units of $T$. That is the structure of the bottleneck rather than its size.
- **Training-time metrics:** O-information on groups of neurons per checkpoint; ablations of synergistic sub-networks.

## Limitations / critiques
- Toy setting (MLPs, modular arithmetic); workshop-level paper.
- Entropy estimation in high dimensions is hard. Results depend on the estimator (for example discretisation or Gaussian assumptions) and on which neuron subsets are chosen.
- O-information is a *net* balance. It cannot tell "no synergy and no redundancy" apart from "both large and cancelling"; a full PID would be more fine-grained but is costly.

## Connections
- **Progress measures for grokking (Nanda et al., 2023):** the mechanistic counterpart. Memorisation → circuit formation → cleanup maps onto feature learning → emergence → decoupling.
- **Developmental Landscape (Hoogland et al., 2024):** another task-agnostic progress measure (the LLC, in weight space).
- **Critical learning periods (Achille et al., 2019):** a fit-then-compress trajectory measured with Fisher information.
- **Seed (Voita et al., 2019):** pairwise MI by layer, as opposed to higher-order information within a layer.

## Open questions / ideas
- Is the induction-head phase change in LLMs a synergy spike, since previous-token and induction heads must work *jointly*?
- **Experiment (Pythia):** On Pythia-160M checkpoints around the induction bump (steps 256–10k), compute Gaussian-copula O-information over (a) groups of attention-head outputs in layers 1–3 and (b) the top-k SAE features of a fixed SAE trained on the final checkpoint, on a fixed set of repeated-token sequences. Test whether $\Omega$ swings towards synergy just before the ICL score jumps and swings back towards redundancy afterwards. This would be an LLM analogue of the grokking emergence → decoupling sequence.
