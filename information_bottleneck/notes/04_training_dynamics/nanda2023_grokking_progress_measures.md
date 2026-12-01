# Progress Measures for Grokking via Mechanistic Interpretability

**Authors:** Neel Nanda, Lawrence Chan, Tom Lieberum, Jess Smith, Jacob Steinhardt · **Venue / Year:** ICLR 2023 (oral) · **Link:** [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
**Theme:** Observability during training · **Tags:** `grokking` `progress-measures` `mechanistic-interpretability` `Fourier` `weight-decay`

## TL;DR
The authors fully reverse-engineer a small transformer that *groks* modular addition. The learned algorithm maps inputs onto rotations around a circle using a few **key Fourier frequencies** and trigonometric identities. From this they build **continuous progress measures** that split training into three phases: **memorisation, circuit formation, cleanup**. Grokking is then not a sudden jump. It is the gradual strengthening of a generalising circuit, followed by the removal of memorising components, mostly driven by weight decay.

## Why it matters for this store
It shows that an abrupt change in test accuracy can sit on top of *smooth* internal progress, which you only see if you know which subspace to measure. For an IB view of LLM training this suggests: (i) pick progress measures tied to a task-relevant subspace, and (ii) expect a **compression/cleanup** phase after fitting, in which task-irrelevant (memorising) information is removed. That phase is the training-time version of the "discarding" that the seed paper (Voita et al., 2019) observes across layers.

## Problem & setup
- **Task:** $(a+b) \bmod p$ with $p=113$, using a fraction of all pairs for training.
- **Model:** A one-layer transformer trained with AdamW and substantial weight decay. Delayed generalisation (grokking) is observed.
- **Analysis tools:** Discrete Fourier transforms of embeddings and activations, weight inspection, and ablations in Fourier space.

## Method
**Algorithm found:** Embeddings map $a$ to $(\cos w_k a, \sin w_k a)$ for a few key frequencies $w_k = 2\pi k/p$. Attention and MLP compute $\cos(w_k(a+b))$ and $\sin(w_k(a+b))$ using the product formulas, and the unembedding reads
$$\text{logit}(c)\ \propto\ \sum_{k\in\mathcal{K}}\cos\!\big(w_k(a+b-c)\big),$$
which is largest at $c=(a+b)\bmod p$.

**Progress measures:**
- **Restricted loss:** the loss after ablating everything *except* the key-frequency components (it measures how well the generalising circuit works alone).
- **Excluded loss:** the training loss after ablating *only* the key-frequency components (it measures how much the model can still rely on memorisation).
- **Gini coefficient / sparsity** of the Fourier spectrum of the embedding and other weights.
- **Total sum of squared weights** (which weight decay pushes down).

## Key findings
- **Memorisation:** training loss falls and test loss stays high; the excluded loss is low (memorisation alone suffices).
- **Circuit formation:** the Fourier circuit forms *gradually*; the restricted loss falls well **before** test accuracy jumps, and the excluded loss rises.
- **Cleanup:** weight decay removes the memorisation components; total weight norm falls sharply, and the test loss drops suddenly at this point, which is the visible "grok".
- The circuit is confirmed with ablations: removing the key frequencies destroys performance, while removing all other frequencies does not.

## Information-bottleneck lens
- **Fitting → compression observed?** Yes, in a clean form. *Fitting* = memorisation (high information about the training-set identity, i.e. large $I(\theta;\mathcal{D})$). *Compression* = cleanup, in which weight decay strips out the input-specific lookup table and leaves a low-dimensional representation (a few Fourier modes) that is sufficient for the output. In IB terms, the final representation keeps $I(T;Y)$ at its maximum while $I(T;X)$ falls to the part carried by the key frequencies.
- **Where is the bottleneck?** The sparse Fourier subspace of the embedding and MLP.
- **Training-time metrics:** restricted and excluded loss, Fourier sparsity, weight norm.

## Limitations / critiques
- A toy algorithmic task with a known group structure; finding the "right subspace" is much harder in LLMs.
- The progress measures are *bespoke*: they need the circuit first. Clauw et al. (2024) and Hoogland et al. (2024) aim for task-agnostic measures for this reason.
- The role of weight decay in cleanup means the observed compression depends on the optimiser setup.

## Connections
- **Information-Theoretic Progress Measures (Clauw et al., 2024):** a task-agnostic, O-information-based progress measure for grokking. Its "decoupling for compression" phase corresponds to cleanup.
- **Induction heads (Olsson et al., 2022):** circuit-level progress measures for a phase change in real LMs.
- **Critical learning periods (Achille et al., 2019):** another fit-then-compress trajectory in weight space.
- **Seed (Voita et al., 2019):** the objective decides what is kept; here, what is kept over time is also shaped by regularisation.

## Open questions / ideas
- Are there "cleanup" phases in LLM pretraining, for example memorised sequences fading while general circuits grow?
- **Experiment (Pythia):** Use Pythia's memorisation data (sequences fully reproduced by the final model) and its exact dataloader order. For a set of known circuits (induction heads, successor heads, IOI), define restricted/excluded-loss-style ablation progress measures, then track across Pythia-1.4B checkpoints (a) circuit-restricted loss, (b) verbatim memorisation rate for sequences seen in steps 10k–20k, and (c) layer-wise weight norm. Test whether falling memorisation lines up with circuit strengthening, which would be a cleanup phase at LLM scale.
