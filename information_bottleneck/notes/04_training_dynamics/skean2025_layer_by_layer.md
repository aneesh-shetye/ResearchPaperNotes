# Layer by Layer: Uncovering Hidden Representations in Language Models

**Authors:** Oscar Skean, Md Rifat Arefin, Dan Zhao, Niket Patel, Jalal Naghiyev, Yann LeCun, Ravid Shwartz-Ziv · **Venue / Year:** ICML 2025 (PMLR 267). Earlier version: *Does Representation Matter? Exploring Intermediate Layers in Large Language Models* (arXiv:2412.09563) · **Link:** [arXiv:2502.02013](https://arxiv.org/abs/2502.02013)
**Theme:** Observability during training · **Tags:** `matrix-entropy` `prompt-entropy` `intermediate-layers` `Pythia-checkpoints` `compression-valley`

## TL;DR
Intermediate layers of LLMs often give **better embeddings for downstream tasks than the final layer**. The authors propose a unified set of **representation-quality metrics** grounded in information theory (matrix-based entropy), geometry (curvature) and invariance to input perturbations (augmentation-based metrics). These metrics show that each layer trades **compression** against **signal preservation**. Autoregressive models have a strong mid-depth **"compression valley"** in entropy, while bidirectional / masked models change less. **Over training (Pythia checkpoints), the largest changes happen in intermediate layers: their prompt entropy steadily decreases (increasing compression), while early layers stabilise quickly.**

## Why it matters for this store
This is the most direct modern **LLM-scale, training-time measurement of a compression bottleneck by layer**, and it agrees closely with the seed paper. Voita et al. (2019) found that the LM objective gives a monotone loss of input-token information with depth, while MLM gives a lose-then-reconstruct profile. Skean et al. find an objective-dependent entropy profile (a strong valley for autoregressive models, milder for MLMs), and they show *when* in training it forms.

## Problem & setup
- **Models:** decoder-only LLMs (e.g. Pythia, Llama-family), encoder / bidirectional models (e.g. BERT-style), and other architectures (state-space models, and a vision comparison) for contrast.
- **Downstream:** embedding tasks (MTEB) evaluated per layer.
- **Training-time:** Pythia checkpoints (e.g. Pythia-410M from early steps to the final step 143k), with metrics computed per layer for each checkpoint.

## Method
For a prompt with token representations $Z\in\mathbb{R}^{L\times d}$ at a layer, form the Gram matrix $K = ZZ^\top$, normalise $\tilde K = K/\operatorname{tr}K$, and compute the **matrix-based Rényi entropy**
$$S_\alpha(Z) = \frac{1}{1-\alpha}\log\sum_{i}\lambda_i(\tilde K)^{\alpha},$$
where $\lambda_i$ are the eigenvalues of $\tilde K$. **Prompt entropy** applies this to tokens *within* one prompt, which measures how spread out (uncompressed) the token representations are. **Dataset entropy** applies it to pooled prompt embeddings *across* prompts, which measures diversity across inputs. Further metrics: **curvature** (how sharply the token trajectory bends through representation space), and augmentation-invariance metrics (InfoNCE-, LiDAR- and DiME-style) that score how stable a layer's representation is under perturbations of the prompt. The framework links these to downstream performance by layer.

## Key findings
- **Intermediate layers** frequently beat the final layer on embedding benchmarks, across architectures.
- **Compression valley:** autoregressive LLMs show a pronounced mid-depth *drop* in prompt entropy (tokens within a prompt become more similar or low-rank), and the best-performing layers are linked to this region. Bidirectional models show milder changes in the middle.
- **Training dynamics (Pythia):** the biggest changes over training occur in **intermediate layers**. Their **prompt entropy decreases steadily as training progresses**, i.e. they compress and abstract more. Early layers settle quickly. (The earlier version also reports that entropy is roughly flat across layers at the start of training, with compression forming over training.)
- The metrics correlate with downstream performance, which makes them usable without labels for choosing layers.

## Information-bottleneck lens
- **Fitting → compression observed?** Yes, at the representation level in a real LLM: intermediate layers **compress more and more over training** (falling matrix entropy). The paper does not separately chart an early "fitting" increase in entropy for intermediate layers; it highlights the steady compression trend.
- **Where is the bottleneck?** In **middle layers**, not the last layer. This sharpens Voita's LM picture: the final layers re-expand towards the next-token prediction space, so the tightest bottleneck is in the middle.
- **Objective dependence:** the difference between autoregressive and MLM models mirrors the seed paper's LM vs. MLM contrast.
- **Training-time metrics:** prompt and dataset entropy, curvature and invariance metrics per layer per checkpoint.

## Limitations / critiques
- Matrix-based entropy is a *spectral* proxy (effective rank). It is not Shannon MI with the input or output, so "compression" here means geometric concentration.
- The training-time analysis covers a limited set of Pythia sizes. The link to specific phase transitions (e.g. induction heads) is not examined.
- Prompt entropy can be dominated by artefacts such as attention sinks or massive activations.

## Connections
- **Seed (Voita et al., 2019):** an LM vs. MLM layer-wise information profile, reproduced with spectral entropy and extended over training time.
- **High-Dimensional Abstraction Phase (Cheng et al., 2025):** also finds a special mid-depth regime that forms over Pythia training, measured with intrinsic dimension (and an ID *peak*). The two views need reconciling.
- **Sudden Drops in the Loss (Chen et al., 2024):** shares an author (Shwartz-Ziv); MLM transitions vs. LLM compression.
- **Pythia (Biderman et al., 2023):** the checkpoint suite used.

## Open questions / ideas
- Does the compression valley form gradually or in a step, and does any step line up with the induction-head bump?
- **Experiment (Pythia):** Using the authors' `information_flow` code, compute prompt entropy ($\alpha=1$) per layer on 1k Pile prompts for Pythia-70M to 2.8B at *all* early log-spaced checkpoints plus every 2k steps up to 30k, then every 10k. Detect change points in the entropy of each layer and test whether the valley's first change point lines up with the induction-head bump (prefix-matching score), and whether its depth scales with model size at fixed tokens seen.
