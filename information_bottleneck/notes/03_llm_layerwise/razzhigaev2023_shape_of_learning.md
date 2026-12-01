# The Shape of Learning: Anisotropy and Intrinsic Dimensions in Transformer-Based Models

**Authors:** Anton Razzhigaev, Matvey Mikhalchuk, Elizaveta Goncharova, Ivan Oseledets, Denis Dimitrov, Andrey Kuznetsov · **Venue / Year:** Findings of EACL 2024 (arXiv Nov 2023) · **Link:** [arXiv:2311.05928](https://arxiv.org/abs/2311.05928)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `anisotropy` `intrinsic-dimension` `training-dynamics` `encoder-vs-decoder`

## TL;DR
The paper measures two geometric properties of token embeddings — anisotropy and intrinsic dimension — across layers and across training. Decoder (causal LM) models show a **bell-shaped anisotropy profile peaking in middle layers**, whereas encoders are more uniformly isotropic. Over the course of training, intrinsic dimension of the representations **first rises and then falls**, which the authors read as an expansion phase followed by a compression phase toward more compact representations.

## Why it matters for this store
It provides the cleanest *training-time* geometric evidence in this theme for a two-phase "expand then compress" dynamic — the trajectory originally hypothesised by the IB theory of deep learning (Shwartz-Ziv & Tishby, 2017) — but now for transformer language models. It also contrasts encoder vs. decoder objectives, extending the seed paper's (Voita et al., 2019, arXiv:1909.01380) central claim that the *objective* (MT / LM / MLM) shapes what the layers keep.

## Problem & setup
- Models: families of transformer encoders (BERT/RoBERTa-style, MLM objective) and decoders (GPT-style causal LMs, at multiple sizes), with intermediate training checkpoints for the decoder analysis.
- Data: generic text corpora; token-level hidden states are pooled per layer.
- Questions: (i) how does anisotropy vary with depth for each objective? (ii) how does ID evolve during training?

## Method
- **Anisotropy** of a layer's embedding matrix $H_\ell \in \mathbb{R}^{N\times d}$ (centred), measured via the singular-value spectrum, e.g.
$$\mathrm{anisotropy}(H_\ell) = \frac{\sigma_1^2}{\sum_i \sigma_i^2},$$
i.e. the fraction of variance in the dominant direction (1 = all vectors collinear, $1/d$ = isotropic).
- **Intrinsic dimension** of the point cloud via a nearest-neighbour-based local ID estimator, tracked per layer and per checkpoint.
- Compare profiles for encoders vs. decoders and across training steps.

## Key findings
- **Decoders:** layer-wise anisotropy is **bell-shaped**, with very high anisotropy in the middle layers and lower values at the ends.
- **Encoders:** anisotropy is lower and more uniform across depth — the MLM objective yields locally more isotropic representations.
- **Training dynamics:** intrinsic dimension **increases early in training** and **decreases later**, suggesting a transition from an exploratory, high-dimensional phase to a compressed phase (qualitative; see paper for model-specific curves).
- Interpretation offered: the decreasing ID corresponds to the model learning to compress information into more compact, structured representations.

## Information-bottleneck lens
- **Where is the bottleneck?** In decoders, the middle layers concentrate variance into a few directions (high anisotropy), i.e. a low *effective* dimensionality — a geometric squeeze between a more isotropic input embedding and a more spread-out output (unembedding-facing) layer. This aligns with the "contract in the middle" picture of Valeriani et al. (2023).
- **Objective dependence:** the encoder/decoder contrast echoes the seed paper: the MLM objective must *reconstruct* token identity and retains more input detail; the LM objective is free to discard input identity and refocus on prediction, leading to different geometry.
- **Training vs inference:** unusual in this theme for analysing **training dynamics** — the rise-then-fall of ID across checkpoints is the analogue of the IB "fitting then compression" phases, offering a cheap observability signal during pre-training.
- Downstream task performance is not the main object here; the paper does not establish a probe-performance peak.

## Limitations / critiques
- Anisotropy in transformer LMs is known to be dominated by a few "rogue"/outlier dimensions; the bell-shape may partly reflect such outliers rather than semantic compression.
- ID estimates depend on estimator, scale and sampling; the compression interpretation is qualitative and no MI is estimated.
- The authors note results concern specific transformer families and may not generalise to all architectures.

## Connections
- **Seed (Voita et al., 2019):** objective-dependent representation evolution (encoder/MLM vs decoder/LM).
- **Valeriani et al., 2023:** expansion→contraction across depth; this paper adds expansion→contraction across training time.
- **Cheng et al., 2024:** finds a high-ID abstraction peak in LLMs — reconciling a mid-layer *ID peak* with mid-layer *anisotropy peak* is an open point.
- **Skean et al., 2025, *Layer by Layer*:** uses effective rank / matrix entropy, closely related to the anisotropy spectrum used here.

## Open questions / ideas
- Do the ID rise-and-fall phases in training coincide with loss-curve plateaus or capability emergence?
- Is high mid-layer anisotropy functional (a bottleneck carrying task variables) or an artefact (massive activations, attention sinks)?
- Repeat with outlier dimensions removed and with MI estimators to test whether geometric and information-theoretic compression co-occur.
