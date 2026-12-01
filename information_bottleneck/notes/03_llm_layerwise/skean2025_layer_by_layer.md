# Layer by Layer: Uncovering Hidden Representations in Language Models

**Authors:** Oscar Skean, Md Rifat Arefin, Dan Zhao, Niket Patel, Jalal Naghiyev, Yann LeCun, Ravid Shwartz-Ziv · **Venue / Year:** ICML 2025 (oral), PMLR 267 · **Link:** [arXiv:2502.02013](https://arxiv.org/abs/2502.02013)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `matrix-entropy` `effective-rank` `intermediate-layers` `MTEB` `SSM`

## TL;DR
Across transformers, state-space models and encoders, **intermediate layers frequently give better embeddings than the final layer** on a suite of 32 text-embedding (MTEB) tasks. The authors propose a unified framework of representation-quality metrics — information-theoretic (matrix-based entropy), geometric (curvature) and invariance-based (InfoNCE, LiDAR, DiME) — and show these metrics track downstream performance layer by layer, revealing a mid-depth compression regime that depends on architecture and training.

## Why it matters for this store
It is the most systematic LLM-era test of the claim implicit in the seed paper (Voita et al., 2019, arXiv:1909.01380): because the final layers specialise to the pre-training objective (next-token prediction), the information useful for *other* tasks is best exposed earlier. It also gives an explicit, cheap **entropy-based observability metric** that can be computed per layer at inference and across training checkpoints. Co-author Shwartz-Ziv is a co-originator of the IB theory of deep learning, and the paper frames its results as a compression–relevance trade-off.

## Problem & setup
- Models: decoder-only LLMs (e.g. Pythia and Llama families at multiple scales), state-space models (Mamba), encoder models (BERT-style); spanning tens of millions to billions of parameters. Some analyses extend to vision models.
- Tasks: 32 MTEB tasks (classification, clustering, reranking, STS, etc.) evaluated with frozen, mean-pooled layer embeddings.
- Training dynamics: intermediate pre-training checkpoints (Pythia-style).

## Method
For a prompt with token representations $Z_\ell\in\mathbb{R}^{T\times d}$, Gram matrix $K = Z_\ell Z_\ell^\top$ with eigenvalues $\lambda_i$, the **α-order matrix-based entropy** (Giraldo et al., 2014):
$$S_\alpha(Z_\ell) = \frac{1}{1-\alpha}\log\sum_{i}\left(\frac{\lambda_i}{\operatorname{tr}K}\right)^{\alpha}.$$
- **Prompt entropy:** computed over tokens within one prompt (how spread/compressed a single sequence is).
- **Dataset entropy:** computed over pooled representations across prompts (how diverse the dataset embedding is).
- Related: effective rank (α→1 gives the Shannon entropy of the normalised spectrum).
- **Curvature:** average angle between consecutive token-difference vectors, $\frac{1}{T-2}\sum_t \arccos\frac{\langle v_{t+1},v_t\rangle}{\|v_{t+1}\|\|v_t\|}$, $v_t=z_{t+1}-z_t$.
- **Invariance metrics:** InfoNCE, LiDAR and DiME between representations of augmented prompts (e.g. character/word perturbations).
- Correlate each metric with layer-wise MTEB performance.

## Key findings
- In most models, the **best layer for downstream embeddings is an intermediate one**; the final layer is often notably worse (final layers are "overly specialised to the pretraining objective").
- **Autoregressive transformers** show a pronounced **mid-depth dip in prompt entropy** (strong within-prompt compression), whereas **encoders/MLM** models and **SSMs** show flatter, different profiles — architecture and objective change *where* compression happens.
- The proposed metrics (notably prompt entropy and the invariance metrics) are **strongly correlated with downstream performance** across layers, enabling label-free layer selection.
- Over **training**, the largest changes concentrate in intermediate layers, where compression increases as training proceeds (qualitative).
- Fine-tuning (e.g. for chain-of-thought) can reshape the mid-layer entropy profile (qualitative).

## Information-bottleneck lens
- The bottleneck is **within-prompt compression at mid-depth**: token representations collapse toward a lower-entropy subspace (low $S_\alpha$), discarding token-level variation (cf. seed paper: LM objective erases input-token identity), while *dataset-level* diversity — relevant to downstream discrimination — is maintained. Late layers re-expand toward the vocabulary-prediction geometry.
- **Objective dependence** (seed-paper analogue): autoregressive vs. bidirectional (MLM) training produce different entropy profiles — exactly the MT/LM/MLM-style contrast of Voita et al., now at LLM scale and with SSMs.
- **Downstream performance peaks at intermediate layers** — the headline result.
- Measured at both **inference** (per-layer metrics) and **training** (checkpoints).

## Limitations / critiques
- Matrix entropy is a spectral proxy, not a true Shannon MI between representation and input/label; it depends on kernel choice and token count.
- MTEB with mean pooling favours certain geometries; generation-style downstream tasks are not covered.
- Correlation between metrics and performance is not causal; best layer varies by task and is not perfectly predicted.

## Connections
- **Seed (Voita et al., 2019):** LM objective erases input-identity information in upper layers → final layers poor for generic features.
- **Valeriani et al., 2023; Cheng et al., 2024:** ID-based counterparts identifying intermediate layers as best.
- **Razzhigaev et al., 2023:** anisotropy is the dual of low spectral entropy.
- **Chang et al., 2025, *Generalization Ridge*:** matrix-based MI version of the same estimator family, showing a mid/upper-mid peak of predictive information.
- Predecessor: Skean et al., 2024, *Does Representation Matter? Exploring Intermediate Layers in Large Language Models* (arXiv:2412.09563).

## Open questions / ideas
- Turn prompt-entropy into an explicit IB objective: estimate $I(X;Z_\ell)$ and $I(Z_\ell;Y)$ with the same matrix-based estimator per task.
- Does the optimal layer move deeper for generative/reasoning tasks than for classification/retrieval?
- Can layer-wise entropy be monitored online during pre-training to detect representation collapse?

## Training-dynamics view (merged from Theme 4)
- **Fitting → compression observed?** Yes, at the representation level in a real LLM: intermediate layers **compress more and more over training** (falling matrix entropy). The paper does not separately chart an early "fitting" increase in entropy for intermediate layers; it highlights the steady compression trend.
- **Where is the bottleneck?** In **middle layers**, not the last layer. This sharpens Voita's LM picture: the final layers re-expand towards the next-token prediction space, so the tightest bottleneck is in the middle.
- **Objective dependence:** the difference between autoregressive and MLM models mirrors the seed paper's LM vs. MLM contrast.
- **Training-time metrics:** prompt and dataset entropy, curvature and invariance metrics per layer per checkpoint.


### Training-time experiment ideas
- Does the compression valley form gradually or in a step, and does any step line up with the induction-head bump?
- **Experiment (Pythia):** Using the authors' `information_flow` code, compute prompt entropy ($\alpha=1$) per layer on 1k Pile prompts for Pythia-70M to 2.8B at *all* early log-spaced checkpoints plus every 2k steps up to 30k, then every 10k. Detect change points in the entropy of each layer and test whether the valley's first change point lines up with the induction-head bump (prefix-matching score), and whether its depth scales with model size at fixed tokens seen.
