# Sparse Autoencoders Find Highly Interpretable Features in Language Models

**Authors:** Hoagy Cunningham, Aidan Ewart, Logan Riggs, Robert Huben, Lee Sharkey (author list as on arXiv; the ICLR 2024 proceedings list "Logan Smith" and a different order) · **Venue / Year:** ICLR 2024 · **Link:** [arXiv:2309.08600](https://arxiv.org/abs/2309.08600)
**Theme:** Observability at inference: layer-wise read-outs, internal-state signals and exploiting the bottleneck at inference · **Tags:** `sparse-autoencoder` `dictionary-learning` `superposition` `monosemanticity` `activation-patching` `Pythia`

## TL;DR
To deal with polysemantic neurons and superposition, the authors train sparse autoencoders (SAEs) on an LM's internal activations. The SAE decomposes each activation into a sparse, overcomplete set of dictionary features. These features are more interpretable (by automated interpretability scores) than neurons, PCA, ICA or random directions. They also localise task behaviour (indirect object identification) more precisely, and they allow targeted ablations such as removing pronoun prediction.

## Why it matters for this store
SAEs give an **unsupervised, feature-level read-out** of what a layer represents. They also include an explicit sparsity bottleneck: the reconstruction-vs-sparsity trade-off is structurally an IB/rate–distortion objective applied to hidden states at inference. Unlike Voita et al.'s (2019) aggregate MI per layer, SAEs give a *decomposition* of a layer's information into nameable features, so it becomes possible to ask *which* features are kept or discarded across layers and objectives.

## Problem & setup
Models: Pythia-70M and Pythia-410M (residual stream at various layers, with some MLP experiments). Data: activations on pretraining-style text (the Pile). Evaluations: automated interpretability (a GPT-4 explainer/simulator protocol in the style of Bills et al.), activation patching on the indirect-object-identification (IOI) task, and case studies of feature ablation.

## Method
Given an activation $x\in\mathbb{R}^d$ at a layer, learn a dictionary $M\in\mathbb{R}^{d_{\text{hid}}\times d}$ with $d_{\text{hid}} = R\,d$ ($R$ = dictionary ratio, overcomplete) and bias $b$:
$$
c = \mathrm{ReLU}(Mx + b),\qquad \hat x = M^\top c,
$$
(tied encoder/decoder with unit-norm dictionary rows) trained with
$$
\mathcal{L}(x) = \underbrace{\|x - \hat x\|_2^2}_{\text{distortion}} + \alpha\underbrace{\|c\|_1}_{\text{rate proxy}} .
$$
Feature interpretability is scored by having an LLM write an explanation from top-activating examples and then predict activations on held-out text. The score is the correlation between simulated and true activations. For **IOI**, they search for the smallest set of features (vs neurons or PCA directions) whose patching restores the counterfactual behaviour.

## Key findings
- SAE features obtain higher automated interpretability scores than the neuron basis, PCA, ICA and random directions across the residual-stream layers studied.
- The results depend on the dictionary ratio $R$ and the sparsity coefficient $\alpha$, which trade off reconstruction quality against sparsity. Training pathologies such as dead features are a practical concern.
- On IOI, fewer SAE features than neurons or PCA directions need to be patched to achieve a given change in behaviour. Task-relevant information is more *localised* in the SAE basis.
- Ablating specific features gives precise edits (e.g. suppressing pronoun prediction) with less disruption to other behaviour than prior techniques.
- Case studies show clean, often monosemantic features (e.g. specific tokens or contexts) and can trace how features in one layer feed features in the next.

## Information-bottleneck lens
The SAE objective is a rate–distortion Lagrangian, $\min \mathbb{E}\|x-\hat x\|^2 + \alpha\|c\|_1$, analogous to $\min I(X;C) - \beta I(C;\cdot)$ with $\ell_1$ as a rate proxy. Here the target is reconstruction of the model's own state, not a downstream label. It therefore measures *how many active features* a layer needs at a given distortion, an inference-time estimate of each layer's description length. Comparing SAE statistics across depth (L0, the number of active features, and interpretability) gives a feature-resolved version of the seed paper's question about what each layer keeps. The IOI result shows that **task-relevant information is concentrated in a few features**: for a given downstream task, the effective bottleneck is low-dimensional in the right basis even when it looks distributed in the neuron basis.

## Limitations / critiques
- Small models only (Pythia-70M/410M). Scaling (dead latents, feature splitting) was addressed by later work.
- Automated interpretability scoring is noisy and favours features that are easy to explain from top activations.
- SAE reconstructions are imperfect. Splicing them into the model raises loss, so features may not fully capture what the model uses.
- The $\ell_1$ penalty causes shrinkage. Later variants (e.g. TopK or gated SAEs) change the trade-off.

## Connections
- **Patchscopes / Tuned Lens:** other read-outs of the same hidden states. SAEs are unsupervised and feature-level rather than vocabulary- or prompt-mediated.
- **Locating and Editing Factual Associations in GPT:** both use patching to localise behaviour. SAEs change the basis in which the patching is done.
- **The Internal State of an LLM Knows When It's Lying / Semantic Entropy Probes:** supervised probes whose directions could be decomposed into SAE features.
- **Massive Activations in Large Language Models:** outlier-norm tokens can dominate SAE training losses unless handled.
- **Seed paper:** a feature-level answer to "what is kept vs discarded per layer".

## Open questions / ideas
- Does the number of active SAE features (L0) per token peak mid-network, mirroring IB "expand then compress" curves, and does that profile change with the task?
- **Experiment:** use open pretrained SAEs (e.g. Gemma Scope for Gemma-2-2B, available for every layer). For prompts from LM text, translation and cloze-style (MLM-like) fill-in tasks, compute per layer (i) the mean L0, (ii) reconstruction MSE, and (iii) the mutual information between the binary activation of each feature and the current input token vs the next token (plug-in estimates over 100k tokens). Count, per layer and task, features with high $I(f; x_t)$ vs high $I(f; x_{t+1})$. This gives a feature-level replication of Voita et al.'s "input-token info drops, output-token info rises" curves, and shows whether the crossover layer moves with the task.
