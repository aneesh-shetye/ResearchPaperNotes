# Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling

**Authors:** Stella Biderman, Hailey Schoelkopf, Quentin Anthony, Herbie Bradley, Kyle O'Brien, Eric Hallahan, Mohammad Aflah Khan, Shivanshu Purohit, USVSN Sai Prashanth, Edward Raff, Aviya Skowron, Lintang Sutawika, Oskar van der Wal · **Venue / Year:** ICML 2023 · **Link:** [arXiv:2304.01373](https://arxiv.org/abs/2304.01373)
**Theme:** Observability during training · **Tags:** `checkpoints` `infrastructure` `scaling` `memorization` `causal-LM`

## TL;DR
Pythia is a suite of **16 decoder-only LLMs from 70M to 12B parameters** (8 sizes, each trained on the Pile and on the deduplicated Pile). All models see **public data in exactly the same order**, and each has **154 public checkpoints**, together with tools to rebuild the exact training dataloader. The paper shows what this makes possible with case studies on memorisation, term-frequency effects on few-shot performance, and reducing gender bias by changing data during training.

## Why it matters for this store
Pythia is the *instrument* for this theme. The seed paper (Voita et al., 2019) could only compare final models trained with different objectives. With Pythia you can measure the same layer-wise MI / probing / similarity quantities at **every stage of training and at every scale**, with the data seen up to each checkpoint known exactly. Most training-time LLM observability work since 2023 (induction-head replications, LLC, intrinsic dimension, prompt entropy) relies on Pythia checkpoints.

## Problem & setup
- **Models:** GPT-NeoX architecture; sizes 70M, 160M, 410M, 1B, 1.4B, 2.8B, 6.9B, 12B; Pile vs. deduplicated Pile twins.
- **Training:** about 300B tokens per model (≈1.5 epochs for the deduplicated runs) with the same batch size and data order for every size, for 143k optimiser steps.
- **Checkpoints:** log-spaced early checkpoints (steps 0, 1, 2, 4, …, 512) and then every 1,000 steps until step 143,000, giving 154 per model.
- **Controls:** the same data order across sizes, so *scale* can be separated from *data seen*.

## Method
There is no new algorithm; the contribution is a **controlled experimental design**. Any metric $M$ (loss, probe accuracy, MI estimate) can be evaluated on the grid
$$M(\text{size } s,\ \text{step } t,\ \text{layer } \ell,\ \text{data } \mathcal{D}_{\le t}),$$
with $\mathcal{D}_{\le t}$ known exactly because the dataloader order is fixed. Case-study methods:
- **Memorisation:** a sequence counts as memorised if greedy continuation of a 32-token prefix reproduces the next 32 tokens exactly. The paper studies how memorisation depends on *when* in training a sequence was seen, and finds it is well modelled by a Poisson process (position in training has little effect).
- **Term frequency:** correlation between pretraining frequency of numbers or terms and few-shot accuracy on arithmetic / QA, tracked over checkpoints.
- **Intervention:** retraining the final part of training on data with swapped gendered pronouns, to show that data interventions during training are possible.

## Key findings
- **Memorisation** is spread fairly evenly over the training order. Sequences seen late are not much more likely to be memorised than sequences seen early (consistent with a Poisson model), and memorisation grows with model size.
- **Term-frequency effects** on few-shot tasks *emerge during training*, mainly in larger models: the gap between high- and low-frequency terms appears after a substantial number of steps and grows with scale.
- **Gender-bias intervention:** changing pronoun frequencies in the later part of training reduces measured gender bias, which shows that interventions late in training work.

## Information-bottleneck lens
- Pythia does not measure IB quantities itself, but it is designed to make the question "**is there a fitting → compression phase in LLM representations?**" testable. Every checkpoint × layer × size is available, so $I(T_\ell^{(t)};X)$ and $I(T_\ell^{(t)};Y)$ proxies can be tracked.
- Memorisation results are the closest it comes to an IB view: memorisation is a form of high $I(\theta;\mathcal{D})$ that grows with capacity, and the paper does not observe a later "forgetting" phase that removes it.

## Limitations / critiques
- One architecture family and one data source (the Pile); hyperparameters were chosen for consistency, not for the best performance.
- Checkpoint spacing is every 1k steps after the early log-spaced ones. Fast transitions (e.g. the induction-head bump) need the dense early checkpoints.
- No optimiser states are released at every checkpoint. Exact resumption experiments are better done with OLMo (fully open training code, data and optimiser checkpoints).

## Connections
- **Probing Across Time (Liu et al., 2021)** and **ALBERT Embryology (Chiang et al., 2020):** earlier one-off checkpoint suites for MLMs. Pythia generalises this to causal LMs at many scales.
- **Induction heads (Olsson et al., 2022):** the phase change can be reproduced on Pythia checkpoints.
- **Layer by Layer (Skean et al., 2025)** and **High-Dimensional Abstraction Phase (Cheng et al., 2025):** both use Pythia checkpoints to track information-theoretic or geometric layer metrics over training.
- **Seed (Voita et al., 2019):** Pythia is the natural place to rerun the seed's LM analysis over time.

## Open questions / ideas
- Does the bottom-up layer profile of the seed paper appear in the same order across sizes, at the same *number of tokens*, or the same *fraction of training*?
- **Experiment (Pythia):** For all 8 sizes, compute at ~20 checkpoints (dense before step 2k, then every 10k) a k-NN / InfoNCE estimate of $I(h^{(\ell)}_t; x_t)$ (current token identity) and $I(h^{(\ell)}_t; x_{t+1})$ (next token) per layer, as in Voita et al. Overlay the curves on a token-count axis versus a fraction-of-training axis to find which one gives a consistent "bottleneck formation step" across scale. Use the deduplicated twins to test whether repeated data delays compression.
