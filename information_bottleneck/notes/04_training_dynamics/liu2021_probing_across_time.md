# Probing Across Time: What Does RoBERTa Know and When?

**Authors:** Leo Z. Liu, Yizhong Wang, Jungo Kasai, Hannaneh Hajishirzi, Noah A. Smith · **Venue / Year:** Findings of EMNLP 2021 · **Link:** [arXiv:2104.07885](https://arxiv.org/abs/2104.07885)
**Theme:** Observability during training · **Tags:** `probing` `checkpoints` `RoBERTa` `MLM` `knowledge-acquisition`

## TL;DR
The authors reproduce RoBERTa pretraining, save dense checkpoints, and run a large probe suite on every checkpoint: linguistic structure, factual knowledge, commonsense and reasoning. **Linguistic knowledge is acquired fast, early and stably, and similarly across pretraining domains. Factual and commonsense knowledge arrive more slowly and depend more on the domain. Reasoning is generally not acquired stably.**

## Why it matters for this store
This is the main "probe every checkpoint" template for transformer MLMs. It turns the end-of-training probing methods used next to the seed paper (Voita et al., 2019) into a time series. For an IB reading, the ordering (syntax → facts → reasoning) gives a hypothesis about which information a token representation keeps first and which it gives up later.

## Problem & setup
- **Model:** RoBERTa-base, pretrained from scratch by the authors so that intermediate checkpoints are available (later released).
- **Domains:** Pretraining corpora from different domains, to test whether the acquisition order depends on the data.
- **Probe families:**
  - *Linguistic:* POS, dependencies, constituents, and other structural or semantic tasks (edge-probing style, on frozen features).
  - *Factual / commonsense:* cloze-style knowledge probes (LAMA-type).
  - *Reasoning:* zero-shot probes of symbolic reasoning abilities (oLMpics-style).
  - *Downstream:* fine-tuning performance from checkpoints.

## Method
For checkpoint $\theta_t$ and layer $\ell$, a light probe $q_\phi$ is fitted on frozen features:
$$\mathcal{A}_{\text{task}}(t,\ell)=\mathrm{Acc}\Big(\arg\min_\phi \mathbb{E}\big[-\log q_\phi(y\mid h^{(\ell)}_{\theta_t}(x))\big]\Big).$$
Knowledge probes use the MLM head directly (no extra parameters), $\hat y=\arg\max_{v\in\mathcal{V}_y}p_{\theta_t}(v\mid \text{template}(s,r,[\text{MASK}]))$. Curves of $\mathcal{A}(t)$ are compared across tasks and domains. The quantities of interest are *when* each curve saturates and *how stable* it is afterwards.

## Key findings
- **Linguistic knowledge** reaches most of its final probe accuracy **early** in pretraining and stays stable, with little dependence on domain.
- **Factual and commonsense knowledge** are learned **more slowly** and are **more domain-sensitive**.
- **Reasoning** probes show **no stable acquisition**: curves are noisy or flat.
- **Downstream fine-tuning** gains mostly appear early, and later pretraining often gives small or no improvements on many tasks.
- Releasing checkpoints and code made the work reproducible (`leo-liuzy/probe-across-time`).

## Information-bottleneck lens
- **Fitting → compression?** Not measured with MI. The ordering fits a picture of *progressive fitting*: the cheap, high-frequency, locally predictive variables (syntax) are encoded first, and long-tail facts later. No clear compression phase is reported for linguistic probes; their accuracy saturates and stays flat. An MLM's need to rebuild the token (seed paper) may keep syntactic features alive.
- **What is preserved?** Information with high predictive value for masked-token reconstruction across contexts (syntax) is kept early and robustly. Information that is rare per context (facts) needs more steps.
- **Training-time metrics:** probe accuracy and zero-shot cloze accuracy per checkpoint, and fine-tuning curves.

## Limitations / critiques
- Probe accuracy confounds information content with decodability. There are no control tasks / selectivity or MDL probes, so "early syntax" could partly be "early linear syntax".
- One architecture size; the scale dependence is not studied.
- The reasoning probes are known to be brittle, so "not acquired" may reflect the probe design.

## Connections
- **ALBERT Embryology (Chiang et al., 2020):** a similar design that also finds non-monotone knowledge curves.
- **SVCCA learning dynamics (Saphra & Lopez, 2019):** POS before topic in LSTMs, the same ordering.
- **Sudden Drops in the Loss (Chen et al., 2024):** explains *how* the early syntax acquisition happens (an abrupt attention-structure transition).
- **Pythia (Biderman et al., 2023):** gives the infrastructure to repeat this at scale for causal LMs.
- **Seed (Voita et al., 2019):** an MLM objective, so it is the natural partner for the seed's MLM results.

## Open questions / ideas
- Does the same ordering hold in causal LLMs, where Voita's LM profile predicts steady *loss* of past-token information in upper layers?
- **Experiment (Pythia / OLMo):** Run a fixed probe battery (UPOS, dependency arcs, LAMA-TREx, a numerical-reasoning set) on every 2k-step Pythia-410M and -2.8B checkpoint and on matched OLMo-1B checkpoints. Use **MDL (online-code) probes** rather than accuracy, and report "first step reaching 90% of the final codelength reduction" per task and per layer. This turns "what is known when" into a codelength-over-time map that can be compared with the seed paper's MI-by-layer curves.
