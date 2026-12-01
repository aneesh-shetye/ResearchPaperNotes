# Efficient Streaming Language Models with Attention Sinks

**Authors:** Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis · **Venue / Year:** ICLR 2024 · **Link:** [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
**Theme:** Observability at inference: layer-wise read-outs, internal-state signals and exploiting the bottleneck at inference · **Tags:** `attention-sinks` `KV-cache` `streaming` `long-context` `StreamingLLM`

## TL;DR
Autoregressive LLMs put disproportionate attention on the first few tokens regardless of their content. These are "attention sinks". Window attention breaks once those initial tokens are evicted from the KV cache. StreamingLLM keeps the KV entries of a few initial sink tokens plus a rolling window of recent tokens, which gives stable language modelling over very long streams without fine-tuning and up to a 22.2× speedup over sliding-window recomputation.

## Why it matters for this store
Attention sinks are an **architecture-level, inference-time observable**: a routing pattern in which much of the attention mass goes to a few positions that carry little semantic information. In an observability programme, sinks are both (i) a phenomenon to measure (how much attention capacity is spent on "no-op" routing at each layer) and (ii) a confound for read-outs and patching (attention maps and attribution are dominated by sinks). In IB terms, sinks show how the model implements a *default, information-free* channel, a way to "not write" information, which is relevant to how compression is carried out mechanistically.

## Problem & setup
Goal: deploy LLMs on unbounded streams (multi-round dialogue) with constant memory. Models: Llama-2 (7B–70B), MPT, Falcon, Pythia. Baselines: dense attention (fails beyond the pretraining length), window attention (fails once the initial tokens are evicted) and sliding window with recomputation (accurate but slow). Additional pre-training experiments on 160M-parameter models test a dedicated sink token.

## Method
**Observation.** Attention maps in most layers and heads put large weight on the first token(s). The explanation offered is that softmax forces attention weights to sum to one:
$$
\mathrm{softmax}(z)_i = \frac{e^{z_i}}{e^{z_1} + \sum_{j=2}^{N} e^{z_j}},
$$
so a head that has nothing relevant to attend to must still put its mass somewhere. Initial tokens are visible to every later position in causal training, so they become the learned dump. Evicting them changes the softmax denominator and wrecks the distribution.

**StreamingLLM.** The KV cache is $[\text{sink tokens (e.g. 4)}] \cup [\text{most recent } W \text{ tokens}]$. Positional information (RoPE/ALiBi) is assigned by position *within the cache*, not in the original text.

**Pre-training with a sink token.** Prepend a learnable placeholder token to every training sample. One dedicated sink is then enough at deployment. A "SoftMax-off-by-one"-style zero sink variant is also compared.

## Key findings
- Window attention's perplexity explodes as soon as the first tokens leave the cache. Keeping ~4 initial tokens restores perplexity close to the sliding-window-recompute baseline.
- The *content* of the initial tokens matters little. Replacing them with newline tokens works nearly as well, which suggests that the absolute position (being first) is what makes them sinks.
- StreamingLLM keeps perplexity stable on streams of up to 4 million tokens across several model families, with up to 22.2× speedup over sliding-window recomputation.
- Models pre-trained with a dedicated learnable sink token keep streaming performance with only that sink, while vanilla models need several initial tokens.
- StreamingLLM does **not** extend the effective context: information outside the window is lost.

## Information-bottleneck lens
Sinks make visible a form of *routing sparsity*: in many heads and layers, the useful information flow is "nothing", and the model encodes this by attending to a near-constant key and value. This is a mechanism by which a layer can **refrain from moving information**, a prerequisite for selective compression. When a head's task-relevant input is absent, the sink lets it contribute a near-zero update. How much attention mass goes to sinks per layer is therefore a crude, inference-time proxy for *how much a layer is actually routing*. It plausibly depends on the task (e.g. copy-heavy tasks like translation vs open-ended generation). The paper measures this at inference only. Sink formation itself is a training-time artefact of the causal-LM objective and softmax normalisation.

## Limitations / critiques
- The softmax-sum-to-one explanation is a hypothesis supported by intervention, not a full mechanistic account (see Massive Activations for a complementary one).
- StreamingLLM preserves fluency, not memory. Retrieval of evicted content fails.
- Mainly perplexity and streaming QA evaluations. Long-range reasoning is not addressed.

## Connections
- **Massive Activations in Large Language Models:** shows that sink tokens carry huge activations in a few fixed dimensions that act as bias terms. This is a mechanistic explanation of the same phenomenon.
- **INSIDE:** its feature clipping of extreme activations interacts with sink tokens' outlier features.
- **Locating and Editing Factual Associations in GPT / Patchscopes:** patching analyses should exclude or control for sink positions.
- **Confident Adaptive Language Modeling:** another efficiency method exploiting internal redundancy.
- **Seed paper:** a reminder that layer-wise MI estimates per token can be skewed by positional "no-op" tokens.

## Open questions / ideas
- Does the fraction of attention to sinks per layer anti-correlate with that layer's contribution to task-relevant MI?
- **Experiment:** on Llama-3-8B, compute for each layer $\ell$ and head the mean attention mass on position 0 (the sink share) for prompts from LM text, EN→DE translation, extractive QA and arithmetic. In parallel, compute per-layer ΔKL of the tuned-lens prediction ($\mathrm{KL}(p_L\|q_{\ell-1}) - \mathrm{KL}(p_L\|q_\ell)$) as "information added". Correlate sink share with information added across layers and tasks. Then ablate the sink (replace its KV with the mean over positions) at single layers, to test whether layers with a high sink share are the ones the task can skip.
