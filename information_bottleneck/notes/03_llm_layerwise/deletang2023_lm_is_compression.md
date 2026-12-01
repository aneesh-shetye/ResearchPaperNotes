# Language Modeling Is Compression

**Authors:** Grégoire Delétang, Anian Ruoss, Paul-Ambroise Duquenne, Elliot Catt, Tim Genewein, Christopher Mattern, Jordi Grau-Moya, Li Kevin Wenliang, Matthew Aitchison, Laurent Orseau, Marcus Hutter, Joel Veness · **Venue / Year:** ICLR 2024 (arXiv Sep 2023) · **Link:** [arXiv:2309.10668](https://arxiv.org/abs/2309.10668)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `compression` `arithmetic-coding` `scaling-laws` `in-context-learning` `MDL`

## TL;DR
Because maximising log-likelihood is equivalent to minimising code length under arithmetic coding, any predictive model is a lossless compressor (and vice versa). Using this lens, large LMs are shown to be **strong general-purpose compressors**: Chinchilla 70B, trained mostly on text, compresses ImageNet patches to **43.4%** and LibriSpeech audio to **16.4%** of raw size, beating domain-specific PNG (58.5%) and FLAC (30.3%). Counting model size in the compression rate reshapes scaling laws, tokenisation is shown to act as pre-compression that does not generally help, and any compressor (e.g. gzip) can be turned into a conditional generative model.

## Why it matters for this store
This paper supplies the *output-level* information-theoretic framing for everything else in the theme: the LM objective is literally a compression objective on the data stream. Where the seed paper (Voita et al., 2019, arXiv:1909.01380) studied what *internal* representations keep about input vs. output tokens under different objectives, Delétang et al. quantify the *end-to-end* compression achieved by the LM objective and show that in-context learning is what makes LLMs good compressors of novel modalities. It sets up the question of how this external compression relates to internal layer-wise bottlenecks.

## Problem & setup
- Models: Chinchilla (1B–70B), smaller transformers trained from scratch on enwik8/enwik9, and classical compressors (gzip, LZMA2, PNG, FLAC).
- Data: enwik9 (text), ImageNet patches (images, serialised to bytes), LibriSpeech (audio), with fixed byte-level contexts (models see 2048-byte chunks).
- Metric: **compression rate** = compressed size / raw size; **adjusted rate** includes model parameters in the compressed size.

## Method
For a sequence $x_{1:n}$ and model $\hat\rho$, arithmetic coding achieves code length within ~2 bits of
$$\ell_{\hat\rho}(x_{1:n}) = -\sum_{t=1}^{n}\log_2 \hat\rho(x_t\mid x_{<t}),$$
so the expected code length equals the cross-entropy $H(\rho,\hat\rho)$ — the LM training loss. The **adjusted compression rate** accounts for the description length of the model:
$$\text{rate}_{\text{adj}} = \frac{\ell_{\hat\rho}(x_{1:n}) + |\hat\rho|}{|x_{1:n}|}.$$
Conversely, a compressor $c$ induces a distribution $\rho_c(x)\propto 2^{-\ell_c(x)}$ that can be sampled for generation.

## Key findings
- Chinchilla 70B achieves **43.4%** on ImageNet patches and **16.4%** on LibriSpeech, vs. PNG **58.5%** and FLAC **30.3%** — general-purpose compression via **in-context learning** (the model adapts to the modality within its context).
- **Scaling laws for compression:** with the adjusted rate, larger models are better only up to a dataset-size-dependent point; for a fixed dataset there is an optimal model size — classical LM scaling laws ignore model description length.
- **Tokenisation** is a form of pre-compression; it generally does **not** improve final compression rates for large models (it mainly increases effective context).
- **Compressors as generators:** gzip etc. can be used as (weak) conditional generative models.
- Context length limits compression of long-range structure (models only see a short byte window).

## Information-bottleneck lens
- The LM objective minimises $H(\rho,\hat\rho)$, i.e. maximises predictive information about the next symbol; it says nothing about discarding input information *per se*. The **internal** IB (forget input identity, keep next-token-relevant features) seen in the seed paper and in layer-wise studies is the mechanism by which the model implements a good *predictive code*; this paper measures the code, not the bottleneck.
- Task dependence enters via **in-context adaptation**: the same weights compress images or audio by conditioning — compression quality is a property of (model, context, modality).
- Downstream task performance per layer is not studied. Analysis is at **inference** (plus some models trained for the scaling analysis).

## Limitations / critiques
- Byte-level contexts of 2048 bytes are short; compression of large files is limited and impractical (very slow, enormous model size).
- Compression rate (raw) ignores model size; adjusted rate makes LLMs uncompetitive except for huge datasets — the "beats PNG/FLAC" result is about predictive power, not practical compression.
- Says little about *where* inside the network compression happens.

## Connections
- **Seed (Voita et al., 2019):** output-level complement to internal MI analysis of the LM objective.
- **Huang et al., 2024, *Compression Represents Intelligence Linearly*:** uses compression (BPC) as a predictor of downstream ability.
- **Wang et al., 2023, *Label Words are Anchors*:** an internal mechanism of in-context adaptation that this paper relies on.
- **Skean et al., 2025; Cheng et al., 2024:** internal geometric compression; relation to external code length is open.

## Open questions / ideas
- Relate per-layer compression (e.g. matrix entropy, ID) to the model's achieved code length across checkpoints.
- Is there an MDL/IB trade-off visible internally: do models with better adjusted compression have narrower mid-layer bottlenecks?
- Use per-token code length as an inference-time observability signal for "surprise" and compare it with layer-wise route/entropy changes.
