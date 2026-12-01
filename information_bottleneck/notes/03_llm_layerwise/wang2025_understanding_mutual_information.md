# Rethinking the Understanding Ability across LLMs through Mutual Information

**Authors:** Shaojie Wang, Sirui Ding, Na Zou · **Venue / Year:** ACL 2025 (long; arXiv May 2025) · **Link:** [arXiv:2505.23790](https://arxiv.org/abs/2505.23790)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `mutual-information` `Fano` `token-recoverability` `encoder-vs-decoder` `forgetting`

## TL;DR
The authors define a model's "understanding" of a sentence as the **mutual information between the input sentence and its latent representation**, decompose it to the token level, and derive a **computable lower bound via Fano's inequality** in terms of **token-level recoverability** — how well the original tokens can be decoded (by a linear decoder) from a sentence embedding. Layer-wise analysis shows that **encoder-only models retain more input information than decoder-only ones**, and that **decoder-only LLMs display a late-layer "forgetting" pattern**: input information is first enhanced and then discarded in upper layers. Fine-tuning to maximise recoverability improves downstream understanding.

## Why it matters for this store
This is essentially a direct LLM-scale replication of the seed paper's (Voita et al., 2019, arXiv:1909.01380) core finding with a principled MI bound: under the LM (next-token) objective, upper layers **forget input-token identity**, whereas MLM/encoder representations keep it. It provides an inference-time, layer-wise MI observability tool and links input retention to downstream understanding performance.

## Problem & setup
- Models: encoder-only (BERT/RoBERTa-style) and decoder-only LLMs across families and sizes.
- Data: sentence/document datasets such as AG News, IMDB, Yelp, Amazon reviews.
- Representation: per-layer sentence embedding (pooled hidden states).

## Method
Understanding as $I(X;Z)$ where $X=(x_1,\dots,x_n)$ and $Z=f_\ell(X)$. Token-level decomposition uses $I(X;Z)\ge\sum_i I(x_i;Z)$-style bounds (under assumptions), and **Fano's inequality** lower-bounds each token term by recoverability:
$$I(x_i;Z) \;\ge\; H(x_i) - h_b(P_e) - P_e\log(|\mathcal{V}|-1),$$
where $P_e$ is the error of the best decoder predicting $x_i$ from $Z$ and $\mathcal{V}$ the vocabulary. In practice a **linear decoder** is trained to reconstruct tokens from $Z$, its accuracy estimating $1-P_e$; higher recoverability ⇒ higher MI lower bound.

## Key findings
- **Encoder > decoder** in retained input information at comparable scale.
- **Decoder-only late-layer forgetting:** recoverability (and the MI bound) rises through early/middle layers, then **drops in upper layers** — information about input tokens is discarded as the representation specialises for next-token prediction.
- Recoverability is proposed as an MI-aligned proxy for understanding ability across models (implication, consistent with the forgetting pattern: in decoders, the representation richest in input information is an **intermediate** one; see paper for its exact downstream comparisons).
- **Fine-tuning to maximise token recoverability** improves zero-shot/downstream understanding (qualitative; see paper for numbers).

## Information-bottleneck lens
- **Where is the bottleneck?** In decoder-only LLMs, the input-information term $I(X;Z_\ell)$ is maximal at intermediate layers and **compressed in upper layers** — exactly the seed paper's "forget the past" behaviour for LM-trained transformers; MLM encoders do not compress input identity as strongly (seed: MLM reconstructs token identity at the top).
- **Task dependence:** for "understanding" tasks (classification of sentence content), retaining input information is beneficial, so the decoder's late-layer compression is a *mismatch* between pre-training objective and downstream task — the reason intermediate layers win.
- Input information (and, by the paper's argument, understanding-relevant information) **peaks at intermediate layers** for decoders.
- Measured at **inference**; with a **fine-tuning** intervention.

## Limitations / critiques
- Fano-based bound with a linear decoder is loose and probe-dependent; sentence-level MI is approximated by token-level terms under independence-type assumptions.
- Input-retention ≠ understanding: some tasks benefit from discarding surface details.
- Model coverage and pooling choices affect encoder/decoder comparisons.

## Connections
- **Seed (Voita et al., 2019):** closest LLM-scale confirmation of LM-objective input forgetting vs MLM retention.
- **Skean et al., 2025:** autoregressive vs MLM entropy profiles; intermediate layers best.
- **Chang et al., 2025, *Generalization Ridge*:** complementary MI with the *target* peaking mid/upper-middle.
- **Razzhigaev et al., 2023:** encoder vs decoder geometric differences.

## Open questions / ideas
- Plot recoverability vs. predictive information jointly (an IB plane) per layer for decoder LLMs.
- Does recoverability-maximising fine-tuning shift the ID peak (Cheng et al.) or the generalisation ridge?
- Track the onset of late-layer forgetting during pre-training as an observability signal.
