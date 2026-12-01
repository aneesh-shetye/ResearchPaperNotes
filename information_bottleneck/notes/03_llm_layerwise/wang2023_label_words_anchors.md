# Label Words are Anchors: An Information Flow Perspective for Understanding In-Context Learning

**Authors:** Lean Wang, Lei Li, Damai Dai, Deli Chen, Hao Zhou, Fandong Meng, Jie Zhou, Xu Sun · **Venue / Year:** EMNLP 2023 · **Link:** [arXiv:2305.14160](https://arxiv.org/abs/2305.14160)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `in-context-learning` `saliency` `information-flow` `anchors` `compression`

## TL;DR
In in-context learning (ICL) for classification, **label words in the demonstrations act as anchors**: in **shallow layers**, semantic information from each demonstration is **aggregated into its label-word positions**; in **deep layers**, the model **extracts** from these label-word representations to make the final prediction. The hypothesis is supported by saliency-based flow metrics and by blocking experiments, and it motivates an anchor re-weighting method (reported **+16.7%** average accuracy over standard ICL), a demonstration-compression method that speeds up inference, and an error-analysis framework.

## Why it matters for this store
This is a clean example of a **downstream-task-specific information bottleneck in a decoder-only LLM**: for ICL classification, the whole demonstration context is compressed into a handful of token positions (the label words) in shallow layers. It shows that "what is kept vs. discarded" depends on the *task framing at inference*, not only on the pre-training objective as in the seed paper (Voita et al., 2019, arXiv:1909.01380).

## Problem & setup
- Models: GPT2-XL (1.5B) and GPT-J (6B).
- Tasks: text classification via ICL (e.g. SST-2 sentiment, TREC question type, AG News topic, EmoC emotion).
- Prompt: demonstrations "text + label word", followed by the query and a target position.

## Method
**Saliency** of attention for layer $\ell$ (summed over heads $h$), using the loss $\mathcal{L}(x)$:
$$I_\ell = \Big|\sum_h A_{h,\ell}\odot \frac{\partial \mathcal{L}(x)}{\partial A_{h,\ell}}\Big|.$$
Three flow quantities are averaged from this matrix:
- $S_{wp}$: from demonstration text $w$ to label words $p$ (aggregation);
- $S_{pq}$: from label words $p$ to the target position $q$ (extraction);
- $S_{ww}$: all other flows.

**Blocking:** set attention from text to label words (or label words to target) to zero in the first/last $k$ layers and measure accuracy/consistency change.

## Key findings
- In **shallow layers**, $S_{wp}$ dominates: information flows from demonstration text into label words. In **deep layers**, $S_{pq}$ dominates: the target reads from label words.
- **Blocking label-word aggregation in shallow layers severely hurts** ICL, while blocking it in deep layers has little effect; isolating non-label tokens has small impact.
- In deep layers, attention from the target to label words correlates with the final prediction — label-word representations act as **class prototypes**.
- **Applications:** (i) **anchor re-weighting** — learnable scalars on target→label-word attention — improves accuracy by **16.7% on average** over vanilla ICL; (ii) **Hidden_anchor compression** — cache only label-word hidden states as a compressed context — speeds up inference with limited accuracy loss; (iii) analysis of confusions via similarity of label-word key vectors.

## Information-bottleneck lens
- **Where is the bottleneck?** At the **label-word positions after the shallow layers**: demonstration information $X$ is compressed into a few vectors that retain what is relevant for the class variable $Y$ — a literal IB at specific tokens. The Hidden_anchor method operationalises this: the rest of the context can be discarded.
- **Task dependence:** the bottleneck is created by the ICL task format; a different format (e.g. generation) would route information differently. This extends the seed paper's objective-dependence to *prompt/task*-dependence at inference.
- Downstream task information is assembled in **shallow-to-middle layers** and consumed in deep layers — the deep layers mostly *read out* rather than build.
- Measured at **inference**.

## Limitations / critiques
- Mostly small/older models (GPT2-XL, GPT-J) and simple classification tasks with single-token labels.
- Saliency is gradient × attention — attention is not the only channel of information flow (residual/MLP ignored).
- Generality to instruction-tuned LLMs, generation tasks and many-shot settings is untested.

## Connections
- **Seed (Voita et al., 2019):** task-format-dependent compression, analogous to objective dependence.
- **Geva et al., 2023:** similar aggregate-then-extract pattern for factual recall (subject position as anchor).
- **Ferrando & Voita, 2024:** general attribution-based route extraction; could verify anchor routes at scale.
- **Yang et al., 2025, *Information Processing in LLMs: IB Theory*:** compress-into-task-space then decompress, explicitly framed with IB; proposes ICL compression in the same spirit.

## Open questions / ideas
- Estimate $I(T_{\text{label}};Y)$ vs. $I(T_{\text{label}};X_{\text{demo}})$ per layer to test whether anchors are IB-optimal.
- Do anchors exist in chain-of-thought or open-ended tasks (e.g. separator or "Answer:" tokens)?
- Track the emergence of anchor behaviour during pre-training as an ICL observability marker.
