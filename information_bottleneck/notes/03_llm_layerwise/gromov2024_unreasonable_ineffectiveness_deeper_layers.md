# The Unreasonable Ineffectiveness of the Deeper Layers

**Authors:** Andrey Gromov, Kushal Tirumala, Hassan Shapourian, Paolo Glorioso, Daniel A. Roberts · **Venue / Year:** ICLR 2025 (arXiv Mar 2024) · **Link:** [arXiv:2403.17887](https://arxiv.org/abs/2403.17887)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `layer-pruning` `representation-similarity` `QLoRA` `knowledge-localisation`

## TL;DR
A simple layer-pruning recipe for open-weight LLMs — find the block of $n$ consecutive layers whose input and output representations are most similar, delete it, then "heal" with a small QLoRA fine-tune — shows that **performance on question-answering benchmarks degrades very little until a large fraction (up to roughly half) of the layers is removed**, at which point it collapses. The removed layers are predominantly **deep** ones, suggesting that shallow layers carry much of the knowledge and that current pre-training under-uses deep parameters.

## Why it matters for this store
If deep layers can be removed with minimal impact on downstream tasks, the representations they transform must change little — the residual stream is already near its "final" content well before the output. This is strong functional evidence for where the effective information bottleneck sits in LLMs and complements the seed paper's (Voita et al., 2019, arXiv:1909.01380) finding that upper LM layers mainly reformat representations toward next-token prediction rather than add new input information.

## Problem & setup
- Models: open-weight LLM families (Llama-2, Qwen, Mistral, Phi and others) at sizes up to ~70B.
- Evaluation: QA benchmarks (MMLU, BoolQ) and autoregressive validation loss on C4.
- Healing: parameter-efficient fine-tuning (QLoRA) on C4, feasible on a single A100.

## Method
Angular distance between residual-stream representations of the last token at layer $\ell$ and $\ell+n$:
$$d\big(x^{(\ell)},x^{(\ell+n)}\big) = \frac{1}{\pi}\arccos\!\left(\frac{x^{(\ell)}_T\cdot x^{(\ell+n)}_T}{\|x^{(\ell)}_T\|\,\|x^{(\ell+n)}_T\|}\right),$$
averaged over a dataset. For each $n$, prune the block $[\ell^*, \ell^*+n)$ with $\ell^*(n)=\arg\min_\ell d(x^{(\ell)},x^{(\ell+n)})$, then heal with QLoRA. A simpler baseline removes the deepest layers (excluding the final one).

## Key findings
- **Sharp transition on QA:** MMLU/BoolQ accuracy is nearly flat as layers are pruned, then drops to random-guess level beyond a model-dependent critical fraction — for larger models this can be **around half the layers** (qualitatively; see paper per model).
- **Loss vs. QA divergence:** without healing, C4 validation loss rises smoothly with pruning; healing largely repairs the loss, while the QA collapse point is less affected by healing — knowledge QA and next-token loss are "stored" differently.
- **Deep layers are most similar to their neighbours:** the optimal blocks to prune are generally deep (but not the final layer); the simple "drop the deepest layers" heuristic performs comparably after healing.
- Interpretation: shallow layers likely play the critical role in **storing knowledge**, and deep layers are under-utilised by current training.

## Information-bottleneck lens
- Small angular change across many deep layers means $I(X; T_{\ell+n}) \approx I(X; T_\ell)$ for the relevant content: the representation has already passed its bottleneck by mid-depth, and deep layers mostly refine toward the output distribution (cf. Lad et al.'s "prediction ensembling" and "residual sharpening").
- Task-dependence: the information needed for **knowledge QA** appears to be in place earlier than what is needed for **exact next-token loss** — exactly the type of objective/task-dependent bottleneck location that the seed paper found across MT/LM/MLM. Downstream QA performance is effectively saturated by **intermediate depth**.
- Measured at **inference** (plus small post-hoc fine-tuning); no training-dynamics analysis.

## Limitations / critiques
- QA benchmarks are multiple-choice and may be dominated by shallow knowledge retrieval; generation, long-context and reasoning tasks may rely more on deep layers.
- Cosine/angular similarity of the last-token residual is a crude proxy; small angles can still encode important low-norm directions.
- Healing introduces new parameters and confounds "what the layers did" with "what fine-tuning recovers".

## Connections
- **Seed (Voita et al., 2019):** top LM layers reformat for prediction.
- **Lad et al., 2024:** robustness to middle-layer deletion without fine-tuning; complementary depth profile.
- **Skean et al., 2025; Cheng et al., 2024:** intermediate representations are already sufficient for many downstream tasks.
- **Geva et al., 2023:** early MLPs enrich subject representations — consistent with shallow knowledge storage.

## Open questions / ideas
- Which downstream tasks move the collapse point deeper (e.g. math, code, multi-step reasoning)?
- Track layer-to-layer angular distance during pre-training as an observability signal for "dead depth".
- Does an explicit IB regulariser on deep layers make them more useful or more prunable?
