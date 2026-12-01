# An Information Bottleneck Approach for Controlling Conciseness in Rationale Extraction

**Authors:** Bhargavi Paranjape, Mandar Joshi, John Thickstun, Hannaneh Hajishirzi, Luke Zettlemoyer · **Venue / Year:** EMNLP 2020 · **Link:** [arXiv:2005.00652](https://arxiv.org/abs/2005.00652)
**Theme:** Task-dependent bottlenecks in (pre-LLM) Transformers · **Tags:** `VIB` `rationales` `interpretability` `sparsity-prior` `ERASER` `BERT`

## TL;DR
The paper frames rationale extraction as an **information bottleneck on the input**. A BERT-based explainer selects a sparse subset of sentences (a mask $z$), and a separate task model predicts the label *only* from the masked input. A KL term toward a sparse Bernoulli prior sets the rationale length directly. The method outperforms norm-based sparsity baselines on ERASER tasks, and a semi-supervised variant with a small amount of human rationale supervision narrows the gap to fully supervised models.

## Why it matters for this store
Here the bottleneck is set over **which parts of the input survive**, and the downstream task decides which parts those are. It is an explicit, interpretable version of what the seed paper observes implicitly: the objective decides what information about the input is kept. The prior sparsity $\pi$ is a single, readable knob on the size of the bottleneck, which is useful for observability experiments.

## Problem & setup
- **Tasks:** ERASER benchmark datasets (e.g., FEVER, MultiRC, BoolQ, Movie Reviews, Evidence Inference), which pair labels with human-annotated rationales.
- **Architecture:** explainer $p_\theta(z\mid x)$ over sentence-level Bernoulli masks, and a task predictor $q_\phi(y\mid z\odot x)$, both BERT-based.
- **Goal:** good task performance from short rationales that agree with human annotations.

## Method
IB objective on the masked input $\tilde x = z\odot x$:
$$\min\; -I(\tilde X; Y) + \beta\, I(X; \tilde X).$$
Variational bound:
$$\mathcal L = \mathbb E_{x,y}\,\mathbb E_{z\sim p_\theta(z\mid x)}\big[-\log q_\phi(y\mid z\odot x)\big] + \beta\,\mathrm{KL}\big(p_\theta(z\mid x)\,\|\,r(z)\big),$$
with a factorized prior $r(z)=\prod_j \mathrm{Bernoulli}(\pi)$. The prior probability $\pi$ is the **desired fraction of sentences kept**, which gives direct control of conciseness instead of a soft norm penalty. Sampling uses a Gumbel-softmax / relaxed Bernoulli for gradients. At test time the top-scoring sentences are kept.

**Semi-supervised variant:** add a cross-entropy term on $z$ for the small subset of examples with human rationales.

## Key findings
- Compared with norm-minimization sparsity (penalizing $\|z\|$), the IB objective gives better task performance at matched rationale length and better agreement with human rationales.
- The sparsity prior $\pi$ controls rationale length predictably. Norm penalties can collapse to all-or-nothing masks.
- With rationale supervision on a small fraction of training examples, the semi-supervised model closes much of the gap to fully supervised rationale models.
- Task performance usually stays below that of a model reading the full input, which is the expected cost of a tight bottleneck.

## Information-bottleneck lens
- **Bottleneck location:** the input layer, in the form of discrete sentence selection. Compression is literal deletion of input.
- **Set by the task:** which sentences survive is decided by $q_\phi(y\mid\tilde x)$. For a fact-verification label the kept evidence differs from a sentiment label's on the same document, so the same $x$ gives task-specific $\tilde x$.
- **Prior as bottleneck size:** $\pi$ sets the expected $I(X;\tilde X)$ budget in an interpretable way, as roughly the fraction of the input transmitted.
- **When:** learned during training and read out at inference as an explanation. It is both an IB-training method and an observability tool.

## Limitations / critiques
- Sentence-level granularity is coarse. Token-level masks are harder to optimize.
- Sufficiency of the rationale for a *separately trained* predictor does not guarantee faithfulness to a single end-to-end model's reasoning.
- The KL to a fixed-rate Bernoulli prior controls *length* rather than true mutual information content.

## Connections
- **Seed (Voita et al., 2019):** an input-side, explicit counterpart of objective-driven information loss.
- **Specializing Word Embeddings (for Parsing) by Information Bottleneck:** the same VIB recipe with a learned discrete code. Here the code is a selection over input.
- **Variational Information Bottleneck for Effective Low-Resource Fine-Tuning:** a VIB on the sentence representation instead of the input.
- **InfoBERT:** another case of choosing *which* input features to keep, there driven by robustness.

## Open questions / ideas
- Use IB rationale masks as an observability probe on LLMs: which context sentences survive a tight bottleneck for a given question, and does this match attention or attribution?
- Sweep $\pi$ and plot task performance against $\pi$, as an empirical "information plane" per task. Do different tasks have different knees?
- Move the bottleneck into an intermediate layer by masking hidden states instead of input sentences.
