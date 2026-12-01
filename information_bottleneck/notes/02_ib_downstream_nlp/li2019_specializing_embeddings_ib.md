# Specializing Word Embeddings (for Parsing) by Information Bottleneck

**Authors:** Xiang Lisa Li, Jason Eisner · **Venue / Year:** EMNLP-IJCNLP 2019 (Best Paper Award) · **Link:** [arXiv:1910.00163](https://arxiv.org/abs/1910.00163)
**Theme:** Task-dependent bottlenecks in (pre-LLM) Transformers · **Tags:** `VIB` `dependency-parsing` `discrete-tags` `compression` `ELMo` `multilingual`

## TL;DR
Li & Eisner put a variational information bottleneck (VIB) between frozen ELMo token embeddings and a dependency parser. The VIB compresses each token into either a discrete tag or a low-dimensional continuous vector that keeps only what helps parsing. The discrete version learns "tag sets" that keep most of the information in gold POS tags while parsing better at the same granularity. The continuous version improves parsing accuracy in 8 of 9 languages.

## Why it matters for this store
This is the cleanest pre-LLM example of a bottleneck **set explicitly by the downstream task**. The seed paper *observes* how a pretraining objective decides what a layer keeps. Li & Eisner *impose* a bottleneck whose relevance variable is a parse tree and then *inspect* what survives. It shows directly that the "right" compression of a contextual embedding depends on the task, and that much of the information in a general-purpose embedding is irrelevant to a given task.

## Problem & setup
- **Input:** frozen pretrained contextual embeddings for each token $x_i$. The method is framed for embeddings such as ELMo or BERT, and the main experiments use ELMo.
- **Task:** dependency parsing with a discriminative arc-factored parser, on Universal Dependencies treebanks in 9 languages.
- **Bottleneck variable:** $t_i$, either a discrete tag from $K$ classes or a continuous vector of small dimension.

## Method
The IB objective for the token code $T$ given embedding $X$ and parse $Y$:
$$\min_{p_\theta(t\mid x)} \; -I(Y;T) + \beta\, I(X;T).$$
Variational bound, with decoder (parser) $q_\phi(y\mid t)$ and a learned marginal $r(t)$:
$$\mathcal L = \mathbb E_{x,y}\,\mathbb E_{t\sim p_\theta(t\mid x)}\big[-\log q_\phi(y\mid t)\big] + \beta\,\mathbb E_x\,\mathrm{KL}\big(p_\theta(t\mid x)\,\|\,r(t)\big).$$
- *Discrete:* $p_\theta(t_i\mid x_i)$ is a softmax over $K$ tags and $r$ is a learned categorical. Training uses a continuous relaxation.
- *Continuous:* $p_\theta(t_i\mid x_i) = \mathcal N(\mu_\theta(x_i), \mathrm{diag}\,\sigma^2_\theta(x_i))$ with a learned Gaussian $r(t)$. Training uses the reparameterization trick.
- The parser sees only $t_{1..n}$, so all parsing information must pass through the bottleneck. Sweeping $\beta$ traces the trade-off between $I(X;T)$ and parse quality.
- The paper also controls how much the code may reveal about word *identity*, which encourages tags to generalize over words.

## Key findings
- **Discrete tags** retain most of the information in traditional POS annotations, while giving more accurate parsing than gold POS tags of the same granularity. The learned tags are a parsing-specialized refinement of POS.
- **Continuous codes** give a more accurate parser in 8 of 9 languages than the uncompressed or conventionally reduced baselines (see the paper for the exact comparison set). Discarding task-irrelevant information helps, most plausibly by reducing overfitting.
- Qualitative inspection shows learned tags grouping words by syntactic behaviour, such as attachment preferences, not only by part of speech.

## Information-bottleneck lens
- **Bottleneck location:** an explicit per-token stochastic layer between a frozen encoder and the task head.
- **Set by the task:** the relevance variable is the dependency tree. Information about lexical semantics, sentiment and the like, which matters for other tasks, is squeezed out because it does not reduce parse loss. A different $Y$ (for example NER) would carve out a different code from the *same* $X$.
- **Compression vs. preservation:** at moderate $\beta$ the code keeps POS-like and attachment-relevant distinctions and drops fine-grained identity. The VIB rate $\mathrm{KL}(p\|r)$ upper-bounds $I(X;T)$ and acts as a measurable "how much was kept" during training.
- **When:** the bottleneck is learned during *task training*, and the codes are then inspected at inference.

## Limitations / critiques
- The encoder is frozen, so only a post-hoc bottleneck on top of it is learned. The model's internal layers are not reshaped.
- Gains are reported against a parser on the same embeddings. Whether they hold against stronger fine-tuned encoders is not established here.
- The VIB rate is only an upper bound on $I(X;T)$, and the bound's tightness is not analysed.

## Connections
- **Seed (Voita et al., 2019):** an explicit, supervised counterpart to the seed paper's emergent, objective-driven bottleneck.
- **Variational Information Bottleneck for Effective Low-Resource Fine-Tuning:** the same VIB machinery at sentence level, applied to fine-tuning BERT for classification.
- **An Information Bottleneck Approach for Controlling Conciseness in Rationale Extraction:** a VIB with a discrete (mask) bottleneck on the input side.
- **Information-Theoretic Probing with MDL:** VIB-style variational coding also underlies the variational MDL estimator.

## Open questions / ideas
- Apply the same per-token VIB at *different layers* of a frozen LM, with different task heads, to get a task × layer map of "minimal sufficient code size".
- Does the learned tag inventory change when the bottleneck is placed on an LM-trained vs. an MLM-trained vs. an MT-trained encoder (the seed paper's three objectives)?
- Use the VIB rate as a training-time observability signal while fine-tuning LLMs.
