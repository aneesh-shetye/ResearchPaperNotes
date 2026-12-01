# DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models

**Authors:** Yung-Sung Chuang, Yujia Xie, Hongyin Luo, Yoon Kim, James Glass, Pengcheng He · **Venue / Year:** ICLR 2024 · **Link:** [arXiv:2309.03883](https://arxiv.org/abs/2309.03883)
**Theme:** Observability at inference: layer-wise read-outs, internal-state signals and exploiting the bottleneck at inference · **Tags:** `contrastive-decoding` `early-exit-heads` `factuality` `layer-contrast` `JSD`

## TL;DR
DoLa decodes each token by contrasting the final layer's next-token log-probabilities with those of a dynamically chosen "premature" earlier layer, both read out with the model's own LM head (logit lens). It amplifies what changes in late layers, where factual knowledge appears to emerge. This improves truthfulness (e.g. TruthfulQA) of LLaMA models with no retrieval and no fine-tuning.

## Why it matters for this store
DoLa is the clearest example of **exploiting a layer-wise read-out at inference**. The difference between what early and late layers "know" is used directly as a decoding signal. It assumes that information resolved late (factual content) is the useful part of the signal, while early-layer predictions carry generic, linguistically plausible but low-information guesses. This is a functional use of the seed paper's (Voita et al., 2019) observation that information about the output builds up across layers.

## Problem & setup
LLMs hallucinate facts even when the correct knowledge is present internally. Models: LLaMA-1 (7B–65B). Benchmarks: TruthfulQA (multiple-choice and open-ended), FACTOR (news/wiki), StrategyQA and GSM8K with chain-of-thought, plus GPT-4-judged instruction following (Vicuna QA).

## Method
For layer $j$ define the early-exit distribution $q_j(x_t) = \mathrm{softmax}(\phi(h_t^{(j)}))_{x_t}$, with $\phi$ the model's LM head (as in the logit lens). The mature layer is $N$ (final). The premature layer $M$ is chosen *per token* from a candidate bucket $\mathcal{J}$ of layers as the one most different from the final layer:
$$
M = \arg\max_{j\in\mathcal{J}} \mathrm{JSD}\big(q_N(\cdot\mid x_{<t})\,\|\,q_j(\cdot\mid x_{<t})\big).
$$
The output is
$$
\hat p(x_t) = \mathrm{softmax}\big(\mathcal{F}(q_N(x_t), q_M(x_t))\big),\quad
\mathcal{F} = \begin{cases}\log \dfrac{q_N(x_t)}{q_M(x_t)} & x_t \in \mathcal{V}_{\text{head}}\\ -\infty & \text{otherwise}\end{cases}
$$
with an **adaptive plausibility constraint** $\mathcal{V}_{\text{head}} = \{x : q_N(x) \ge \alpha \max_w q_N(w)\}$, which keeps only tokens the final layer finds plausible. A repetition penalty counters DoLa's tendency to repeat.

## Key findings
- On TruthfulQA, DoLa improves LLaMA-family models by roughly 12–17 absolute percentage points (as stated in the abstract), at little extra latency.
- Gains also on FACTOR and on CoT reasoning (StrategyQA, GSM8K), so it helps more than short-answer factual QA.
- **Layer-wise JSD analysis:** for easy or function tokens, the early-exit distributions agree with the final layer from relatively early on. For important entity or fact tokens (e.g. a date or a name), JSD stays high until late layers. That is, factual content "changes its mind" late.
- Choosing the premature layer dynamically per token is competitive with or better than the best fixed premature layer found on validation data, which lowers sensitivity to the layer choice.

## Information-bottleneck lens
DoLa treats the inference-time residual stream as a sequence of increasingly informative estimates of $Y$ = next token. The log-ratio $\log q_N/q_M$ isolates the *information added between layers $M$ and $N$*, roughly the pointwise contribution of late-layer computation to $I(h; Y)$. The JSD finding indicates that the information a token needs is **task- and token-type-dependent in depth**. Syntactic or predictable tokens are resolved (compressed into a confident prediction) mid-network, while knowledge-heavy tokens rely on late layers, consistent with ROME's late attention site. The bottleneck is "where does the prediction stop changing", and it varies per token at inference.

## Limitations / critiques
- Relies on the logit lens for early layers, so the bias and brittleness found by Belrose et al. affect the contrast. Tuned-lens read-outs might help.
- The bucket of candidate layers and $\alpha$ are hyperparameters chosen on validation data.
- Evaluated mainly on LLaMA-1. Whether the gains hold for newer, instruction-tuned models and for long-form generation needs to be checked separately; it should not be assumed.
- It amplifies late-layer changes, which can also amplify late-layer *errors*.

## Connections
- **interpreting GPT: the logit lens:** the read-out DoLa contrasts. **Tuned Lens:** a possible better-calibrated premature distribution.
- **Confident Adaptive Language Modeling:** the dual use of the same signal. CALM *stops* when layers agree, DoLa *contrasts* when they disagree.
- **Locating and Editing Factual Associations in GPT:** offers a mechanistic story (late attention moves recalled attributes to the output) for why factual tokens resolve late.
- **Seed paper:** an inference-time exploitation of depth-wise information accumulation under the LM objective.

## Open questions / ideas
- Is the JSD-selected premature layer a usable per-token *uncertainty* or *hallucination* signal (cf. SEPs, INSIDE)?
- **Experiment:** on Llama-3-8B, log the DoLa-selected premature layer $M_t$ and $\mathrm{JSD}_t$ for every generated token on TriviaQA (factual), WMT EN→DE (translation) and GSM8K (reasoning). Compare the distributions of $M_t$ across tasks, and correlate the sequence-level mean $\mathrm{JSD}$ over answer tokens with correctness (AUROC). Repeat with tuned-lens read-outs in place of the logit lens to check whether the "late factual resolution" is a read-out artefact.
