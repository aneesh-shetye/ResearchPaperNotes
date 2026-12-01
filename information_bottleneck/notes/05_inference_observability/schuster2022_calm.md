# Confident Adaptive Language Modeling

**Authors:** Tal Schuster, Adam Fisch, Jai Gupta, Mostafa Dehghani, Dara Bahri, Vinh Q. Tran, Yi Tay, Donald Metzler · **Venue / Year:** NeurIPS 2022 (oral) · **Link:** [arXiv:2207.07061](https://arxiv.org/abs/2207.07061)
**Theme:** Observability at inference: layer-wise read-outs, internal-state signals and exploiting the bottleneck at inference · **Tags:** `early-exit` `adaptive-compute` `confidence-measures` `risk-control` `T5` `machine-translation`

## TL;DR
CALM lets an encoder–decoder LM exit early from the decoder stack *per generated token*. It decides when an intermediate layer's prediction is "good enough" using a confidence measure, with thresholds calibrated by distribution-free risk control so that the full sequence provably stays close to the full model's output. It reports speedups of up to about 3× on summarisation, machine translation and QA while maintaining quality.

## Why it matters for this store
CALM puts the seed paper's observation to work. If intermediate representations already carry enough information about the next token, the remaining layers are redundant *for that token*. The confidence measures are inference-time signals of whether the information needed for the output has already passed through the bottleneck. One of the three tasks is **machine translation**, the seed paper's (Voita et al., 2019) MT objective, so CALM gives a directly comparable inference-side view: how many decoder layers different tokens need under an MT-trained model.

## Problem & setup
Models: T5 v1.1 encoder–decoder (decoder early-exit). Tasks: CNN/DailyMail summarisation, WMT EN→FR translation, SQuAD open-ended QA. Constraints: either *textual consistency* (the early-exit output stays close to the full model's output) or *risk consistency* (the quality relative to references does not degrade by more than $\delta$ with high probability).

## Method
At decoding step $t$ and decoder layer $i$, compute a confidence $c_t^i$ and exit if $c_t^i \ge \lambda_t^i$, predicting with the shared output head on $d_t^i$. Three confidence measures:
1. **Softmax response:** $c = p_{(1)} - p_{(2)}$, the gap between the top-2 probabilities of $\mathrm{softmax}(W d_t^i)$.
2. **Hidden-state saturation:** $c = \cos(d_t^{i}, d_t^{i-1})$, i.e. how little the state changed in the last layer.
3. **Early-exit classifier:** a small linear head trained to predict whether exiting at $i$ gives the same token as the top layer.

For skipped layers, exited tokens' last hidden state is **propagated (copied) upwards** so that later tokens can still attend to them. Training uses a weighted average of per-layer LM losses, $\mathcal{L} = \sum_i \omega_i \mathcal{L}_i$ with $\omega_i \propto i$, so intermediate layers become usable predictors. The threshold $\lambda$ (with a decaying per-step schedule) is calibrated with **Learn-then-Test** multiple hypothesis testing, giving
$$
\Pr\Big(\mathbb{E}\big[\mathcal{D}(Y_{\text{early}}, Y_{\text{full}})\big] \le \delta\Big) \ge 1-\epsilon,
$$
for a sequence-level dissimilarity or risk $\mathcal{D}$.

## Key findings
- Up to roughly 3× speedup (in average decoder layers used, and in measured latency) at controlled quality across the three tasks.
- The number of layers needed varies widely across tokens. Many tokens can exit very early, while a minority need the full stack. Examples in the paper show that harder or content-bearing tokens use more layers.
- The softmax-response measure is generally the most effective, at the cost of a full-vocabulary projection per layer. Hidden-state saturation is cheap but weaker, and the learned classifier sits in between.
- Propagating hidden states of exited tokens to skipped layers is enough to keep attention working for future tokens.
- Risk-controlled calibration meets the requested consistency level empirically.

## Information-bottleneck lens
The exit decision is a per-token test of whether $H(Y_t\mid d_t^i)$ is already low enough, i.e. whether the task-relevant information has been extracted by layer $i$. The large per-token variation shows that **the depth of the effective bottleneck is token- and task-dependent at inference**. Predictable tokens (function words, copied spans in summarisation) are resolved early, while content tokens need more depth. This is an inference-time analogue of Voita et al.'s finding that what each layer keeps depends on the objective. The saturation measure is a direct "has the representation stopped changing" signal, close to an IB "information plane has plateaued" diagnostic. Measurements are at inference, although training is changed (weighted layer losses) to make early layers decodable.

## Limitations / critiques
- Requires training with intermediate-layer losses. It is not a plug-in for arbitrary pretrained decoder-only LLMs.
- Wall-clock gains depend on batching and KV-cache handling. Copied states for skipped layers are an approximation.
- Softmax response requires repeated full-vocabulary projections, a significant cost for large vocabularies.
- Calibration guarantees hold under exchangeability with the calibration distribution.

## Connections
- **interpreting GPT: the logit lens / Tuned Lens:** read-outs that could provide confidence for early exit in models trained without layer losses.
- **DoLa:** uses the *disagreement* between layers. CALM uses the *agreement* (saturation) of the same layer-wise distributions.
- **Semantic Entropy Probes:** another cheap internal-state confidence signal, sequence-level rather than per-layer.
- **Efficient Streaming Language Models with Attention Sinks:** another inference-efficiency method that depends on internal structure (which tokens can be dropped).
- **Seed paper:** shares the MT setting. CALM measures how many layers are needed per target token.

## Open questions / ideas
- Does the CALM exit layer correlate with the token's MI-per-layer profile (Voita et al.) — e.g. do tokens with fast "output-information saturation" exit early?
- **Experiment (decoder-only, no retraining):** on Llama-3-8B with tuned-lens read-outs, compute an "oracle exit layer" per token, defined as the first layer whose tuned-lens argmax equals the final argmax and stays equal thereafter. Do this on WMT EN→DE, CNN/DM summarisation and free LM text. Compare the exit-layer histograms by task and by part of speech, and test whether hidden-state saturation $\cos(h_\ell,h_{\ell-1})$ predicts the oracle exit layer. Task-dependent histograms would quantify "how deep the bottleneck is" per objective at inference.
