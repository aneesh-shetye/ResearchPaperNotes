# Eliciting Latent Predictions from Transformers with the Tuned Lens

**Authors:** Nora Belrose, Igor Ostrovsky, Lev McKinney, Zach Furman, Logan Smith, Danny Halawi, Stella Biderman, Jacob Steinhardt · **Venue / Year:** arXiv preprint, 2023 · **Link:** [arXiv:2303.08112](https://arxiv.org/abs/2303.08112)
**Theme:** Observability at inference: layer-wise read-outs, internal-state signals and exploiting the bottleneck at inference · **Tags:** `tuned-lens` `logit-lens` `affine-probe` `iterative-inference` `anomaly-detection`

## TL;DR
The tuned lens trains one small affine "translator" per layer of a frozen LM. Each translator maps the hidden state into the basis the final layer expects, before the unembedding. The resulting per-layer next-token distributions are more predictive, more reliable across model families and less biased than the logit lens. The trajectory of these latent predictions can be used to detect anomalous (e.g. prompt-injected) inputs.

## Why it matters for this store
This is the principled, trained form of the layer-wise read-out of "what the model currently predicts". Voita et al. (2019) estimated MI between layer representations and the input or output token with clustering-based estimators. The tuned lens gives a calibrated, layer-specific *decoder* $q_\ell(y\mid h_\ell)$. Its cross-entropy is a variational bound linked to $I(h_\ell; Y)$ for $Y$ = next token. It is thus a practical tool for drawing "how much next-token information is available at layer $\ell$" curves for modern LLMs.

## Problem & setup
Frozen autoregressive LMs up to 20B parameters: GPT-2, GPT-Neo, GPT-NeoX-20B, the Pythia suite, OPT, BLOOM and LLaMA. Lenses are trained on pretraining-like text. The work addresses two problems with the logit lens: (1) the representation basis drifts across layers, so $W_U$ is mismatched for early layers; (2) the logit lens fails outright on some families (BLOOM, GPT-Neo).

## Method
For each layer $\ell$, learn an affine translator $(A_\ell, b_\ell)$ (initialised to identity/zero) and decode with the model's own final norm and unembedding:
$$
\mathrm{TunedLens}_\ell(h_\ell) = \mathrm{LogitLens}\big(A_\ell h_\ell + b_\ell\big) = W_U\,\mathrm{LN}_f\big(A_\ell h_\ell + b_\ell\big).
$$
Translators are trained by distillation towards the model's final output, not towards the ground-truth token:
$$
\min_{A_\ell,b_\ell}\; \mathbb{E}_{x}\Big[\mathrm{KL}\big(p_L(\cdot\mid x)\;\big\|\;\mathrm{softmax}(\mathrm{TunedLens}_\ell(h_\ell))\big)\Big].
$$
The paper also introduces **causal basis extraction** (finding directions in $h_\ell$ that most affect the lens output) and checks *causal fidelity*: whether directions important for the lens are also important for the model's own later computation.

## Key findings
- The tuned lens has substantially lower perplexity (relative to the final output) than the logit lens at every layer, across all families tested. It also works where the logit lens fails (BLOOM, GPT-Neo).
- The logit lens is a **biased estimator** of the final distribution: it systematically puts too much mass on particular vocabulary items. The tuned lens largely removes this bias.
- Latent predictions improve fairly smoothly with depth, which supports an "iterative inference" view of the residual stream.
- Features that matter for the tuned lens also matter causally for the model (causal-fidelity experiments), which argues that the lens reads representations the model uses.
- The *trajectory* of tuned-lens predictions across layers serves as a feature vector for **detecting malicious / prompt-injected inputs** with high accuracy, using simple anomaly detectors.
- Tuned-lens read-outs can estimate example difficulty ("prediction depth") cheaply.

## Information-bottleneck lens
The translator gives a per-layer variational decoder $q_\ell$. Its expected log-likelihood of the model's own final predictions measures how much "output-relevant" information is already linearly present at depth $\ell$. The paper shows that this information grows gradually, with no single bottleneck layer. It also shows that much of the logit lens's apparent early-layer "emptiness" was a basis mismatch, not true absence. This is an important caution for IB-style claims about compression from raw read-outs. Because the lens is trained to match the *model's* output, it measures $I(h_\ell; \hat Y_L)$ rather than $I(h_\ell; Y_{\text{true}})$. Task dependence shows up as how quickly trajectories converge: anomalous or injected prompts produce unusual trajectories, so *routing patterns across depth* carry signal about the input distribution.

## Limitations / critiques
- An affine map can extract information the model does not use in the same way (the probe-vs-model gap). Causal-fidelity checks only partly address this.
- It reads only next-token distributions and misses non-vocabulary features (syntax, entity attributes).
- Lenses are trained per model and per distribution, and may not transfer across domains or fine-tunes.
- The distillation target bakes in the final layer's own errors.

## Connections
- **interpreting GPT: the logit lens:** the direct predecessor. The tuned lens is its trained, bias-corrected form.
- **Patchscopes:** places both lenses in a broader patching framework and argues for using the model itself as the decoder.
- **DoLa / CALM:** both use intermediate-layer next-token read-outs for decoding or early exit. The tuned lens would give better-calibrated early distributions for each.
- **Seed paper (Voita et al., 2019):** a modern route to their "information about the output token vs depth" curves.
- **Semantic Entropy Probes / SAPLMA:** other trained read-outs, but they target non-vocabulary properties (uncertainty, truthfulness).

## Open questions / ideas
- Does the tuned-lens "prediction depth" of a token correlate with how compressed its representation is (e.g. with the effective rank of $h_\ell$)?
- **Experiment:** using the public tuned-lens checkpoints for Pythia-6.9B or Llama-2-7B, compute per-layer $\mathrm{KL}(p_L\|q_\ell)$ trajectories for (a) factual QA, (b) arithmetic and (c) translation prompts. Cluster the trajectories and test whether the *layer of convergence* differs by task. Then fit a 2-layer MLP on the trajectory to predict whether the final answer is correct. Compare against a probe on $h_L$ alone, to check whether *how* information is routed through depth adds signal beyond *where it ends up*.
