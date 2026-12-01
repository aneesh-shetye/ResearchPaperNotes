# Massive Activations in Large Language Models

**Authors:** Mingjie Sun, Xinlei Chen, J. Zico Kolter, Zhuang Liu · **Venue / Year:** COLM 2024 · **Link:** [arXiv:2402.17762](https://arxiv.org/abs/2402.17762)
**Theme:** Observability at inference: layer-wise read-outs, internal-state signals and exploiting the bottleneck at inference · **Tags:** `massive-activations` `residual-stream` `attention-sinks` `implicit-bias` `outliers` `ViT-registers`

## TL;DR
A very small number of hidden-state activations in LLMs are huge, up to about 100,000× larger than typical activations. They sit in a few fixed feature dimensions at a few specific tokens (e.g. the start token, the first delimiter). They are nearly constant across inputs, act as indispensable **fixed bias terms**, and cause attention to concentrate on their tokens, which gives a mechanism for attention sinks.

## Why it matters for this store
Massive activations are an architecture-level phenomenon that **dominates the geometry of the residual stream** at inference. Any layer-wise read-out, probe, MI estimate or covariance-based signal (e.g. INSIDE's EigenScore) can be skewed by a few coordinates with enormous norm. For the seed-paper programme (Voita et al., 2019), this matters methodologically. Canonical-correlation or clustering-based MI estimates across layers need to account for these dimensions, or their "information" curves partly reflect a constant bias channel rather than token information.

## Problem & setup
Models: many LLM families (LLaMA-2 7B/13B/70B, Mixtral, Falcon, MPT, Phi-2, GPT-2, OPT, and others) and also vision transformers (CLIP/DINOv2 ViTs, with and without registers). Analyses at inference on generic text: where massive activations appear (layer, token, dimension), what intervening on them does, and how they relate to attention.

## Method
Identify activations in the residual stream $h_\ell \in \mathbb{R}^{T\times d}$ whose magnitude exceeds a large absolute threshold and is far above the layer median. Track them across layers, positions and inputs. Interventions:
- **Zeroing** massive activations at a layer, vs **setting them to their mean** over inputs.
- Attention analysis: how they shape $\mathrm{softmax}(QK^\top/\sqrt{d_k})$ and the value updates.
- **Explicit attention bias:** train GPT-2 variants with extra learnable key/value vectors $k', v'$ per head,
$$
\mathrm{Attn}(Q,K,V;k',v') = \mathrm{softmax}\!\Big(\tfrac{Q\,[K^\top\; k']}{\sqrt{d_k}}\Big)\begin{bmatrix}V\\ v'^\top\end{bmatrix},
$$
and check whether massive activations still appear.

## Key findings
- Massive activations appear in only a handful of dimensions and tokens. They show up abruptly at one early layer, stay roughly constant through the middle layers, and fade in the last layers.
- They occur at the starting token and at weak-semantics tokens such as the first period or newline, largely independent of input content.
- **Zeroing** them destroys model performance (perplexity explodes), while **setting them to their mean** has negligible effect. They function as input-independent **bias terms**.
- Attention heads concentrate on the tokens carrying massive activations, and the value updates from those tokens are near-constant. This is a mechanism for attention sinks: an implicit attention bias.
- Adding explicit attention biases ($k', v'$) during training removes the need for, and the occurrence of, massive activations.
- Analogous massive activations occur in ViTs, and they relate to the "register" tokens proposed for ViTs.
- They are distinct from the previously reported outlier *features* (which are per-dimension across many tokens).

## Information-bottleneck lens
Massive activations carry **almost no input-dependent information**: they are near-constant, and replacing them with their mean leaves performance intact, so $I(h_\ell^{\text{massive}}; X)\approx 0$. Yet they are *functionally* essential. This separates "information content" from "causal importance", which is a central caution for IB-style observability. They implement a learned channel through which attention can opt out of moving information, so that most heads' updates can stay small when nothing task-relevant needs routing. For inference-time measurement, they inflate norms and covariance spectra and can dominate naive similarity- or MI-based comparisons across layers, so read-outs should project them out or normalise robustly. Their emergence is a training-time property, but it is observed at inference.

## Limitations / critiques
- Mostly descriptive plus targeted interventions. Why particular dimensions and tokens are chosen during training is not fully explained.
- The attention-bias fix is shown on GPT-2-scale training, not at frontier scale.
- The threshold-based definition of "massive" is heuristic.

## Connections
- **Efficient Streaming Language Models with Attention Sinks:** the behavioural phenomenon (sinks) explained mechanistically here.
- **INSIDE:** feature clipping of extreme activations at test time. Massive activations explain why a few coordinates can dominate embedding-based scores.
- **Eliciting Latent Predictions… Tuned Lens:** the per-layer affine translators partly absorb such drift and outlier structure, one reason the logit lens is biased.
- **Sparse Autoencoders Find Highly Interpretable Features:** SAE reconstructions and dictionaries can be distorted by massive-norm tokens unless these are excluded.
- **Seed paper:** methodological caveat for layer-wise MI / similarity curves.

## Open questions / ideas
- Do massive-activation tokens act as a "global workspace" or a pure bias? Does any task-dependent information leak into them?
- **Experiment:** on Llama-2-7B (where the paper documents massive activations), take prompts from LM, EN→FR translation and QA. For every layer, compute (i) a linear-probe estimate of $I(h_\ell^{(\text{BOS})}; \text{task id})$ and of $I(h_\ell^{(\text{BOS})}; \text{prompt content})$, restricted to the massive dimensions vs all other dimensions; and (ii) layer-wise CKA between tasks with and without the massive dimensions projected out. If CKA/MI curves change markedly after projection, earlier "layer evolution" conclusions are partly artefacts of the bias channel.
