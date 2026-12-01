# interpreting GPT: the logit lens

**Authors:** nostalgebraist · **Venue / Year:** LessWrong / AI Alignment Forum blog post, 2020 (updated 2021) · **Link:** [LessWrong post](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)
**Theme:** Observability at inference: layer-wise read-outs, internal-state signals and exploiting the bottleneck at inference · **Tags:** `logit-lens` `layer-wise-readout` `GPT-2` `iterative-inference` `vocabulary-projection`

## TL;DR
Apply GPT-2's own final unembedding (final LayerNorm followed by $W_U$) to the residual stream after every block, and you get a next-token distribution per layer. These intermediate distributions are often interpretable: the model seems to move quickly into "output space" and then refine a guess about the next token, rather than keeping a representation of the input token.

## Why it matters for this store
Voita et al. (2019, arXiv:1909.01380) showed that in an LM-trained Transformer the mutual information between a token's representation and *its own identity* drops steadily with depth, while information about the *next* token increases. The logit lens shows the same thing directly and qualitatively, at inference, in a single forward pass, with no training. Intermediate layers "almost never look like the input" and instead look like more and more refined predictions. It is the zero-parameter ancestor of every read-out lens in this theme (tuned lens, Patchscopes) and of layer-contrast decoding (DoLa) and early exit (CALM).

## Problem & setup
The question: what does the model "believe" about the next token at each intermediate layer? Model: GPT-2 (several sizes, mainly the largest in the post). Inputs: assorted natural-language passages. There is no training objective of its own. It is purely an inference-time read-out on a frozen causal LM.

## Method
Let $h_\ell \in \mathbb{R}^d$ be the residual stream at position $t$ after block $\ell$. The model's real output is $p(x_{t+1}\mid x_{\le t}) = \mathrm{softmax}(W_U\,\mathrm{LN}_f(h_L))$. The logit lens simply reuses the same map at every depth:
$$
p_\ell^{\text{logit}}(x_{t+1}) = \mathrm{softmax}\big(W_U\,\mathrm{LN}_f(h_\ell)\big),\qquad \ell = 0,\dots,L.
$$
The post visualises the top-1 token per (layer, position), its rank and probability, and the KL or rank of the eventual output token per layer. The result is a "layer × position" heat map of the model's evolving prediction.

## Key findings
- Early layers often give noise or crude guesses (frequent tokens), but **seldom the current input token**. The representation leaves "input space" very early.
- The predicted distribution then converges gradually towards the final output over the middle and later layers. The author describes the model as refining a guess in a fixed basis, an "iterative inference" picture.
- The rank of the eventually chosen token typically improves across layers, and for "easy" or copyable tokens it is already high in fairly early layers.
- The author stresses that this is only *a* lens. Information that is not linearly aligned with the unembedding basis is invisible to it.
- (Later work, Belrose et al. 2023) The logit lens works poorly on some model families (e.g. BLOOM, GPT-Neo), and its read-out is a biased estimate of the final distribution.

## Information-bottleneck lens
The logit lens measures, per layer, a lower bound on how much information about $Y=x_{t+1}$ can be extracted *by the model's own decoder*. Its findings are a qualitative inference-time match for Voita et al.'s LM curve. $I(h_\ell; x_t)$ (input identity) is compressed early, while $I(h_\ell; x_{t+1})$ rises with depth. The bottleneck is therefore objective-driven: for a next-token objective, the residual stream is reshaped towards the output vocabulary geometry. A caveat for IB readings is that "not decodable by $W_U\mathrm{LN}_f$" ≠ "absent". The lens confuses *where information is* with *whether it is in the output basis yet*. Task dependence enters through the token type: content and factual tokens resolve later than function or copy tokens.

## Limitations / critiques
- Blog-post evidence, mainly qualitative, with GPT-2 as the main subject.
- Representational drift across layers (basis changes, norm growth, rogue dimensions) makes the raw read-out biased or unreliable for some models.
- It reads only the next-token marginal and cannot show relational or attribute information that is not yet "spoken".
- It is not causal: a decodable signal may not be used by the model.

## Connections
- **Seed paper (Voita et al., 2019):** an inference-time, vocabulary-space counterpart of their MI-per-layer curves for the LM objective.
- **Eliciting Latent Predictions from Transformers with the Tuned Lens:** learns a per-layer affine correction that fixes the logit lens's bias and brittleness.
- **Patchscopes:** shows the logit lens is a special case of patching a hidden state into a target computation.
- **DoLa:** turns the gap between early-layer and final-layer logit-lens distributions into a decoding signal.
- **Confident Adaptive Language Modeling:** uses intermediate-layer read-outs to decide when to stop computing.

## Open questions / ideas
- Does the "input-identity loss" happen at the same relative depth in decoder-only LLMs as in Voita et al.'s 6-layer models, and does it shift with instruction tuning?
- **Experiment:** on Llama-3-8B (or Pythia-1.4B for speed), compute the logit-lens distribution at every layer for 10k tokens from three task formats: (a) free-form LM text, (b) translation prompts "EN: … FR:", and (c) cloze/fill-in-the-blank prompts that imitate MLM. Per layer, record (i) the rank of the current input token, (ii) $\mathrm{KL}(p_L\,\|\,p_\ell)$, and (iii) a plug-in estimate of $I(\arg\max p_\ell; x_t)$ and $I(\arg\max p_\ell; x_{t+1})$ over a 50k-token vocabulary, with clustering as in Voita et al. Test whether the "forget-input" depth moves with the task format at inference, even though the training objective is fixed.
