# The Internal State of an LLM Knows When It's Lying

**Authors:** Amos Azaria, Tom Mitchell · **Venue / Year:** Findings of EMNLP 2023 · **Link:** [arXiv:2304.13734](https://arxiv.org/abs/2304.13734)
**Theme:** Observability at inference: layer-wise read-outs, internal-state signals and exploiting the bottleneck at inference · **Tags:** `truthfulness-probe` `SAPLMA` `hidden-state-classifier` `layer-selection` `hallucination`

## TL;DR
A small feed-forward classifier (SAPLMA) trained on an LLM's hidden activations for a statement predicts whether the statement is true or false. It generalises to held-out topics and clearly beats both few-shot prompting and the model's own sentence probability. Middle-to-upper intermediate layers are better than the last layer.

## Why it matters for this store
SAPLMA is a basic **internal-state probe** for a property the next-token objective never directly supervises (truth). It shows that the LM objective keeps truth-relevant information in intermediate layers that is *not* faithfully expressed in the output probabilities. This matches Voita et al. (2019), where the LM objective reshapes representations through depth and the top layers specialise towards next-token prediction, possibly at the expense of other information.

## Problem & setup
Dataset: a new *true-false* dataset of simple declarative statements across six topics (Cities, Inventions, Elements, Animals, Companies, Scientific Facts), balanced between true and false. Models: OPT-6.7B and, in the revised version, LLaMA-2-7B. A further test feeds statements that the LLM itself generated, to check whether the probe can flag the model's own false outputs.

## Method
For a statement $x$, extract the hidden state at the final token from layer $\ell$, $h_\ell(x)\in\mathbb{R}^d$. Train a shallow MLP (three hidden ReLU layers, decreasing widths) with a sigmoid output:
$$
\hat y = \sigma\big(f_\theta(h_\ell(x))\big),\qquad \min_\theta \; -\sum_{(x,y)} \big[y\log \hat y + (1-y)\log(1-\hat y)\big].
$$
Evaluation is **leave-one-topic-out**: train on five topics, test on the sixth, so that the probe cannot rely on topic-specific shortcuts. Several layers are compared (last layer plus a few intermediate ones). Baselines: few-shot prompting the model to judge truth, and thresholding the model's (length-normalised) sentence probability.

## Key findings
- SAPLMA reaches about 71–83% average accuracy depending on the base model (as stated in the published abstract). Few-shot prompting is only slightly above chance.
- **Layer matters:** probes on middle or upper-intermediate layers outperform the final layer. Truth information peaks before the top of the network.
- Sentence probability is a poor truth signal because it is confounded by length and token frequency. The paper argues that the *probability* of a statement and its *truth* are different quantities, and the hidden state separates them better.
- The probe transfers to held-out topics, which suggests a fairly topic-general "truth direction" (or feature subspace) in the hidden state.

## Information-bottleneck lens
Let $T$ = truth value. The results suggest that $I(h_\ell; T)$ (as lower-bounded by a probe) is **non-monotone in depth, peaking in middle layers and declining towards the output**. The final layers compress or re-format the state towards next-token prediction, and truth information that does not help next-token prediction is partly discarded or made less linearly accessible. This is the same objective-driven "forgetting near the top" that Voita et al. saw for LM-trained models, and it argues for reading internal-state signals from the middle of the network rather than the output. All measurements are at inference on a frozen model.

## Limitations / critiques
- The statements are short, simple and synthetic. Generalisation to long-form, real-world model outputs is limited.
- The probe could learn surface correlates of falsehood (e.g. implausible entity pairs) rather than the model's "belief". Later work (e.g. on the geometry of truth) studies this more carefully.
- "Lying" in the title is loose: the model is not shown to intend deception. "Knows the statement is false" is more accurate.
- Only a handful of layers and two 7B-scale models are explored.

## Connections
- **INSIDE** and **Semantic Entropy Probes:** later internal-state hallucination detectors that also find mid-layer representations most informative, and target sampling-based uncertainty instead of supervised truth labels.
- **Eliciting Latent Predictions… Tuned Lens:** a vocabulary-space read-out, whereas SAPLMA reads a non-vocabulary property.
- **Patchscopes:** an alternative, training-free way to ask the model about the same hidden state.
- **Sparse Autoencoders Find Highly Interpretable Features:** could break the "truth direction" into interpretable features.
- **Seed paper:** objective-driven loss of non-output information near the top layers.

## Open questions / ideas
- Is the depth of the truth-information peak a constant fraction of depth across model sizes, and does instruction tuning or RLHF move it?
- **Experiment:** on Llama-3-8B and Llama-3-8B-Instruct, extract last-token states at *every* layer for the true/false dataset. Fit (a) a logistic probe and (b) an MINE/InfoNCE estimator of $I(h_\ell;T)$ per layer. Repeat with the statements embedded in three task frames: a plain statement, "Translate to French: <statement>" and "Q: Is it true that <statement>? A:". Compare the layer-wise curves. If the peak shifts or flattens under the translation frame, truth information is kept in a task-dependent way at inference.
