# InfoBERT: Improving Robustness of Language Models from An Information Theoretic Perspective

**Authors:** Boxin Wang, Shuohang Wang, Yu Cheng, Zhe Gan, Ruoxi Jia, Bo Li, Jingjing Liu · **Venue / Year:** ICLR 2021 · **Link:** [arXiv:2010.02329](https://arxiv.org/abs/2010.02329)
**Theme:** Task-dependent bottlenecks in (pre-LLM) Transformers · **Tags:** `IB-regularizer` `adversarial-robustness` `mutual-information-estimation` `fine-tuning` `BERT` `RoBERTa`

## TL;DR
InfoBERT is a fine-tuning framework with two mutual-information regularizers. (i) An **information bottleneck regularizer** suppresses noisy MI between the input and its token-level representations. (ii) An **anchored (robust) feature regularizer** increases MI between selected local robust features and the global sentence representation. It improves robust accuracy under adversarial attack on NLI and QA, reaching state-of-the-art robust accuracy on several adversarial datasets in both standard and adversarial training.

## Why it matters for this store
InfoBERT shows that **the downstream objective decides *which* information should pass the bottleneck**, and that robustness can be part of that objective. The seed paper shows that pretraining objectives decide what token representations keep. InfoBERT adds a regularizer during fine-tuning that pushes token representations to discard input detail that adversarial perturbations can exploit, while anchoring them to robust features. It is an example of shaping a token-level bottleneck in a Transformer *after* pretraining.

## Problem & setup
- **Models:** BERT and RoBERTa (large variants), fine-tuned.
- **Tasks:** NLI (e.g., SNLI, MNLI and the adversarial ANLI) and QA (SQuAD with adversarial variants), evaluated under word-substitution attacks and on human-crafted adversarial sets.
- **Training regimes:** standard fine-tuning and adversarial training (FreeLB-style), each with and without the InfoBERT regularizers.

## Method
Let $X=[X_1..X_n]$ be input token embeddings, $T=[T_1..T_n]$ the encoder's token representations, $Z$ the global representation, and $Y$ the label. The objective is
$$\max\; I(Y;T) - \beta\, I(X;T) + \alpha \sum_{j\in\mathcal A} I(T_j; Z),$$
where $\mathcal A$ is a set of *anchored* local features.
- The **IB term** is made tractable by bounding the sequence-level $I(X;T)$ with a sum of local, token-level terms $\sum_i I(X_i;T_i)$ (with a multiplicative constant), so compression is applied per token.
- The **anchored feature term** selects tokens whose features are *useful and robust*, identified through statistics of adversarial (gradient-based) perturbations, and increases their MI with the global representation $Z$.
- MI terms are estimated with neural MI estimators (InfoNCE-style lower bounds). The task loss is the usual cross-entropy, which stands in for $I(Y;T)$.

## Key findings
- InfoBERT improves robust accuracy under adversarial evaluation on NLI (including ANLI) and adversarial SQuAD, compared with the same models without the regularizers. This holds both on top of standard training and on top of adversarial training.
- The authors report state-of-the-art robust accuracy on several adversarial NLI and QA datasets at the time.
- Ablations show both regularizers contribute. The IB term mainly removes non-robust input detail, and the anchored-feature term ties the prediction to robust local evidence.
- Benign (clean) accuracy is largely maintained.

## Information-bottleneck lens
- **Bottleneck location:** every token representation $T_i$ of the final encoder output, with compression measured against the corresponding input token $X_i$. This is the same variable pair the seed paper tracks across layers.
- **Set by the downstream task:** "relevant" means predictive of $Y$ *and* stable under perturbation. The IB term removes per-token input detail that the task does not need, and adversarial attacks target exactly that detail.
- The seed paper finds that *pretraining* LM objectives lose current-token information in upper layers. InfoBERT *adds* such loss explicitly during fine-tuning, in a task- and robustness-driven way.
- Shaped during training. Robustness is evaluated at inference.

## Limitations / critiques
- Neural MI estimators are biased and high-variance. The quantities optimized are surrogates, and the paper's local decomposition of $I(X;T)$ is a bound, not an identity.
- Anchored-feature selection depends on heuristic adversarial statistics.
- The robustness evaluation concerns specific attack families, and gains under adaptive attacks are less clear.

## Connections
- **Seed (Voita et al., 2019):** both study $I(X_i;T_i)$ at token level. The seed paper observes it, and InfoBERT regularizes it.
- **Variational Information Bottleneck for Effective Low-Resource Fine-Tuning:** a sentence-level VIB for generalization. InfoBERT is token-level and aimed at robustness.
- **An Information Bottleneck Approach for Controlling Conciseness in Rationale Extraction:** both select which local input evidence should drive the prediction.
- **Understanding Dataset Difficulty with V-Usable Information:** spurious or non-robust features are typically highly usable for weak model families, so PVI could help find what InfoBERT should suppress.

## Open questions / ideas
- Track per-layer $I(X_i;T_i)$ (with the seed paper's estimator) before and after InfoBERT fine-tuning. Which layers actually compress?
- Can a token-level IB regularizer improve LLM robustness to prompt injection or jailbreak perturbations, which are adversarial input detail?
- Compare the anchored features with tokens kept by IB rationale masks on the same task.
