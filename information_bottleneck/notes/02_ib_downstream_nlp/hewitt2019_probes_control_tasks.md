# Designing and Interpreting Probes with Control Tasks

**Authors:** John Hewitt, Percy Liang · **Venue / Year:** EMNLP-IJCNLP 2019 (Best Paper Runner-Up) · **Link:** [arXiv:1909.03368](https://arxiv.org/abs/1909.03368)
**Theme:** Task-dependent bottlenecks in (pre-LLM) Transformers · **Tags:** `probing` `control-tasks` `selectivity` `probe-complexity` `ELMo`

## TL;DR
High probe accuracy may show what the *probe* can memorize rather than what the representation encodes. Hewitt & Liang introduce *control tasks*: tasks with the same output space, where word types are mapped to random but consistent labels, so a probe can solve them only by memorizing. They define *selectivity* as the accuracy on the linguistic task minus the accuracy on the control task. Popular MLP probes on ELMo turn out to be barely selective, while linear and bilinear probes are much more so.

## Why it matters for this store
Any claim that "layer $\ell$ keeps information about $Y$" is only as good as the probe behind it. The seed paper avoids trained probes by using a clustering-based MI estimate. Much follow-up work, including Tenney et al., uses accuracy. Hewitt & Liang show that, without controlling for probe capacity, accuracy-based layer maps can mainly reflect lexical identity, which is exactly the information the seed paper shows is discarded or retained in an objective-dependent way. Their control-task idea motivates the MDL reformulation (Voita & Titov 2020) and the counter-argument of Pimentel et al. (2020).

## Problem & setup
- **Representations:** ELMo layers 0, 1 and 2, plus baselines.
- **Linguistic tasks:** English POS tagging and dependency edge prediction (Penn Treebank / dependency data).
- **Control tasks:**
  - *POS control:* each word type $v$ is given a fixed random tag $C(v)$, sampled from the empirical tag distribution. The label is a deterministic function of the word type only.
  - *Dependency control:* each word type is randomly assigned one of a few type-based attachment behaviours (attach to itself, to the first token or to the last token).
- **Probes:** linear, bilinear and MLPs of various widths, with different regularizers (dropout, weight decay, rank limits, fewer training examples, early stopping).

## Method
Selectivity for a probe $f$ on representation $R$:
$$\mathrm{Sel}(f,R) = \mathrm{Acc}_{\text{task}}(f,R) - \mathrm{Acc}_{\text{control}}(f,R).$$
A control task is solvable only by memorizing type → label from the representation, which encodes word identity. Control accuracy therefore measures the probe's *expressivity plus lexical information*, not task structure.

## Key findings
- For POS, an MLP probe reaches 97.3 accuracy on the task but also 92.8 on the control, giving selectivity of only 4.5.
- A linear probe reaches a similar 97.2 accuracy but only 71.2 on the control, giving selectivity of 26.0.
- Linear and bilinear probes stay relatively selective across hyperparameters. MLPs need strong complexity control to become selective.
- Dropout, commonly used for regularization, did not reliably improve selectivity. Restricting rank, hidden size or the number of training examples was more effective.
- Probes on ELMo layer 1 get slightly better POS accuracy than layer 2, but layer-2 probes are substantially more selective. The "best layer" depends on the metric.

## Information-bottleneck lens
- The paper treats the **probe as a bottleneck on extraction**. A low-capacity probe can read out only information that is *easily* available. Restricting the probe is like asking for $I(R;Y)$ under a computational constraint, which anticipates V-information.
- Representations still encode word identity strongly (control accuracy is high), so **lexical information is not compressed away** in ELMo's layers. Tasks that are lexically predictable (POS) therefore look easy everywhere.
- The layer 1 vs. 2 result agrees with the seed paper and with Ethayarajh. Higher layers keep less type-specific information, so a higher layer can be *more selective* even when it is less accurate.
- Measurement is at inference on frozen representations.

## Limitations / critiques
- Selectivity depends on the particular control task design. Control tasks for semantic or structural labels are less obvious.
- Pimentel et al. (2020) argue that the goal should be estimating MI with the best probe, and that "simple probes" answer a different question about ease of extraction.
- Selectivity is a difference of accuracies with no information-theoretic units. MDL probing gives a single principled quantity instead.

## Connections
- **Seed (Voita et al., 2019):** its clustering-based MI estimator sidesteps probe capacity. Control tasks explain why that matters.
- **Information-Theoretic Probing with MDL:** reproduces Hewitt & Liang's control tasks and shows that codelength separates task from control without manual tuning of probe size.
- **Information-Theoretic Probing for Linguistic Structure:** uses "control functions" in a different sense and argues against the simple-probe philosophy.
- **Understanding Dataset Difficulty with V-Usable Information:** formalizes "information extractable by a model family" as $\mathcal V$-information.
- **BERT Rediscovers the Classical NLP Pipeline:** its accuracy-based layer maps should be read with selectivity in mind.

## Open questions / ideas
- Design control tasks for LLM-scale probing, for example of factual recall or truthfulness directions, where lexical memorization is a serious confound.
- Track selectivity over *training checkpoints*. Does memorizable lexical information drop before task-structured information rises?
- Selectivity as a function of layer, compared with the seed paper's MI-to-input curves: are they anti-correlated?
