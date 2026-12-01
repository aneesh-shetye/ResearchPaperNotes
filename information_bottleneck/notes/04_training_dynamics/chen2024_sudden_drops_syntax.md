# Sudden Drops in the Loss: Syntax Acquisition, Phase Transitions, and Simplicity Bias in MLMs

**Authors:** Angelica Chen, Ravid Shwartz-Ziv, Kyunghyun Cho, Matthew L. Leavitt, Naomi Saphra · **Venue / Year:** ICLR 2024 · **Link:** [arXiv:2309.07311](https://arxiv.org/abs/2309.07311)
**Theme:** Observability during training · **Tags:** `phase-transition` `syntax` `attention` `BERT` `simplicity-bias` `causal-intervention`

## TL;DR
In BERT-style masked language models there is a short window early in pretraining when **Syntactic Attention Structure (SAS)** appears abruptly. SAS means that particular attention heads attend along dependency arcs. Its appearance coincides with a **steep drop in the loss**, and it is followed by a second transition in which grammatical capabilities rise. Intervening on SAS during training (with an attention regulariser) shows that SAS is **necessary** for grammatical abilities, but it also **competes** with other useful strategies. **Briefly suppressing SAS early improves final model quality.**

## Why it matters for this store
It gives a training-time mechanistic account of *how* syntactic information gets into MLM representations, which the seed paper (Voita et al., 2019) found to be distinctively shaped by the MLM objective. It also connects phase transitions with **simplicity bias**: SAS is an easy, interpretable solution that the model latches onto, and that can *limit* later representations. This bears directly on what a bottleneck keeps: an early, easy feature can crowd out others.

## Problem & setup
- **Models:** BERT-base-style MLMs trained from scratch with dense checkpointing (following the MultiBERTs recipe), with several seeds.
- **Measurements over training:** MLM loss; **implicit parse UAS** from attention heads (how well the best head's attention predicts dependency heads); **BLiMP** grammaticality accuracy; GLUE fine-tuning.
- **Interventions:** a regulariser added to the MLM loss that **suppresses** or **promotes** syntactic attention, switched on for different windows of training.

## Method
**SAS metric:** for each head $h$ in layer $\ell$, take the attention $A^{(\ell,h)}_{ij}$ and score
$$\mathrm{UAS}_{\ell,h} = \frac{1}{N}\sum_{(i,j)\in \text{arcs}} \mathbb{1}\Big[\arg\max_k A^{(\ell,h)}_{ik} = j\Big],$$
and summarise SAS as the maximum over heads, for each dependency relation.

**Syntactic regulariser (schematic form; see the paper for the exact parametrisation):** add $\lambda\,\mathcal{R}_{\text{SAS}}$ to the MLM loss, where $\mathcal{R}_{\text{SAS}}$ is the attention mass on syntactic neighbours (from a parser). $\lambda>0$ *suppresses* SAS and $\lambda<0$ promotes it:
$$\mathcal{L}=\mathcal{L}_{\text{MLM}}+\lambda\sum_{\ell,h}\sum_{(i,j)\in\text{arcs}}A^{(\ell,h)}_{ij}.$$
Applying the suppression for different durations (e.g. only for the first few thousand steps) lets the authors test timing effects.

## Key findings
- **Two transitions:** (1) a *structure onset*, when SAS (implicit-parse UAS) jumps sharply, together with a sudden loss drop, then (2) a *capabilities onset*, when BLiMP accuracy rises sharply.
- **Necessity:** suppressing SAS throughout training damages grammatical (BLiMP) performance, so SAS is needed for the second transition.
- **Competition / simplicity bias:** SAS competes with other beneficial strategies. Suppressing it **briefly** early in training, then releasing it, gives models that do **better** on downstream tasks than baseline. Delaying the easy syntactic solution seems to let other structure form first.
- The phase transitions are consistent across seeds and clearly visible in the loss curve; you do not need internal probes to see them.

## Information-bottleneck lens
- **Fitting → compression?** The paper is framed in terms of phase transitions and simplicity bias rather than MI. A natural reading is that structure onset is the representation **rapidly fitting** a low-complexity, highly predictive feature (syntactic dependency) that sharply reduces MLM loss. The competition result suggests that an early **commitment** (a kind of bottleneck: limited attention capacity committed to SAS) affects which other information the representation later keeps.
- **Where is the bottleneck?** Attention routing capacity, i.e. which tokens can share information.
- **Training-time metrics:** UAS from attention heads, the loss curve, BLiMP, GLUE; a causal regulariser.

## Limitations / critiques
- Results are for BERT-base MLMs; transfer to causal LLMs is not tested here.
- The SAS metric relies on an external parser's dependency structure.
- "Simplicity bias" is offered as an interpretation, not as a formal complexity measure (no MDL or LLC computed).

## Connections
- **Induction heads (Olsson et al., 2022):** the analogous abrupt attention-structure transition in causal LMs.
- **SVCCA learning dynamics (Saphra & Lopez, 2019):** the same senior author's earlier "syntax first" finding, now made mechanistic and causal.
- **Probing Across Time (Liu et al., 2021):** early, stable linguistic knowledge, explained here by a phase transition.
- **Critical learning periods (Achille et al., 2019):** brief early interventions with lasting effects, i.e. a critical period in MLM training.
- **Seed (Voita et al., 2019):** the MLM objective's layer-wise profile, now with a time dimension.

## Open questions / ideas
- Do causal LLMs have a syntactic-attention onset distinct from the induction-head onset? Does it come before or after?
- **Experiment (Pythia):** On Pythia-410M and -1.4B, compute per-head implicit-parse UAS (attention from dependent to head word, with spaCy parses of a held-out Pile slice) and BLiMP accuracy at every early log-spaced checkpoint and every 1k steps up to 20k. Mark the structure onset, the capabilities onset and the induction-head bump on the same axis. Then measure a layer-wise MI proxy for dependency-head identity (InfoNCE between $h_i$ and $x_{\text{head}(i)}$) to see whether information about the syntactic head rises at structure onset and is later compressed.
