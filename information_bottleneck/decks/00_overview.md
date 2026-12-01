---
marp: true
theme: default
paginate: true
math: katex
---

# Information Bottlenecks
## from specialised Transformers to LLMs

Overview deck for the `information_bottleneck` literature store
Seed: Voita, Sennrich & Titov, EMNLP 2019 ([arXiv:1909.01380](https://arxiv.org/abs/1909.01380))

---

## The question

- A representation $T$ of input $X$ for target $Y$ is "good" under IB if it solves
  $$\min_{p(t\mid x)}\; I(X;T) - \beta\, I(T;Y)$$
- In a deep net every layer $\ell$ gives a new $T_\ell$ → **where along depth is information discarded, and what decides it?**
- Seed answer: **the training objective ($Y$), not the architecture**
- Store answer, extended: the *downstream task*, the *training stage*, and the *token* all move the bottleneck

---

## Seed paper: setup

- Same Transformer size and data, three objectives:
  - **MT** (encoder of encoder–decoder), **LM** (next token), **MLM** (BERT-style)
- Discretise layer states with $k$-means → estimate $I(\text{input token}; C_\ell)$ and $I(\text{output}; C_\ell)$
- Compare layers and objectives with PWCCA
- Study token frequency → amount of change and influence

---

## Seed paper: findings

- **LM:** input-token information ↓ monotonically, next-token information ↑ → *forget the present, form the future*
- **MT:** keeps token identity much more (translation needs it)
- **MLM:** two stages: **context encoding** (↓), then **token reconstruction** (↑)
- Lower layers are similar across objectives; the objective takes over higher up
- ⇒ The bottleneck is a **depth profile shaped by the objective**

---

## Map of the store

| # | Theme | Asks |
|:-:|:--|:--|
| 1 | IB foundations | What is a bottleneck? Can we measure MI in deep nets? |
| 2 | Downstream NLP | How do tasks shape and probe the bottleneck? |
| 3 | LLM layer-wise | Where does it sit in decoder-only LLMs? |
| 4 | Training dynamics | When does it form? |
| 5 | Inference | Can we read it out and exploit it? |

---

## Theme 1: foundations (caveats first)

- Tishby et al. (1999) define IB; Tishby & Zaslavsky (2015) put layers on the **information plane**
- Shwartz-Ziv & Tishby (2017): a **fit → compress** phase in SGD
- Saxe et al. (2018): compression depends on the nonlinearity and is not needed for generalisation
- Goldfeld et al. (2019): MI is **vacuous** in deterministic nets; "compression" ≈ clustering
- Fixes: variational IB (Alemi), MINE, **$\mathcal V$-information** (Xu et al., 2020)
- ⇒ Measure *usable* information with a stated estimator, and compare trends, not absolute values

---

## Theme 2: the downstream task sets the bottleneck

- Edge probing (Tenney et al.): each task peaks at a **task-specific depth**, in pipeline order
- Ethayarajh (2019): upper layers are more contextual and anisotropic (geometric loss of token identity)
- Probing done right: control tasks, **MDL** (Voita & Titov), MI gain over a control (Pimentel et al.)
- Imposing the bottleneck: VIB for parsing (Li & Eisner), fine-tuning (VIBERT), robustness (InfoBERT), rationales
- $\mathcal V$-usable information → dataset and instance difficulty

---

## Theme 3: LLMs, the bottleneck in the middle

- Intrinsic dimension **expands → contracts**; semantics is best at intermediate layers (Valeriani; Cheng)
- **Intermediate layers beat the last layer** on many embedding tasks; a mid-depth entropy "valley" (Skean et al.)
- Predictive MI peaks at an upper-middle **"generalisation ridge"** (Chang et al.)
- Stages of inference; deep layers prunable (Lad; Gromov)
- Information-flow routes, factual-recall steps, label-word anchors (Ferrando & Voita; Geva; Wang)
- Decoders gain, then discard, input information late, echoing the seed's LM profile (Wang, Ding & Zou)

---

## Seed vs. LLM picture

| | Seed (6-layer, 2019) | LLMs (2023–25) |
|:--|:--|:--|
| LM input info | monotone ↓ | ↑ then ↓ (late discard) |
| Best layer for transfer | depends on objective | usually **intermediate** |
| Measure | $k$-means MI | ID, matrix entropy, $\mathcal V$-info, Fano bounds |
| Task dependence | objective | objective **and** downstream task |

Open: do deep LMs show an **MLM-like hump** because of the scale of the context they encode?

---

## Theme 4: when the bottleneck forms

- Ordering: syntax/POS early → facts/commonsense later → reasoning unstable (Saphra; Chiang; Liu)
- **Phase transitions:** induction heads (Olsson), syntactic attention (Chen et al.), grokking (Nanda)
- Fit → compress shows up as: Fisher information rising then falling (critical periods), grokking cleanup, O-information decoupling, LLC complexity drops
- ID peak and entropy valley **form during training** (Pythia checkpoints)
- Tooling: **Pythia** (154 checkpoints per model), OLMo

---

## Theme 5: observing the bottleneck at inference

- **Read-outs:** logit lens → tuned lens → Patchscopes
- **Causal:** causal tracing / ROME localises factual recall in mid-layer MLPs
- **Use the depth profile:** DoLa (contrast layers), CALM (early exit)
- **Internal-state signals:** truthfulness probes, EigenScore, semantic-entropy probes, mostly **middle layers**
- **Architecture quirks:** attention sinks and massive activations route "no-op" information
- **Features:** sparse autoencoders

---

## Synthesis

1. The bottleneck is a **profile over depth**, shaped by objective and task
2. In LLMs the most task-useful, most compressed or abstract representation is **intermediate**; late layers specialise to next-token output
3. It **forms through phase transitions** in training, roughly fit → compress
4. It is **observable and actionable** at inference (lenses, probes, early exit, layer contrast)
5. Measurement is the weak point: use **usable** information ($\mathcal V$-info, MDL), report the estimator

---

## Research programme (proposed experiments)

- **E1, seed replication on LLMs:** per-layer $\mathcal V$-info about the *current* and the *next* token on Pythia 70M → 12B. Monotone (LM) or hump (MLM-like)?
- **E2, task-specific bottlenecks:** per-layer MDL / linear-probe info for POS, NER, factual recall, arithmetic, ICL label. Do the peak depths follow pipeline order?
- **E3, training-time formation:** run E1/E2 over Pythia checkpoints. Do the peaks align with the induction-head and syntax phase transitions?
- **E4, objective shift:** base vs. instruction-tuned vs. RLHF models. Does post-training move the bottleneck?
- **E5, inference use:** pick exit and contrast layers from E2's peaks; compare with CALM and DoLa defaults

---

## Reading order

1. Seed → Tishby & Zaslavsky → Saxe et al. → Xu et al. ($\mathcal V$-info)
2. Tenney → Voita & Titov (MDL) → Li & Eisner
3. Valeriani → Skean → Chang (ridge) → Wang/Ding/Zou
4. Pythia → Olsson → Chen et al. (sudden drops)
5. Logit/tuned lens → DoLa → semantic-entropy probes

Per-theme decks: `01_…` to `05_…` in this folder
