---
marp: true
theme: default
paginate: true
math: katex
---

# Task-dependent bottlenecks in (pre-LLM) Transformers
### IB objectives for downstream NLP and information-theoretic probing of what layers keep

Theme 02 · Literature store: *information_bottleneck/*
Seed: Voita, Sennrich & Titov (EMNLP 2019), arXiv:1909.01380

---

# Why this theme matters for the seed paper

- Seed: what a token representation **keeps or discards** across layers depends on the **training objective** (MT vs. LM vs. MLM)
- Two follow-up questions:
  1. **Measure:** how do we reliably read out *what a layer keeps* for a downstream variable $Y$? (probing, MDL, $\mathcal V$-info)
  2. **Shape:** can we *impose* a bottleneck chosen by the downstream task? (VIB, IB rationales, InfoBERT)
- Core object: the information plane $\big(I(X;T_\ell),\ I(T_\ell;Y_\tau)\big)$ indexed by **layer $\ell$** and **task $\tau$**
- Caveat for everything that follows: Shannon MI is invariant under invertible maps, so "usable" information matters

---

# Tenney, Das, Pavlick (ACL 2019): BERT Rediscovers the Classical NLP Pipeline

- Edge probing on frozen BERT for 8 tasks: POS → constituents → deps → entities → SRL → coref
- Scalar mix $\mathbf h_{i,\tau}=\gamma_\tau\sum_\ell s^{(\ell)}_\tau\mathbf h^{(\ell)}_i$ gives center of gravity $\sum_\ell \ell\, s^{(\ell)}_\tau$
- Cumulative gain $\Delta^{(\ell)}_\tau$ gives expected layer $\bar E_\Delta[\ell]=\frac{\sum\ell\Delta^{(\ell)}}{\sum\Delta^{(\ell)}}$
- **Finding:** expected layer follows the classical pipeline order. Syntax is localized, semantics is spread out
- Pipeline is dynamic: higher layers revise low-level decisions
- **Takeaway:** each task $Y_\tau$ has its own "sufficient" depth, so the bottleneck view is task-indexed

---

# Ethayarajh (EMNLP 2019): How Contextual are Contextualized Word Representations?

- Self-similarity, intra-sentence similarity and MEV $=\sigma_1^2/\sum_i\sigma_i^2$, all **anisotropy-adjusted**
- Vectors sit in a **narrow cone**, extreme in GPT-2's last layer
- Upper layers are **more context-specific**. On average a static vector explains only about 5% of variance
- ELMo, BERT and GPT-2 contextualize differently, so the **objective shapes the geometry**
- **Takeaway:** a geometric counterpart to the seed paper's loss of token identity with depth

---

# Hewitt & Liang (EMNLP 2019): Probes with Control Tasks

- **Control task:** random but consistent label per word type, solvable only by memorization
- $\mathrm{Sel} = \mathrm{Acc}_{\text{task}} - \mathrm{Acc}_{\text{control}}$
- POS on ELMo: MLP 97.3 vs. 92.8 control (Sel 4.5). Linear 97.2 vs. 71.2 (Sel 26.0)
- ELMo layer 2 is less accurate but **more selective** than layer 1
- **Takeaway:** probe accuracy mixes in lexical memorization. The probe is itself a bottleneck on extraction

---

# Li & Eisner (EMNLP 2019): Specializing Word Embeddings (for Parsing) by IB

- A VIB per token between frozen ELMo and a dependency parser
- $\min -I(Y;T)+\beta I(X;T)$, i.e. $\mathbb E[-\log q(y\mid t)] + \beta\,\mathrm{KL}(p(t\mid x)\,\|\,r(t))$
- **Discrete tags** keep most POS information and parse better than gold POS at the same granularity
- **Continuous codes** give a more accurate parser in 8 of 9 UD languages
- **Takeaway:** the parse tree *chooses* what survives. A different task would carve a different code from the same $X$

---

# Voita & Titov (EMNLP 2020): Information-Theoretic Probing with MDL

- Probe quality = **codelength** of labels given representations
- Online code: $L=t_1\log_2K-\sum_i\log_2 p_{\theta_i}(y_{t_i+1:t_{i+1}}\mid x_{t_i+1:t_{i+1}})$
- Variational code: $\mathrm{KL}(\beta\|\alpha)-\mathbb E_\beta\sum\log_2 p_\theta(y\mid x)$
- The two estimators agree. MDL separates **task vs. control** and **pretrained vs. random**, where accuracy does not
- Stable across seeds and hyperparameters
- **Takeaway:** measures *ease of extraction*, the practical form of "this layer is a good bottleneck for $Y$"

---

# Pimentel et al. (ACL 2020): Information-Theoretic Probing for Linguistic Structure

- Probing = estimating $I(T;R)=H(T)-H(T\mid R)$, with $H(T\mid R)\le$ probe cross-entropy, so use the **best** probe
- **DPI:** $I(T;R)\le I(T;\text{sentence})$, with equality if the encoder is injective
- Report the **gain** over a control function: $\mathcal G=I(T;R)-I(T;c(R))$
- BERT on POS and dependency labelling in 11 languages: gain over type-level baselines is modest
- **Takeaway:** under Shannon MI, deterministic layers are not bottlenecks. Compression needs noise, discretization or a bounded reader

---

# Paranjape et al. (EMNLP 2020): IB for Rationale Extraction

- Explainer samples a sentence mask $z$. The predictor sees only $z\odot x$
- $\mathcal L=\mathbb E[-\log q(y\mid z\odot x)]+\beta\,\mathrm{KL}\big(p(z\mid x)\,\|\,\prod_j\mathrm{Bern}(\pi)\big)$
- Prior $\pi$ = **target fraction kept**, an interpretable bottleneck size
- On ERASER: beats norm-penalty sparsity on task performance and agreement with human rationales
- The semi-supervised variant (few human rationales) closes much of the gap to the supervised one
- **Takeaway:** an input-side bottleneck, where the task decides which evidence survives

---

# Mahabadi, Belinkov, Henderson (ICLR 2021): VIBERT

- Gaussian VIB on BERT's sentence encoding during fine-tuning, with prior $r(z)=\mathcal N(0,I)$
- $\mathcal L=\mathbb E[-\log q(y\mid z)]+\beta\,\mathrm{KL}(p(z\mid x)\,\|\,r(z))$
- Gains on **7 low-resource** datasets. Better OOD on **13 of 15** NLI benchmarks
- Less overfitting and less reliance on dataset biases
- **Takeaway:** pretraining leaves surplus information. VIB re-sets the bottleneck for the downstream task, and the KL rate can be monitored during training

---

# Wang et al. (ICLR 2021): InfoBERT

- $\max\ I(Y;T)-\beta\, I(X;T)+\alpha\sum_{j\in\mathcal A} I(T_j;Z)$
- IB term bounded **per token**, $\sum_i I(X_i;T_i)$, which drops input detail that attacks exploit
- Anchored-feature term ties the global representation $Z$ to robust local features
- MI terms estimated with neural (InfoNCE-style) estimators
- Better robust accuracy on adversarial NLI and QA, in both standard and adversarial training
- **Takeaway:** "relevant" can include *robustness*. The task definition determines what the token bottleneck keeps

---

# Ethayarajh, Choi, Swayamdipta (ICML 2022): $\mathcal V$-Usable Information

- $I_{\mathcal V}(X\to Y)=H_{\mathcal V}(Y)-H_{\mathcal V}(Y\mid X)$, where information is relative to a **model family**
- $\mathrm{PVI}(x\to y)=-\log_2 g[\varnothing](y)+\log_2 g'[x](y)$ gives per-instance difficulty
- SNLI has more BERT-usable information than MNLI and CoLA. Low PVI flags mislabeled examples
- Input transformations (e.g. hypothesis-only) expose **annotation artifacts**
- Unlike Shannon MI, usable information **can increase with processing**
- **Takeaway:** the right currency for "a layer built a bottleneck for task $Y$"

---

# Synthesis: how downstream tasks shape the bottleneck

- **Emergent (pretraining) bottlenecks:** the objective sets what layers keep (seed, Ethayarajh 2019), and probing shows task-specific depths (Tenney)
- **Imposed (downstream) bottlenecks:** VIB on tokens (Li & Eisner), sentences (VIBERT), inputs (Paranjape) and robust features (InfoBERT). The *same* $X$ gives *different* codes per $Y$
- **Probing vs. IB-training:** probing *reads* $I(T_\ell;Y)$ post hoc, while IB-training *writes* $\beta I(X;T)$ into the loss. VIB rates and probe codelengths could be compared directly
- **MDL vs. accuracy:** accuracy saturates and conflates memorization (control tasks). MDL and $\mathcal V$-info include the **cost of extraction**
- **Shannon vs. usable:** DPI makes Shannon MI blind to layerwise computation (Pimentel). Bounded-reader measures (MDL, $\mathcal V$-info) are the operational bottleneck
- Nearly all measurements are **at inference on converged models**, so training dynamics remain largely unmeasured

---

# Open questions

- Seed-style curves with **MDL / $\mathcal V$-info per layer × task × checkpoint** for LM, MLM and MT. Does the pipeline order emerge during training as well as across depth?
- Does an **MDL-short** task on a frozen encoder predict a **low optimal VIB rate** when fine-tuning?
- Use the **KL rate** of a VIB head as a cheap *training-time* observability signal during LLM SFT or RLHF
- Control tasks and selectivity for **LLM-scale probes** (truthfulness, refusal, factual recall)
- Do decoder-only LLMs keep Tenney's ordering, and does **instruction tuning** move task information upward or downward?
- Token-level IB (InfoBERT-style) against prompt-injection and jailbreak perturbations
- PVI for **generative** tasks: which SFT examples become usable, and when?
