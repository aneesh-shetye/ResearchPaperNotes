---
marp: true
theme: default
paginate: true
math: katex
---

# Observability During Training
## How representations and bottlenecks form over training

Theme 04 · Information Bottleneck literature store
Seed: Voita, Sennrich & Titov (EMNLP 2019), *The Bottom-up Evolution of Representations in the Transformer* (arXiv:1909.01380)

---

## Why watch training?

- The seed paper's finding (MT vs. LM vs. MLM decides what each layer keeps or discards) is about **end states** only
- An IB story is about a **trajectory**: does fitting $I(T;Y)\uparrow$ come before compression $I(X;T)\downarrow$?
- Capabilities appear **abruptly** (phase changes), while internal progress is often **smooth**: final checkpoints hide this
- Early training can **lock in** structure (critical periods), so *when* a bottleneck forms matters
- Open checkpointed LLMs (Pythia, OLMo) make this testable at scale
- Goal: a toolbox of **per-checkpoint metrics** (probes, SVCCA/CKA, MI bounds, ID, matrix entropy, LLC, O-information)

---

## Saphra & Lopez (NAACL 2019): SVCCA learning dynamics

- LSTM LMs; compare each layer over training with **taggers** (POS, semantic, topic) via **SVCCA**
- SVCCA: SVD to denoise, then CCA: $\bar\rho=\frac1m\sum_i \rho_i$; no trained probe
- **POS settles before topic or semantics**
- Recurrent layers become **more** tagger-like; embeddings become **less** tagger-like
- IB view: *ordered fitting*; no explicit MI, no measured compression
- Gives Voita's objective × layer picture a **time** axis

---

## Achille, Rovere & Soatto (ICLR 2019): Critical learning periods

- Early sensory deficits (blur) cause **permanent** damage; the same deficits applied late do not
- Track **Fisher information** of the weights: $F=\mathbb{E}[\nabla\log p\,\nabla\log p^\top]$
- $\operatorname{tr}F$ **rises, then falls** while accuracy keeps improving: a loss of "information plasticity"
- A fitting → compression trajectory, **in weight space**
- Depends on learning rate and weight decay (optimisation-driven compression)
- LLM question: are there critical periods for syntax, multilinguality, code?

---

## Chiang, Huang & Lee (EMNLP 2020): ALBERT embryology

- Pretrain ALBERT from scratch; analyse checkpoints: per-POS MLM accuracy, probes, LAMA, GLUE
- Different **parts of speech are learned at different rates**
- Linguistic and world knowledge and downstream scores are **not monotone** in training steps
- "More pretraining ≠ more knowledge"
- IB view: possible late **re-organisation / compression** of decodable features (forgetting or a change of format?)

---

## Liu et al. (Findings EMNLP 2021): Probing across time

- Reproduce RoBERTa pretraining; probe **every checkpoint**
- **Linguistic** knowledge: early, fast, stable, domain-robust
- **Facts and commonsense**: slower, domain-sensitive
- **Reasoning**: no stable acquisition
- Ordering *syntax → facts → reasoning* is a hypothesis for what a representation keeps first
- Caveat: accuracy probes mix information content with decodability; use MDL probes

---

## Olsson et al. (2022): In-context learning and induction heads

- **Induction heads** ($[A][B]\dots[A]\to[B]$) form in a short **phase change** early in training
- Same time: ICL score $\mathcal{L}(\text{tok }500)-\mathcal{L}(\text{tok }50)$ jumps; **loss bump**
- Six lines of evidence: causal in small attention-only models, correlational in large ones
- Absent in 1-layer models; "smeared keys" change **moves** the transition
- Tools: prefix-matching and copying scores, per-token-loss PCA trajectories

---

## Induction heads: the IB reading

- Before: residual stream at $t$ carries mostly **local** (current / previous token) information
- After: previous-token heads → induction heads route **distant-context** information to $t$
- Prediction: $I(h_t; x_{\text{far}})$ **jumps** at the bump; local-token information later **compressed** in upper layers
- Matches the seed's LM profile: forget the current token, encode what predicts the future
- Any per-checkpoint MI curve on Pythia must be aligned to this event

---

## Nanda et al. (ICLR 2023): Grokking progress measures

- 1-layer transformer, $(a+b)\bmod 113$; fully reverse-engineered **Fourier circuit**
- $\text{logit}(c)\propto\sum_k\cos(w_k(a+b-c))$ over a few key frequencies
- Progress measures: **restricted loss**, **excluded loss**, Fourier sparsity, weight norm
- Phases: **memorisation → circuit formation → cleanup**
- The "sudden" grok = weight decay **removing memorisation**; internal progress is smooth
- IB view: a clean **fit → compress** (lookup table, then a few Fourier modes)

---

## Biderman et al. (ICML 2023): Pythia

- **16 models**, 70M–12B (Pile and deduplicated Pile), **identical data order**
- **154 checkpoints** each (log-spaced to step 512, then every 1k to 143k); dataloader can be rebuilt
- Case studies: memorisation (≈ Poisson, little effect of position in training), term-frequency effects emerge with scale, gender-bias data intervention
- Separates **scale** from **data seen**: metric $M(s,t,\ell)$ on a full grid
- The main instrument for LLM training-time observability

---

## Chen et al. (ICLR 2024): Sudden drops in the loss

- BERT MLMs: **Syntactic Attention Structure** (heads follow dependency arcs) appears **abruptly**
- **Structure onset** (implicit-parse UAS jump + loss drop), then **capabilities onset** (BLiMP)
- Regulariser suppresses or promotes SAS: SAS is **necessary** for grammar
- **Briefly suppressing** SAS early → **better** final model (simplicity bias, competing strategies)
- IB view: early commitment of attention capacity shapes which information is kept later

---

## Hoogland et al. (2024): Developmental landscape of ICL

- **Local learning coefficient** (singular learning theory): $\hat\lambda=n\beta(\mathbb{E}^\beta_{w|w^*}[L_n(w)]-L_n(w^*))$
- Stage boundaries at critical points of $\hat\lambda(t)$, without supervision; checked with "essential dynamics" PCA
- 2-layer LM: bigrams → n-grams → previous-token heads → **induction heads** → convergence
- ICL regression: context-free solution → ICL → **specialisation** (LLC can **decrease**)
- IB view: LLC ≈ weight-space complexity; stagewise, **non-monotone** fit/compress
- Later retitled *Loss Landscape Degeneracy and Stagewise Development in Transformers*

---

## Clauw et al. (ICML-W 2024): Information-theoretic grokking measures

- **O-information** over neurons: $\Omega=(n-2)H(X)+\sum_i[H(X_i)-H(X_{-i})]$
- $\Omega>0$ redundancy, $\Omega<0$ synergy; task-agnostic, no circuit needed
- Phases: **feature learning** (redundant) → **emergence** (synergy spike) → **decoupling for compression**
- Early synergy peaks **predict** grokking; weight decay and init strengthen emergence
- IB view: measures *how* information is organised inside the bottleneck, not just its size

---

## Skean et al. (ICML 2025): Layer by layer

- **Matrix-based entropy** of token Gram matrix: $S_\alpha=\frac{1}{1-\alpha}\log\sum_i\lambda_i(\tilde K)^\alpha$
- Intermediate layers often give **better embeddings** than the last layer
- Autoregressive LMs: mid-depth **"compression valley"**; MLMs milder (echoes seed's LM vs. MLM)
- **Pythia checkpoints:** intermediate layers change most; their **prompt entropy falls steadily** over training
- Clearest LLM-scale evidence of **compression forming over training**

---

## Cheng et al. (ICLR 2025): High-dimensional abstraction phase

- **Intrinsic dimension** (GRIDE) peaks at intermediate depth in OPT, Llama-3, Pythia, OLMo, Mistral
- Peak weaker on shuffled text, absent at init; peak layers transfer best and align across models
- **Earlier onset ↔ better LM**
- **Pythia checkpoints:** flat ID profile early → peak forms → converges partway through training
- Reconcile with Skean: high cross-input ID vs. low within-prompt entropy

---

## Synthesis

- **Phase transitions are common:** induction heads, syntactic attention, grokking, LLC stages; loss bumps are visible from outside
- **Order of learning:** local / syntactic → facts → reasoning; bigrams → n-grams → induction
- **Compression over training:** Fisher ↓ (weights), cleanup (grokking), O-information decoupling, prompt entropy ↓ in middle layers; often **stagewise, not one arc**
- **Early training matters:** critical periods, brief SAS suppression
- **Tooling:** checkpoints (Pythia, OLMo, MultiBERTs) · probes (MDL) · SVCCA/CKA · MI bounds · ID · matrix entropy · **LLC** · O-information

---

## Experiment blueprint: tracking a bottleneck over Pythia checkpoints

- **Models:** Pythia 160M / 410M / 1.4B (+ dedup twins); OLMo-1B to check resumption
- **Checkpoints:** all log-spaced (0–512), every 1k to 20k, every 10k after
- **Per layer $\ell$, step $t$:** InfoNCE bounds on $I(h_t^{(\ell)};x_t)$, $I(h_t^{(\ell)};x_{t+1})$, $I(h_t^{(\ell)};x_{t-k})$ (Voita-style)
- **Plus:** prompt entropy, GRIDE ID, MDL probes (UPOS, deps), CKA to final checkpoint
- **Events:** induction bump (prefix-matching), SAS onset (UAS), LLC stage boundaries
- **Tests:** is there a fit → compress turn per layer? Bottom-up timing? Same step in tokens or in fraction of training?

---

## Open questions

- Is LLM pretraining **one** fit → compress arc or a **sequence** of stage-wise transitions?
- Does Voita's **bottom-up** layer profile also form **bottom-up in time**?
- Are entropy valleys and ID peaks the **same** bottleneck seen through two metrics?
- Do LLMs have **critical periods** (data-mix curricula, early deficits)?
- Can task-agnostic measures (LLC, O-information) **predict** capability onsets in LLMs?
- How do post-training (SFT/RLHF) dynamics change the pretraining bottleneck?
