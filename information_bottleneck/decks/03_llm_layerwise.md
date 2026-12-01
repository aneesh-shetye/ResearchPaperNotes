---
marp: true
theme: default
paginate: true
math: katex
---

# Layer-wise Compression, Geometry & Information Flow in LLMs

The LLM-era analogue of *The Bottom-up Evolution of Representations in the Transformer* (Voita, Sennrich & Titov, EMNLP 2019)

Theme 03 · information_bottleneck literature store

---

## From specialised transformers to LLMs

- **Seed (Voita et al., 2019):** MI between token representations and input/output tokens across layers depends on the objective
  - **MT:** keeps input-token identity
  - **LM:** forgets input identity, then builds next-token prediction
  - **MLM:** context encoding, then reconstructs token identity at the top
- **LLM question:** a decoder-only LM objective, but used for *many* downstream tasks. Where is the bottleneck for each task?
- Tools have changed: MI → intrinsic dimension, spectral entropy, matrix-based MI, attribution routes, ablations, compression rate
- Recurring answer: **the most useful layer for downstream tasks is intermediate**

---

## Valeriani et al. 2023 — Geometry of hidden reps (NeurIPS)

- Intrinsic dimension (TwoNN) + neighbour overlap across layers, protein LMs and image-GPT
- Profile: **expand** (ID peak) → **contract** (ID minimum) → plateau / small second peak
- Semantics (homology, class) best captured at the **end of the first peak / ID minimum**
- Unsupervised **layer-selection** rule for downstream tasks
- IB reading: a geometric bottleneck *inside* the net; the output re-specialises to the objective

$$-\log(1-F(\mu)) = d\log\mu,\quad \mu=r_2/r_1$$

---

## Razzhigaev et al. 2023 — The Shape of Learning (EACL Findings 2024)

- Anisotropy $\sigma_1^2/\sum_i\sigma_i^2$ and ID of embeddings, layer by layer and through training
- **Decoders:** bell-shaped anisotropy that **peaks in the middle layers**
- **Encoders:** flatter, more isotropic
- **Training:** ID **rises then falls**, i.e. expansion → compression in *time*
- Objective dependence (MLM vs LM) echoes the seed paper
- Caveat: outlier dimensions may drive anisotropy

---

## Cheng et al. 2024 — High-dimensional abstraction phase (ICLR 2025)

- GRIDE ID on 5 decoder LLMs (~7B, 32 layers), 3 corpora
- A distinct **high-ID phase in early-to-middle layers**
  - first full linguistic abstraction
  - first layers that **transfer to downstream tasks**
  - most similar **across different LLMs**
- Reduced for shuffled text, **absent in untrained models**
- **Earlier onset → lower perplexity**: a training-time observability signal
- In text LLMs the ID extremum at abstraction is a *peak*, unlike the minimum in protein/image models

---

## Skean et al. 2025 — Layer by Layer (ICML 2025)

- 32 MTEB tasks; transformers, SSMs and encoders: **intermediate layers often beat the final layer**
- Unified metrics: matrix entropy, curvature, invariance (InfoNCE, LiDAR, DiME)

$$S_\alpha(Z)=\tfrac{1}{1-\alpha}\log\sum_i\big(\lambda_i/\operatorname{tr}K\big)^\alpha$$

- Autoregressive LMs: strong **mid-depth prompt-entropy dip** (within-prompt compression)
- Metrics track downstream performance and allow label-free layer choice
- During training, intermediate layers change most

---

## Lad et al. 2024 — Stages of inference? (NeurIPS 2025)

- Delete or swap adjacent layers with **no fine-tuning** → **72–95%** of top-1 accuracy kept
- First and last layers are fragile; the **middle is robust**
- Four hypothesised stages:
  1. **Detokenization**
  2. **Feature engineering**
  3. **Prediction ensembling**
  4. **Residual sharpening**
- Refines the seed's LM story ("forget input → form prediction") into four stages
- The bottleneck sits between stages 2 and 3; stage 4 is output-side compression

---

## Gromov et al. 2024 — Ineffectiveness of deeper layers (ICLR 2025)

- Prune the block of $n$ layers with minimal angular distance

$$d(x^{\ell},x^{\ell+n})=\tfrac{1}{\pi}\arccos\tfrac{x^{\ell}\cdot x^{\ell+n}}{\|x^{\ell}\|\|x^{\ell+n}\|}$$

- Heal with QLoRA: QA (MMLU, BoolQ) holds until **~half the layers** are removed, then collapses
- Next-token loss degrades smoothly, so the two depend on depth differently
- Shallow layers store knowledge; deep layers are under-used
- The location of the bottleneck is **task-dependent** (QA vs. loss)

---

## Ferrando & Voita 2024 — Information Flow Routes (EMNLP)

- Graph: nodes = token reps, edges = heads / FFN / residual. Extract the important subgraph **top-down**
- Attribution (ALTI-style proximity) instead of patching: **one forward pass, ~100× faster**
- Llama 2: general-purpose **previous-token and subword-merging heads** (detokenization)
- Similar routes for the same POS; components **specialised by domain** (code, multilingual)
- Sparse routes act as a **selective-routing bottleneck**, an observability tool at scale

---

## Geva et al. 2023 — Dissecting factual recall (EMNLP)

- Attention knockout reveals two critical flows: **relation → last position**, then **subject → last position**
- Three steps:
  1. Early MLPs **enrich** the subject representation
  2. Relation info propagates
  3. Attention heads **extract** the attribute
- The bottleneck is *positional*: the answer sits at the subject token by mid-depth
- Factual information peaks in **intermediate layers**

---

## Wang et al. 2023 — Label words are anchors (EMNLP)

- ICL classification. Saliency flows $S_{wp}$ (text → label) and $S_{pq}$ (label → target)

$$I_\ell=\Big|\sum_h A_{h,\ell}\odot\tfrac{\partial\mathcal L}{\partial A_{h,\ell}}\Big|$$

- **Shallow layers:** demonstrations aggregate into label words. **Deep layers:** the target reads them out
- Blocking shallow aggregation hurts a lot; blocking deep aggregation hurts little
- Anchor re-weighting **+16.7%** avg; label-word hidden-state context compression speeds up inference
- A **task-format-induced IB** at specific tokens

---

## Delétang et al. 2023 — LM is compression (ICLR 2024)

- Arithmetic coding gives code length $-\sum_t\log_2\hat\rho(x_t\mid x_{<t})$, which equals the LM loss
- Chinchilla 70B: ImageNet patches **43.4%**, LibriSpeech **16.4%** (PNG 58.5%, FLAC 30.3%)
- Works through **in-context** adaptation to new modalities
- Counting model size changes scaling laws: there is an optimal model size per dataset
- Tokenization is pre-compression and generally does not help
- Measures the *output* code, not the internal bottleneck

---

## Huang et al. 2024 — Compression ∝ intelligence (COLM)

- BPC on fresh, domain-matched corpora vs. average benchmark score
- 31 LLMs, 12 benchmarks (knowledge, code, math): **almost linear**, Pearson **≈ −0.95**
- Strongest when the corpus matches the ability domain
- A cheap, contamination-resistant **observability metric**
- Open: do internal layer metrics explain what BPC misses?

---

## Chang et al. 2025 — The Generalization Ridge (arXiv)

- Explicit **MI analysis of decoder-only LMs** (matrix-based Rényi MI)

$$I_\alpha(T;Y)=S_\alpha(A)+S_\alpha(B)-S_\alpha\!\big(\tfrac{A\circ B}{\operatorname{tr}(A\circ B)}\big)$$

- $I(T_\ell;Y)$ rises, **peaks at upper-middle layers** (the ridge), then **declines**
- Under distribution shift, residual-scaling probes rely **more on ridge layers**, less on final layers
- The ridge needs a minimum model size and persists across decoding steps
- The seed's "top layers specialise", now measured with MI

---

## Yang et al. 2025 — IB theory of LLM info processing (arXiv)

- IB: $\min I(X;T)-\beta I(T;Y)$, with $Y$ = **downstream task space** (label vectors)
- **Understanding phase:** compress input into the task space; $I(X;z)\downarrow$, $I(z;Y)\uparrow$ over middle/upper layers
- **Prediction phase:** decompress. LLMs compress well but decompress worse
- **IC-ICL:** compress demonstrations into the task space (>40% faster inference)
- **TS-FT:** task-space-guided fine-tuning loss
- The bottleneck is explicitly **defined by the downstream task**

---

## Wang, Ding & Zou 2025 — Understanding via MI (ACL)

- Understanding $=I(X;Z)$; a Fano lower bound gives **token recoverability** with a linear decoder

$$I(x_i;Z)\ge H(x_i)-h_b(P_e)-P_e\log(|\mathcal V|-1)$$

- **Encoders retain more** input info than decoders
- **Decoder late-layer forgetting:** information is gained, then discarded in upper layers
- An LLM-scale replication of the seed's LM vs. MLM contrast
- Fine-tuning for recoverability improves understanding

---

## Synthesis

- **Expansion → compression:** in depth (Valeriani, Skean, Chang) and in training time (Razzhigaev)
- **Intrinsic-dimension hump:** in text LLMs a high-ID *abstraction* phase in early-middle layers (Cheng), with compression on either side
- **Stages of inference:** detokenize → engineer features → ensemble predictions → sharpen (Lad), matching the seed's forget-input / form-output
- **Where the bottleneck sits depends on the task:**
  - embeddings and understanding: mid layers
  - factual QA: mid, at the subject position
  - ICL: label-word anchors in shallow layers
  - OOD generation: upper-middle ridge
- **Late layers specialise to next-token prediction** and discard task-general information, so they are prunable for QA (Gromov)
- **Observability:** ID onset, prompt entropy, routes, logit lens, BPC

---

## Open questions

- Full **LLM information planes**: estimate both $I(X;T_\ell)$ and $I(T_\ell;Y)$ per downstream task with consistent estimators
- Reconcile the **ID peak** (text) with the **ID minimum** (protein/image) and with the **anisotropy peak**
- Do instruction tuning or RLHF **move** the bottleneck or the ridge?
- **Training-time observability:** when do stages, anchors and ridges emerge in pre-training checkpoints?
- Are deep layers wasted (Gromov) or are they the "decompression" stage that LLMs do poorly (Yang)?
- Can IB-motivated objectives (task-space losses, recoverability) be used to *design* bottlenecks?
