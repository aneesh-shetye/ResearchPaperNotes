---
marp: true
theme: default
paginate: true
math: katex
---

# Observability at Inference
## Layer-wise read-outs, internal-state signals, and exploiting the bottleneck

Theme 05 · Information-bottleneck literature store
Seed: Voita, Sennrich & Titov (EMNLP 2019), *The Bottom-up Evolution of Representations in the Transformer* (arXiv:1909.01380)

---

# What can we observe at inference?

- **Seed result:** what a token representation keeps vs discards across layers depends on the objective (MT / LM / MLM)
- Under LM training: $I(h_\ell; x_t)\downarrow$, $I(h_\ell; x_{t+1})\uparrow$ with depth
- At inference on a frozen LLM we can observe:
  - **What each layer predicts** (read-out lenses)
  - **Which states are used** (causal interventions)
  - **Latent properties**: truth, uncertainty (internal-state probes)
  - **Routing structure**: sinks, massive activations (architecture-level)
- And **exploit** it: early exit, contrastive decoding, hallucination flags

---

# Logit lens (nostalgebraist, 2020)

$$p_\ell(x_{t+1}) = \mathrm{softmax}\big(W_U\,\mathrm{LN}_f(h_\ell)\big)$$

- Zero-parameter read-out: apply the final unembedding at every layer
- GPT-2: intermediate layers **almost never look like the input token**
- Predictions are refined gradually ("iterative inference")
- Matches the seed's LM curve qualitatively: input identity lost early
- Caveat: biased, and fails on some families (BLOOM, GPT-Neo)

---

# Tuned Lens (Belrose et al., 2023 · arXiv:2303.08112)

$$\mathrm{TL}_\ell(h) = W_U\,\mathrm{LN}_f(A_\ell h + b_\ell),\quad \min \mathrm{KL}(p_L \,\|\, q_\ell)$$

- Per-layer affine translator corrects representational drift
- Lower perplexity and less bias than the logit lens, models up to 20B
- Causal basis extraction: lens-relevant features are model-relevant
- **Prediction trajectories detect prompt injection / anomalous inputs**
- IB view: per-layer variational decoder; much early "emptiness" was basis mismatch

---

# Patchscopes (Ghandeharioun et al., ICML 2024 · arXiv:2401.06102)

$$\bar h^{\ell^*}_{i^*}(T, M^*) \leftarrow f\big(h^{\ell}_{i}(S, M)\big)$$

- Use the model itself as the decoder: patch $h$ into a crafted target prompt
- Logit/tuned lens and causal tracing are special cases
- Identity prompt `cat->cat; 1135->1135; ?`: training-free, strong on early layers
- Entity resolution across layers; attribute extraction beats probes in places
- Multi-hop: patching the first-hop answer fixes errors, so the **bottleneck is in routing**

---

# Causal tracing & ROME (Meng et al., NeurIPS 2022 · arXiv:2202.05262)

$$\mathrm{IE}(h_i^{(\ell)}) = \mathbb{P}_{*,\,\text{clean }h_i^{(\ell)}}[o] - \mathbb{P}_*[o]$$

- Corrupt the subject, restore one clean state, measure recovery of the object
- **Early site:** mid-layer **MLPs** at the last subject token (recall)
- **Late site:** **attention** at the last token (transport to the output)
- ROME: rank-one edit $\hat W = W + \Lambda (C^{-1}k_*)^\top$ at one MLP
- Caveat (Hase et al. 2023): localisation ≠ best edit site

---

# DoLa (Chuang et al., ICLR 2024 · arXiv:2309.03883)

$$\hat p(x_t) \propto \exp\Big(\log\tfrac{q_N(x_t)}{q_M(x_t)}\Big)\ \text{on}\ \mathcal V_{\text{head}},\quad M=\arg\max_j \mathrm{JSD}(q_N\|q_j)$$

- Contrast the final layer with a dynamically chosen premature layer
- Amplifies what late layers add, i.e. factual content
- TruthfulQA +12–17 pts absolute on LLaMA models (abstract)
- **Easy tokens settle mid-network; entity/fact tokens change late**
- Depth of "information arrival" is token- and task-dependent

---

# CALM (Schuster et al., NeurIPS 2022 · arXiv:2207.07061)

- Per-token early exit in a T5 decoder; tasks: summarisation, **MT (WMT EN-FR)**, QA
- Confidence: softmax margin $p_{(1)}-p_{(2)}$, state saturation $\cos(d^i,d^{i-1})$, learned classifier
- Thresholds calibrated with distribution-free risk control (Learn-then-Test)
- Exited tokens' states are copied up so later tokens can attend to them
- Up to ~3× speedup at controlled quality
- IB view: exit when $H(Y_t\mid d_t^i)$ is low; **the bottleneck depth varies per token**

---

# SAPLMA: "knows when it's lying" (Azaria & Mitchell, EMNLP Findings 2023 · arXiv:2304.13734)

$$\hat y = \sigma\big(f_\theta(h_\ell(x))\big)\quad\text{(shallow MLP on last-token state)}$$

- True/false statements over 6 topics; leave-one-topic-out evaluation
- ~71–83% accuracy depending on the model; few-shot prompting ≈ chance
- **Middle/upper-intermediate layers beat the last layer**
- Sentence probability ≠ truth (length/frequency confounds)
- IB view: $I(h_\ell;T)$ peaks mid-depth; the top layers discard non-output info (cf. seed)

---

# INSIDE / EigenScore (Chen et al., ICLR 2024 · arXiv:2402.03744)

$$E = \tfrac{1}{K}\log\det\big(Z^\top J_d Z + \alpha I\big) = \tfrac1K\textstyle\sum_k \log\lambda_k$$

- Sample $K$ answers; embed each with a **middle-layer** last-token state
- Spread of the embeddings (≈ Gaussian differential entropy) means hallucination
- **Feature clipping**: truncate extreme activations at test time
- Beats the logit-based and lexical-consistency baselines considered
- Semantic consistency is measured where meaning is abstracted (mid layers)

---

# Semantic Entropy Probes (Kossen et al., 2024 · arXiv:2406.15927)

$$\mathrm{SE}(x) = -\textstyle\sum_c p(c\mid x)\log p(c\mid x),\qquad \hat p = \sigma(w^\top h_\ell + b)$$

- Linear probe on one forward pass predicts binarised semantic entropy
- **TBG position: uncertainty readable before generating**
- Approaches roughly 10× costlier sampling-based SE; no correctness labels needed
- Generalises OOD better than accuracy probes
- IB view: the model computes a sufficient statistic for "do I know?" at depth

---

# Attention sinks / StreamingLLM (Xiao et al., ICLR 2024 · arXiv:2309.17453)

- The first tokens absorb large attention regardless of content
- Hypothesis: softmax must sum to 1, so idle heads dump mass on a globally visible token
- Evicting the sinks from the KV cache breaks window attention
- StreamingLLM: keep ~4 sink tokens + a rolling window, stable to 4M tokens, up to 22.2× faster
- Pre-training with a learnable sink token: one sink is enough
- IB view: sinks are a **"route nothing" channel**; sink share ≈ how little a layer routes

---

# Massive activations (Sun et al., COLM 2024 · arXiv:2402.17762)

- A few activations up to ~100,000× larger than typical, in fixed dims at specific tokens
- Appear abruptly in early layers, stay constant mid-network, fade at the end
- Zeroing them breaks the model; setting them to the **mean is harmless**, so they act as fixed biases
- They pull attention onto their tokens, a mechanism for attention sinks
- Explicit attention bias in training removes them; analogues exist in ViTs (registers)
- IB caution: **zero information, high causal importance**; they skew MI/CKA/covariance read-outs

---

# Sparse autoencoders (Cunningham et al., ICLR 2024 · arXiv:2309.08600)

$$c=\mathrm{ReLU}(Mx+b),\ \hat x = M^\top c,\quad \mathcal L = \|x-\hat x\|_2^2 + \alpha\|c\|_1$$

- Overcomplete, sparse dictionary of residual-stream features (Pythia-70M/410M)
- More interpretable than neurons, PCA, ICA (automated interpretability)
- IOI: fewer features needed to patch behaviour, so task info is **localised**
- Feature ablation: precise edits (e.g. pronoun prediction)
- IB view: rate–distortion on hidden states; L0 per layer ≈ description length

---

# Taxonomy of inference-time observability

| Family | Question | Papers |
|---|---|---|
| **Read-out lenses** | What does layer ℓ predict / encode? | Logit lens, Tuned lens, Patchscopes, SAEs |
| **Causal interventions** | Which states are *used*? | Causal tracing / ROME, Patchscopes (cross-prompt), SAE ablations |
| **Internal-state probes** | Latent properties (truth, uncertainty)? | SAPLMA, INSIDE, SEPs |
| **Exploiting read-outs** | Use signals to act | DoLa (contrast), CALM (exit), INSIDE (clipping) |
| **Architecture phenomena** | Where is capacity spent on no-op routing? | Attention sinks, Massive activations |

Recurring finding: **mid layers hold the richest non-output information; top layers specialise to the next token**

---

# Experiment blueprint: layer-wise read-out + MI per task

- **Model:** Llama-3-8B (+ Instruct); tuned lens + Gemma Scope SAEs on Gemma-2-2B for features
- **Tasks (same model, different inference objectives):** LM text · EN→DE translation · cloze/MLM-style fill-in · factual QA
- **Per layer ℓ, per token:**
  - $I(h_\ell; x_t)$ and $I(h_\ell; x_{t+1})$ (clustering plug-in as in Voita et al. + InfoNCE bound)
  - Tuned-lens $\mathrm{KL}(p_L\|q_\ell)$ and oracle exit layer
  - Probe AUROC for truth and semantic entropy; sink attention share
- **Controls:** project out massive-activation dims; patch-based causal check at peak layers
- **Hypothesis:** the forget-input / gain-output crossover layer **moves with task framing at inference**

---

# Open questions

- Is the "information-arrival depth" (lens, DoLa JSD, CALM exit) a stable per-task signature?
- Do uncertainty (SEP) and answer identity (lens) become decodable in a fixed order?
- Decodable ≠ used: how do probe-MI peaks line up with causal-tracing peaks?
- How much of the layer-wise MI/CKA structure is a massive-activation / sink artefact?
- Does instruction tuning / RLHF move where truth and uncertainty peak?
- Can SAE feature counts give a per-layer **rate** to pair with lens-based **relevance**, giving a real information plane at inference?
