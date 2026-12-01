# Locating and Editing Factual Associations in GPT

**Authors:** Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov · **Venue / Year:** NeurIPS 2022 · **Link:** [arXiv:2202.05262](https://arxiv.org/abs/2202.05262)
**Theme:** Observability at inference: layer-wise read-outs, internal-state signals and exploiting the bottleneck at inference · **Tags:** `causal-tracing` `activation-patching` `model-editing` `ROME` `factual-recall` `MLP-as-key-value`

## TL;DR
Causal tracing corrupts the subject tokens of a factual prompt and then restores individual clean hidden states, to find which (layer, position, module) states mediate factual recall. In GPT-2 XL and GPT-J, a decisive "early site" appears in **middle-layer MLPs at the last subject token**. ROME uses this to edit a single fact with a rank-one update to one MLP's output weights.

## Why it matters for this store
This is the main *causal* observability method in this theme. Read-out lenses show what is decodable, while causal tracing shows which states the model *uses*. In IB terms it finds where task-relevant information ($Y$ = the object of a fact) is concentrated along the computation graph: a localised "information routing" bottleneck at the subject's last token in mid-depth MLPs, followed by attention transport to the final position. It complements Voita et al. (2019), who measured *how much* information each layer keeps but not *where it is causally used*.

## Problem & setup
Models: GPT-2 XL (1.5B) and GPT-J (6B). Data: factual prompts of the form (subject $s$, relation $r$) → object $o$, e.g. "The Space Needle is located in the city of" → "Seattle". Editing is evaluated on zsRE and on a new **CounterFact** dataset of counterfactual edits, which measures efficacy, generalisation (paraphrases) and specificity (unrelated neighbours).

## Method
**Causal tracing.** Run three passes: (1) clean, giving hidden states $h_i^{(\ell)}$; (2) corrupted, with Gaussian noise added to the subject token embeddings, $h_i^{(0)} \leftarrow h_i^{(0)} + \epsilon$ for $i \in s$; (3) corrupted-with-restoration, where one clean state $h_i^{(\ell)}$ is copied back in. The **indirect effect** of a state is
$$
\mathrm{IE}(h_i^{(\ell)}) = \mathbb{P}_{*,\,\text{clean } h_i^{(\ell)}}[o] - \mathbb{P}_*[o],
$$
averaged over prompts. The same is done separately for MLP and attention outputs (by restoring module outputs).

**ROME.** View an MLP's output projection $W$ as a linear associative memory $WK \approx V$. Choose a key $k_*$ (the average MLP input at the last subject token) and a target value $v_*$ (optimised so the model outputs the new object $o^*$). Then apply the constrained least-squares update
$$
\hat W = W + \Lambda\,(C^{-1}k_*)^\top,\qquad \Lambda = \frac{v_* - W k_*}{(C^{-1}k_*)^\top k_*},
$$
where $C = KK^\top$ is an uncentred key covariance estimated on Wikipedia text.

## Key findings
- Strong indirect effects concentrate at two sites: an **early site** (last subject token, middle layers, dominated by **MLP** contributions) and a **late site** (last prompt token, late layers, dominated by **attention**, which moves information to the output position).
- When MLP computation is severed, the mid-layer effect at the last subject token drops markedly, while severing attention has much less effect there. Mid-layer MLPs at the subject therefore do the recall.
- A rank-one edit at a single mid-layer MLP (layer 17 in GPT-2 XL) can insert counterfactual facts. On CounterFact, ROME keeps both generalisation and specificity, where other editing methods trade one against the other. On zsRE it is competitive with existing editors.
- Fine-tuning and hypernetwork editors tend to either overfit (poor specificity) or not generalise to paraphrases.

## Information-bottleneck lens
Causal tracing is an inference-time *interventional* information measure: the IE approximates how much the clean information about $o$ that flows through a given state is *needed* for the output. The picture is a **two-stage routing bottleneck**. (i) The subject's identity is enriched with attributes in mid-layer MLPs at the subject position (a "lookup" that adds, rather than compresses, task-relevant information). (ii) Attention then transports only what the relation needs to the final token. This fits the seed paper's picture, in which LM-trained layers progressively move from token identity to output-relevant content. ROME adds a position-specific view: the bottleneck lies on the *path* between positions, not only across depth. The analysis is task-specific (factual recall). Other tasks may route through different sites.

## Limitations / critiques
- Hase et al. (2023) found that localisation by causal tracing does **not** reliably predict which layer is best to edit. Tracing finds where information *is*, not necessarily where it is best changed.
- The noise-corruption baseline is out of distribution. The results depend on the noise scale and on the corruption choice (alternatives: token replacement).
- Only simple single-hop (s, r, o) facts and models of GPT-2/GPT-J scale are studied.
- Single edits can have side effects. Sequential and mass editing (later MEMIT) degrade.

## Connections
- **Patchscopes:** formalises causal tracing as one patching configuration and adds verbalised read-outs of the same subject states.
- **Eliciting Latent Predictions… Tuned Lens:** a correlational counterpart. Tuned-lens causal-basis extraction plays a similar "is this used?" role.
- **DoLa:** motivated by the observation that factual knowledge resolves in later layers, consistent with the late attention site.
- **Massive Activations / Attention Sinks:** architecture-level phenomena that can confound patching (e.g. restoring states at sink tokens).
- **Seed paper:** adds a causal, position-resolved account of where a task-relevant variable becomes available.

## Open questions / ideas
- Does the early-site layer shift with model scale, or with the *task framing* of the same fact (QA vs translation vs cloze)?
- **Experiment:** on Llama-3-8B, run causal tracing (with token-replacement corruption) on 1k CounterFact facts presented in three formats: English QA, an EN→DE translation of the fact sentence, and a fill-in-the-mask cloze. Plot IE heat maps (layer × position) for MLP and attention per format, and compute the layer of peak MLP IE at the last subject token. Also estimate $I(h^{(\ell)}_{\text{subj}}; o)$ with a linear probe. If the peak site moves while probe MI stays flat, then *routing* (not storage) is what depends on the task.
