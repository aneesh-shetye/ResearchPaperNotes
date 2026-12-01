# Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models

**Authors:** Asma Ghandeharioun, Avi Caciularu, Adam Pearce, Lucas Dixon, Mor Geva · **Venue / Year:** ICML 2024 · **Link:** [arXiv:2401.06102](https://arxiv.org/abs/2401.06102)
**Theme:** Observability at inference: layer-wise read-outs, internal-state signals and exploiting the bottleneck at inference · **Tags:** `activation-patching` `self-interpretation` `logit-lens-generalisation` `entity-resolution` `cross-model-patching`

## TL;DR
Patchscopes "decode" a hidden representation by patching it into a different forward pass (another prompt, position, layer, or even another model) that is built to make the model *verbalise* what the representation encodes. Logit lens, tuned lens, Future Lens and causal tracing all appear as special cases. New configurations work better than projection-based lenses on early layers and enable training-free attribute extraction and self-correction of multi-hop reasoning.

## Why it matters for this store
Read-out lenses ask "what next token does $h_\ell$ encode?". Patchscopes ask "what *can the model itself say* about $h_\ell$?". The decoder then has the full capacity of the LM, which gives a looser and more expressive estimate of the information in a layer than a linear probe. In seed-paper terms (Voita et al., 2019), Patchscopes let one measure non-vocabulary information (entity identity, attributes) that the next-token objective may keep in intermediate layers but never emit directly.

## Problem & setup
Models: decoder-only LLMs, including LLaMA-2 (7B/13B), Vicuna (7B/13B), GPT-J and Pythia. Tasks: next-token estimation across layers; extraction of factual attributes (e.g. a company's CEO) from the subject's hidden state; entity resolution in early layers; cross-model inspection; and fixing multi-hop factual queries.

## Method
A Patchscope is defined by a source and a target configuration. Take the source hidden state $h^{\ell}_{i}$ obtained by running model $M$ on source prompt $S$ (position $i$, layer $\ell$). Choose a target $(T, i^*, \ell^*, M^*, f)$: target prompt, position, layer, model and an optional mapping $f$. Then run $M^*$ on $T$ while overwriting
$$
\bar h^{\ell^*}_{i^*} \leftarrow f\big(h^{\ell}_{i}\big),
$$
and read the continuation of $T$. Examples:
- **Logit lens:** $T=S$, $\ell^* = L$, $f=\mathrm{id}$. **Tuned lens:** the same with $f$ = learned affine map.
- **Token identity** (training-free next-token inspection): $T$ = a few-shot "identity" prompt such as `cat -> cat; 1135 -> 1135; hello -> hello; ?`, with $h^\ell_i$ patched in at the `?` position.
- **Attribute extraction:** $T$ = "The CEO of x", with the subject's representation patched in at `x`.
- **Entity description:** $T$ asks for a description of `x`, which shows how an entity resolves across source layers.
- **Cross-model:** $M \ne M^*$ (e.g. 7B→13B in the same family) with a learned affine $f$.

## Key findings
- The token-identity Patchscope estimates next-token predictions better than the logit lens and competitively with the tuned lens, *without training*. It is particularly better on early layers.
- Attribute extraction by patching subject representations into a target prompt beats linear probing in several layer ranges, again without training data.
- Entity descriptions show a gradual **entity-resolution** process. Early layers give partial or wrong expansions of multi-token entity names, and the correct entity emerges after the first few layers.
- A larger model can usefully explain a smaller model's representations (cross-model patching with an affine map).
- In multi-hop factual queries, patching the hidden state of the first-hop answer into the second-hop prompt can correct errors. This suggests the model *has* the intermediate fact but fails to route it ("knows but doesn't connect").

## Information-bottleneck lens
Each Patchscope is a decoder $q(\cdot\mid h)$ with a different inductive bias. Different configurations therefore give different lower bounds on $I(h_\ell; Z)$ for different targets $Z$ (next token, entity, attribute). The empirical message is that **early and middle layers hold much more than next-token information**. Entity identity and attributes are present and verbalisable even when the next-token read-out is uninformative. That is evidence of *routing* rather than compression: information is carried in a non-output basis and becomes output-aligned only later. The multi-hop result locates a bottleneck in *transport* (attention moving information between positions), not in storage. What is observable depends strongly on the target prompt, i.e. on the "downstream task" posed to the decoder.

## Limitations / critiques
- Results depend on target-prompt design. A failure to decode does not show absence.
- The decoder model may generate from its own priors (it can "hallucinate an explanation") instead of reading out $h$. Controls are needed.
- Evaluation covers a limited set of factual and entity datasets.
- Patching a single position at a single layer ignores distributed representations.

## Connections
- **interpreting GPT: the logit lens; Eliciting Latent Predictions… Tuned Lens:** special cases of the framework.
- **Locating and Editing Factual Associations in GPT:** causal tracing is a Patchscope with corrupted-source/clean-target patching. Patchscopes' attribute extraction complements ROME's mid-layer MLP localisation.
- **Sparse Autoencoders Find Highly Interpretable Features:** an alternative, unsupervised decoder for the same hidden states.
- **Seed paper:** extends "what is retained" from token identity to entity- and attribute-level content.

## Open questions / ideas
- Can a Patchscope give a *quantitative* MI estimate (e.g. via the decoder's log-likelihood of gold attributes) comparable across layers and tasks?
- **Experiment:** on Llama-3-8B, take 2k (subject, relation, object) triples. For each layer $\ell$ of the last subject token, measure $\log p_{M}(\text{object}\mid T_r, h^\ell)$ using relation-specific target prompts $T_r$. Run this under three source contexts: a factual-QA prompt, a translation prompt containing the same entity, and a plain-text mention. If the per-layer curves of attribute decodability differ by source task, then what the model keeps about an entity at inference depends on the task framing, an inference-time analogue of Voita et al.'s objective dependence.
