## Information Bottlenecks: from Specialised Transformers to LLMs

A literature store built around **Voita, Sennrich & Titov (EMNLP 2019), [*The Bottom-up Evolution of Representations in the Transformer*](https://arxiv.org/abs/1909.01380)**. That paper showed that the *training objective* (MT vs. LM vs. MLM) decides what a Transformer's layers keep and what they compress. The store follows that question into LLMs:

1. **What is a bottleneck, and how do we measure it?** (IB theory and MI estimation)
2. **How do downstream tasks set the bottleneck?** (probing and IB objectives in NLP)
3. **Where does the bottleneck sit in LLMs?** (layer-wise geometry, compression, information flow)
4. **When does it form?** (observability during training)
5. **Can we read it out and use it?** (observability at inference)

Each paper has a structured note (template: [`notes/_TEMPLATE.md`](notes/_TEMPLATE.md)). Each theme has a [Marp](https://marp.app/) slide deck in [`decks/`](decks). Start with the [overview deck](decks/00_overview.md).

> **Verification note:** arxiv.org could not be reached from the environment these notes were written in. Titles, authors, venues and IDs were checked against search-engine copies of the arXiv, ACL Anthology and OpenReview listings, and the notes come from the abstracts plus general knowledge of the papers. Numbers are given only where they were confirmed. Each note flags anything approximate (e.g. "schematic" equations). Please check details against the PDFs before citing.

### Rendering the decks
```sh
npx @marp-team/marp-cli decks/03_llm_layerwise.md -o 03_llm_layerwise.html   # or --pdf / --pptx
```
or open them with the *Marp for VS Code* extension.

---

### 0. Seed paper
| Paper | Authors | Year | Notes | Summary |
|:--|:--|:--:|:--|:--|
| [The Bottom-up Evolution of Representations in the Transformer](https://arxiv.org/abs/1909.01380) | Voita, Sennrich, Titov | 2019 | [notes](notes/00_seed/voita2019_bottom_up_evolution.md) | The training objective sets what each layer keeps: LM forgets the current token and forms the next one, MT keeps token identity, MLM loses and then reconstructs it. |

### 1. IB foundations & estimating information in deep nets
Deck: [`decks/01_ib_foundations.md`](decks/01_ib_foundations.md)

| Paper | Authors | Year | Notes | Summary |
|:--|:--|:--:|:--|:--|
| [The Information Bottleneck Method](https://arxiv.org/abs/physics/0004057) | Tishby, Pereira, Bialek | 1999 | [notes](notes/01_ib_foundations/tishby1999_information_bottleneck.md) | Defines the IB Lagrangian $I(X;T)-\beta I(T;Y)$: keep only what is relevant to a target $Y$. |
| [Deep Learning and the Information Bottleneck Principle](https://arxiv.org/abs/1503.02406) | Tishby, Zaslavsky | 2015 | [notes](notes/01_ib_foundations/tishby2015_deep_learning_ib_principle.md) | DNN layers as a Markov chain, placed in the information plane against the IB bound. |
| [Opening the Black Box of Deep Neural Networks via Information](https://arxiv.org/abs/1703.00810) | Shwartz-Ziv, Tishby | 2017 | [notes](notes/01_ib_foundations/shwartzziv2017_opening_black_box.md) | Information planes show a fitting phase followed by a compression phase during SGD. |
| [On the Information Bottleneck Theory of Deep Learning](https://openreview.net/forum?id=ry_WPG-A-) | Saxe et al. | 2018 | [notes](notes/01_ib_foundations/saxe2018_ib_theory_of_deep_learning.md) | Compression depends on the activation function and is not needed for generalisation. |
| [Deep Variational Information Bottleneck](https://arxiv.org/abs/1612.00410) | Alemi et al. | 2017 | [notes](notes/01_ib_foundations/alemi2017_deep_variational_ib.md) | Variational bounds make IB a trainable objective (cross-entropy + β·KL). |
| [Emergence of Invariance and Disentanglement in Deep Representations](https://arxiv.org/abs/1706.01350) | Achille, Soatto | 2018 | [notes](notes/01_ib_foundations/achille2018_emergence_invariance_disentanglement.md) | Minimality implies invariance; an IB on the weights controls overfitting. |
| [MINE: Mutual Information Neural Estimation](https://arxiv.org/abs/1801.04062) | Belghazi et al. | 2018 | [notes](notes/01_ib_foundations/belghazi2018_mine.md) | Neural Donsker–Varadhan lower bound for estimating MI in high dimensions. |
| [Estimating Information Flow in Deep Neural Networks](https://arxiv.org/abs/1810.05728) | Goldfeld et al. | 2019 | [notes](notes/01_ib_foundations/goldfeld2019_estimating_information_flow.md) | MI is vacuous in deterministic nets; in noisy nets, "compression" is geometric clustering. |
| [A Theory of Usable Information Under Computational Constraints](https://arxiv.org/abs/2002.10689) | Xu et al. | 2020 | [notes](notes/01_ib_foundations/xu2020_usable_information.md) | $\mathcal V$-information: what a bounded predictor family can extract; the formal basis of probing. |
| [How Does Information Bottleneck Help Deep Learning?](https://arxiv.org/abs/2305.18887) | Kawaguchi et al. | 2023 | [notes](notes/01_ib_foundations/kawaguchi2023_how_does_ib_help.md) | Generalisation bounds that scale with $I(X;Z\mid Y)$ rather than parameter count. |

### 2. Task-dependent bottlenecks in (pre-LLM) Transformers: probing & IB objectives
Deck: [`decks/02_ib_downstream_nlp.md`](decks/02_ib_downstream_nlp.md)

| Paper | Authors | Year | Notes | Summary |
|:--|:--|:--:|:--|:--|
| [BERT Rediscovers the Classical NLP Pipeline](https://arxiv.org/abs/1905.05950) | Tenney, Das, Pavlick | 2019 | [notes](notes/02_ib_downstream_nlp/tenney2019_bert_rediscovers_pipeline.md) | Edge probing: each task's information peaks at a task-specific depth, in classical-pipeline order (POS → syntax → entities → SRL → coreference). |
| [How Contextual are Contextualized Word Representations?](https://arxiv.org/abs/1909.00512) | Ethayarajh | 2019 | [notes](notes/02_ib_downstream_nlp/ethayarajh2019_how_contextual.md) | Upper layers are more context-specific and anisotropic; geometric counterpart of the seed paper's loss of token identity. |
| [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368) | Hewitt, Liang | 2019 | [notes](notes/02_ib_downstream_nlp/hewitt2019_probes_control_tasks.md) | Control tasks and selectivity show expressive probes can memorise rather than reveal structure. |
| [Specializing Word Embeddings (for Parsing) by Information Bottleneck](https://arxiv.org/abs/1910.00163) | Li, Eisner | 2019 | [notes](notes/02_ib_downstream_nlp/li2019_specializing_embeddings_ib.md) | A per-token VIB on frozen ELMo keeps only what a parser needs, imposing a task-specific bottleneck. |
| [Information-Theoretic Probing with Minimum Description Length](https://arxiv.org/abs/2003.12298) | Voita, Titov | 2020 | [notes](notes/02_ib_downstream_nlp/voita2020_mdl_probing.md) | Replaces probe accuracy with MDL codelength; stable and separates real tasks from control tasks. |
| [Information-Theoretic Probing for Linguistic Structure](https://arxiv.org/abs/2004.03061) | Pimentel et al. | 2020 | [notes](notes/02_ib_downstream_nlp/pimentel2020_infotheoretic_probing.md) | Probing as MI estimation; by the data-processing inequality, only the gain over a control is meaningful. |
| [An Information Bottleneck Approach for Controlling Conciseness in Rationale Extraction](https://arxiv.org/abs/2005.00652) | Paranjape et al. | 2020 | [notes](notes/02_ib_downstream_nlp/paranjape2020_ib_rationale_extraction.md) | An IB over sentence masks with a sparse prior controls rationale length for downstream prediction. |
| [Variational Information Bottleneck for Effective Low-Resource Fine-Tuning](https://arxiv.org/abs/2106.05469) | Mahabadi, Belinkov, Henderson | 2021 | [notes](notes/02_ib_downstream_nlp/mahabadi2021_vib_low_resource_finetuning.md) | A VIB on BERT's sentence encoding during fine-tuning reduces overfitting and improves out-of-domain generalisation. |
| [InfoBERT: Improving Robustness of Language Models from an Information Theoretic Perspective](https://arxiv.org/abs/2010.02329) | Wang et al. | 2021 | [notes](notes/02_ib_downstream_nlp/wang2021_infobert.md) | A token-level IB regulariser plus an anchored-feature MI term improves adversarial robustness. |
| [Understanding Dataset Difficulty with V-Usable Information](https://arxiv.org/abs/2110.08420) | Ethayarajh, Choi, Swayamdipta | 2022 | [notes](notes/02_ib_downstream_nlp/ethayarajh2022_v_usable_information.md) | V-usable information and PVI measure dataset and instance difficulty relative to a model family. |

### 3. LLMs: layer-wise compression, geometry & information flow
Deck: [`decks/03_llm_layerwise.md`](decks/03_llm_layerwise.md)

| Paper | Authors | Year | Notes | Summary |
|:--|:--|:--:|:--|:--|
| [The geometry of hidden representations of large transformer models](https://arxiv.org/abs/2302.00294) | Valeriani et al. | 2023 | [notes](notes/03_llm_layerwise/valeriani2023_geometry_hidden_reps.md) | Intrinsic dimension expands then contracts; semantics is best captured at the intermediate ID minimum. |
| [Dissecting Recall of Factual Associations in Auto-Regressive Language Models](https://arxiv.org/abs/2304.14767) | Geva et al. | 2023 | [notes](notes/03_llm_layerwise/geva2023_dissecting_factual_recall.md) | Factual recall in three steps: subject enrichment, relation propagation, attribute extraction. |
| [Label Words are Anchors: An Information Flow Perspective for Understanding In-Context Learning](https://arxiv.org/abs/2305.14160) | Wang et al. | 2023 | [notes](notes/03_llm_layerwise/wang2023_label_words_anchors.md) | Shallow layers gather demonstration information into label-word anchors; deep layers read it out. |
| [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668) | Delétang et al. | 2023 | [notes](notes/03_llm_layerwise/deletang2023_lm_is_compression.md) | LMs as arithmetic-coding compressors; they beat domain-specific compressors on images and audio. |
| [The Shape of Learning: Anisotropy and Intrinsic Dimensions in Transformer-Based Models](https://arxiv.org/abs/2311.05928) | Razzhigaev et al. | 2023 | [notes](notes/03_llm_layerwise/razzhigaev2023_shape_of_learning.md) | Decoder anisotropy peaks mid-stack; ID rises then falls over training (expansion, then compression). |
| [Information Flow Routes: Automatically Interpreting Language Models at Scale](https://arxiv.org/abs/2403.00824) | Ferrando, Voita | 2024 | [notes](notes/03_llm_layerwise/ferrando2024_information_flow_routes.md) | Attribution-based information-flow graphs per prediction, about 100× cheaper than patching. |
| [The Unreasonable Ineffectiveness of the Deeper Layers](https://arxiv.org/abs/2403.17887) | Gromov et al. | 2024 | [notes](notes/03_llm_layerwise/gromov2024_unreasonable_ineffectiveness_deeper_layers.md) | Up to about half the deep layers can be pruned (and healed) with little QA loss. |
| [Compression Represents Intelligence Linearly](https://arxiv.org/abs/2404.09937) | Huang et al. | 2024 | [notes](notes/03_llm_layerwise/huang2024_compression_intelligence_linearly.md) | Bits per character on domain corpora is almost linear with benchmark score across 31 LLMs. |
| [Emergence of a High-Dimensional Abstraction Phase in Language Transformers](https://arxiv.org/abs/2405.15471) | Cheng et al. | 2024 | [notes](notes/03_llm_layerwise/cheng2024_high_dim_abstraction_phase.md) | An intermediate high-ID phase marks the first full abstraction and the first transferable layers; it forms during training. |
| [The Remarkable Robustness of LLMs: Stages of Inference?](https://arxiv.org/abs/2406.19384) | Lad et al. | 2024 | [notes](notes/03_llm_layerwise/lad2024_stages_of_inference.md) | Layer deletion and swapping suggest four stages, from detokenisation to residual sharpening. |
| [Exploring Information Processing in LLMs: Insights from Information Bottleneck Theory](https://arxiv.org/abs/2501.00999) | Yang et al. | 2025 | [notes](notes/03_llm_layerwise/yang2025_ib_theory_llm_information_processing.md) | An explicit IB view of LLMs: compress into a task space, then decompress to predict. |
| [Layer by Layer: Uncovering Hidden Representations in Language Models](https://arxiv.org/abs/2502.02013) | Skean et al. | 2025 | [notes](notes/03_llm_layerwise/skean2025_layer_by_layer.md) | Intermediate layers often beat the last layer; a mid-depth entropy "compression valley" deepens over training. |
| [Rethinking the Understanding Ability across LLMs through Mutual Information](https://arxiv.org/abs/2505.23790) | Wang, Ding, Zou | 2025 | [notes](notes/03_llm_layerwise/wang2025_understanding_mutual_information.md) | Fano-bound MI shows decoders gaining and then discarding input information late, echoing the seed paper's LM vs. MLM result. |
| [The Generalization Ridge: Information Flow in Natural Language Generation](https://arxiv.org/abs/2507.05387) | Chang, Deng, Chen | 2025 | [notes](notes/03_llm_layerwise/chang2025_generalization_ridge.md) | Predictive MI peaks at upper-middle layers (the "ridge"); models rely on it more under distribution shift. |

### 4. Observability during training
Deck: [`decks/04_training_dynamics.md`](decks/04_training_dynamics.md)

| Paper | Authors | Year | Notes | Summary |
|:--|:--|:--:|:--|:--|
| [Critical Learning Periods in Deep Networks](https://arxiv.org/abs/1711.08856) | Achille, Rovere, Soatto | 2019 | [notes](notes/04_training_dynamics/achille2019_critical_learning_periods.md) | The Fisher information of the weights rises and then falls; early deficits cause permanent damage. |
| [Understanding Learning Dynamics Of Language Models with SVCCA](https://arxiv.org/abs/1811.00225) | Saphra, Lopez | 2019 | [notes](notes/04_training_dynamics/saphra2019_svcca_learning_dynamics.md) | SVCCA over checkpoints: POS information settles before topic information. |
| [Pretrained Language Model Embryology: The Birth of ALBERT](https://arxiv.org/abs/2010.02480) | Chiang, Huang, Lee | 2020 | [notes](notes/04_training_dynamics/chiang2020_albert_embryology.md) | Across checkpoints, parts of speech are learned at different rates and downstream scores don't rise steadily. |
| [Probing Across Time: What Does RoBERTa Know and When?](https://arxiv.org/abs/2104.07885) | Liu et al. | 2021 | [notes](notes/04_training_dynamics/liu2021_probing_across_time.md) | Linguistic knowledge is learned early; facts and commonsense later; reasoning never stably. |
| [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895) | Olsson et al. | 2022 | [notes](notes/04_training_dynamics/olsson2022_induction_heads.md) | Induction heads form in a phase change that coincides with a jump in in-context learning. |
| [Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217) | Nanda et al. | 2023 | [notes](notes/04_training_dynamics/nanda2023_grokking_progress_measures.md) | Grokking splits into memorisation, circuit formation and cleanup (fit, then compress). |
| [Pythia: A Suite for Analyzing LLMs Across Training and Scaling](https://arxiv.org/abs/2304.01373) | Biderman et al. | 2023 | [notes](notes/04_training_dynamics/biderman2023_pythia.md) | 16 LLMs on identical data order with 154 checkpoints each: the workhorse for training-time observability. |
| [Sudden Drops in the Loss: Syntax Acquisition, Phase Transitions, and Simplicity Bias in MLMs](https://arxiv.org/abs/2309.07311) | Chen et al. | 2024 | [notes](notes/04_training_dynamics/chen2024_sudden_drops_syntax.md) | Syntactic attention structure appears abruptly, together with a sudden drop in the loss. |
| [The Developmental Landscape of In-Context Learning](https://arxiv.org/abs/2402.02364) | Hoogland et al. | 2024 | [notes](notes/04_training_dynamics/hoogland2024_developmental_landscape_icl.md) | The local learning coefficient finds developmental stages without supervision, including complexity drops. |
| [Information-Theoretic Progress Measures reveal Grokking is an Emergent Phase Transition](https://arxiv.org/abs/2408.08944) | Clauw, Stramaglia, Marinazzo | 2024 | [notes](notes/04_training_dynamics/clauw2024_info_progress_grokking.md) | O-information shows feature learning, then synergistic emergence, then decoupling and compression. |

### 5. Observability at inference
Deck: [`decks/05_inference_observability.md`](decks/05_inference_observability.md)

| Paper | Authors | Year | Notes | Summary |
|:--|:--|:--:|:--|:--|
| [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) | nostalgebraist | 2020 | [notes](notes/05_inference_observability/nostalgebraist2020_logit_lens.md) | Applying the unembedding to every layer shows intermediate layers holding refined next-token guesses, rarely the input token. |
| [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) | Meng et al. | 2022 | [notes](notes/05_inference_observability/meng2022_rome_causal_tracing.md) | Causal tracing locates factual recall in mid-layer MLPs at the last subject token; ROME edits facts with a rank-one update. |
| [Confident Adaptive Language Modeling](https://arxiv.org/abs/2207.07061) | Schuster et al. | 2022 | [notes](notes/05_inference_observability/schuster2022_calm.md) | Per-token early exit with calibrated confidence: the depth needed varies per token and task. |
| [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112) | Belrose et al. | 2023 | [notes](notes/05_inference_observability/belrose2023_tuned_lens.md) | Per-layer affine translators give a more reliable lens than the logit lens; prediction trajectories flag anomalous inputs. |
| [The Internal State of an LLM Knows When It's Lying](https://arxiv.org/abs/2304.13734) | Azaria, Mitchell | 2023 | [notes](notes/05_inference_observability/azaria2023_internal_state_lying.md) | Probes on hidden states predict statement truthfulness; intermediate layers beat the last layer. |
| [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600) | Cunningham et al. | 2023 | [notes](notes/05_inference_observability/cunningham2023_sparse_autoencoders.md) | Sparse overcomplete dictionaries recover more interpretable features than neurons or PCA. |
| [DoLa: Decoding by Contrasting Layers Improves Factuality in LLMs](https://arxiv.org/abs/2309.03883) | Chuang et al. | 2024 | [notes](notes/05_inference_observability/chuang2024_dola.md) | Contrasting early- and late-layer logit-lens distributions improves factuality; factual tokens resolve late. |
| [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) | Xiao et al. | 2024 | [notes](notes/05_inference_observability/xiao2024_attention_sinks.md) | The first tokens act as attention sinks; keeping them enables stable streaming inference. |
| [Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models](https://arxiv.org/abs/2401.06102) | Ghandeharioun et al. | 2024 | [notes](notes/05_inference_observability/ghandeharioun2024_patchscopes.md) | Patching hidden states into crafted prompts lets the LLM verbalise them; unifies lenses and causal tracing. |
| [INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection](https://arxiv.org/abs/2402.03744) | Chen et al. | 2024 | [notes](notes/05_inference_observability/chen2024_inside_eigenscore.md) | EigenScore over middle-layer embeddings of sampled answers detects hallucinations. |
| [Massive Activations in Large Language Models](https://arxiv.org/abs/2402.17762) | Sun et al. | 2024 | [notes](notes/05_inference_observability/sun2024_massive_activations.md) | A few huge, input-independent activations act as bias terms and drive attention sinks. |
| [Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs](https://arxiv.org/abs/2406.15927) | Kossen et al. | 2024 | [notes](notes/05_inference_observability/kossen2024_semantic_entropy_probes.md) | Linear probes on single-pass hidden states predict semantic entropy cheaply, even before generation. |
