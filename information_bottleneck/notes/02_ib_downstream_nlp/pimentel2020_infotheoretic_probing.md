# Information-Theoretic Probing for Linguistic Structure

**Authors:** Tiago Pimentel, Josef Valvoda, Rowan Hall Maudslay, Ran Zmigrod, Adina Williams, Ryan Cotterell · **Venue / Year:** ACL 2020 · **Link:** [arXiv:2004.03061](https://arxiv.org/abs/2004.03061)
**Theme:** Task-dependent bottlenecks in (pre-LLM) Transformers · **Tags:** `probing` `mutual-information` `data-processing-inequality` `control-functions` `multilingual` `BERT`

## TL;DR
The paper defines probing as **estimating the mutual information** $I(T;R)$ between a linguistic property $T$ and a representation $R$. It argues that one should use the *best-performing* probe, because a tighter cross-entropy bound gives a better MI estimate. By the data-processing inequality, a contextual representation of a token carries no more information than the sentence itself. Probing for "whether information is present" is therefore close to trivial. The meaningful quantity is the **gain** of a representation over a control function, such as a type-level embedding. Experiments on BERT across 11 typologically diverse languages find that this gain is modest.

## Why it matters for this store
The seed paper also measures MI between representations and linguistic variables, though with a non-parametric clustering estimator. Pimentel et al. supply the formal grounding and a sharp warning. Shannon MI is invariant to invertible processing, so "layer $\ell$ keeps less about $Y$" is only meaningful when the layer map loses information (non-invertibly) or the MI is estimated relative to a model family. This bears directly on reading the seed paper's layerwise MI curves and on the contrast between MDL and accuracy in this theme.

## Problem & setup
- **Representation:** BERT (multilingual) contextual embeddings. Baselines are type-level embeddings (fastText) and one-hot word identity.
- **Tasks:** POS tagging and dependency-arc labelling on Universal Dependencies treebanks in 11 languages.
- **Question:** how much information about $T$ does BERT add beyond what is available from the word type?

## Method
MI is decomposed as $I(T;R) = H(T) - H(T\mid R)$. $H(T)$ is estimated from label frequencies. $H(T\mid R)$ is **upper-bounded** by the cross-entropy of any probe $q_\theta$:
$$H(T\mid R) \le H_{q_\theta}(T\mid R) = -\mathbb E_{(t,r)}\big[\log q_\theta(t\mid r)\big],$$
so better probes give tighter estimates of $I(T;R)$.

**Data-processing inequality.** For a sentence $S$ and contextual representation $R=f(S)$, $I(T;S) \ge I(T;R)$. If $f$ is injective, the two are equal, so BERT "contains" exactly the information in the sentence.

**Control functions and gain.** For a control function $c$ (for example, mapping a token to its type-level embedding):
$$\mathcal G(T,R,c) = I(T;R) - I(T;c(R)),$$
the information gained by contextualization over the control.

## Key findings
- With properly specified probes, BERT's information gain over type-level baselines on POS and dependency labelling is **small** in most of the languages examined. Much of the task information is already available from word identity.
- Gains vary across languages and tasks. They are larger where morphology or context matters more for disambiguation.
- Simpler probes do not necessarily give more "faithful" results. Probe simplicity measures a different thing, *ease of extraction*, which the authors suggest should be studied as a separate question.

## Information-bottleneck lens
- **Where the bottleneck is:** under Shannon MI, a deterministic and (near-)injective Transformer layer is *not* a bottleneck at all. Compression can only appear through non-invertibility, noise, finite precision, or a computational constraint on the reader.
- This explains why IB-style layer analyses (including the seed paper) rely on discretized or clustered estimators, and why MDL or $\mathcal V$-information may be better suited to describing a "task-dependent bottleneck" in practice.
- **Downstream dependence:** the gain $\mathcal G$ is task-specific. A layer can add a lot for one $T$ and almost nothing for another.
- Measured at inference only.

## Limitations / critiques
- The claim that "the best probe is the right probe" depends on how well the probe generalizes. With finite data, very expressive probes can overfit, so the estimate is not a strict bound on test data.
- The choice of control function largely determines what "gain" means.
- Pre-LLM models and token-level syntactic tasks only.

## Connections
- **Seed (Voita et al., 2019):** gives the theoretical caveats for reading MI-across-layers curves.
- **Designing and Interpreting Probes with Control Tasks:** argues against selectivity-driven simple probes, though both papers use controls.
- **Information-Theoretic Probing with MDL:** the main counter-proposal, which keeps MI-like units but includes probe complexity.
- **Understanding Dataset Difficulty with V-Usable Information:** resolves the DPI issue by restricting the model family. Usable information *can* increase with processing.

## Open questions / ideas
- Estimate the gain $\mathcal G$ per layer and per training checkpoint, with the input-embedding layer as the control function.
- Compare Shannon-MI estimates (best probe) with $\mathcal V$-information (restricted probe) at each layer. Their gap is a measure of how much "computation" a layer has done for task $T$.
- Extend to decoder-only LLMs, where causal masking makes a token's representation a non-injective function of the full sentence.
