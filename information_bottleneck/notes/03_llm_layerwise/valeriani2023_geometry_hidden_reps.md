# The geometry of hidden representations of large transformer models

**Authors:** Lucrezia Valeriani, Diego Doimo, Francesca Cuturello, Alessandro Laio, Alessio Ansuini, Alberto Cazzaniga · **Venue / Year:** NeurIPS 2023 · **Link:** [arXiv:2302.00294](https://arxiv.org/abs/2302.00294)
**Theme:** Layer-wise compression, geometry and information flow in LLMs · **Tags:** `intrinsic-dimension` `geometry` `layer-selection` `self-supervised` `protein-LM`

## TL;DR
Tracking the intrinsic dimension (ID) and the composition of nearest neighbours of hidden representations layer by layer, the authors find a shared profile across large self-supervised transformers (protein language models and image-generative transformers): the data manifold first *expands* to high ID, then *contracts* sharply in intermediate layers, and stays low (or shows a small second peak) near the output. The semantic content of the data is best captured at the end of the first ID peak / at the ID minimum, giving an unsupervised recipe for picking the best layer for downstream tasks.

## Why it matters for this store
This is the geometric analogue of the seed paper's (Voita et al., 2019, arXiv:1909.01380) information-theoretic layer-by-layer analysis. Where Voita et al. measured MI between representations and input / output tokens and found objective-dependent "forget then predict" dynamics, Valeriani et al. measure *how many degrees of freedom* the representation uses and *which semantic neighbours* it groups together. The ID-minimum plays the role of a geometric bottleneck: a compressed, semantically organised representation that sits *inside* the network rather than at the output — a direct challenge to the assumption that the final layer is the most useful one.

## Problem & setup
- Models: large self-supervised transformers trained with (masked) language-modelling–style objectives on protein sequences (ESM-family protein LMs) and autoregressive pixel models on images (iGPT-family).
- Data: protein sequence datasets with known homology/family annotations; ImageNet images with class labels.
- Question: how does the geometry of the representation (dimensionality, local neighbourhood structure) evolve with depth, and where is semantic information most accessible?

## Method
- **Intrinsic dimension** per layer via the TwoNN estimator (Facco et al., 2017), which uses the ratio of distances to the first and second nearest neighbours, $\mu_i = r_{i,2}/r_{i,1}$. Under local uniformity $\mu$ follows a Pareto law, $P(\mu) = d\,\mu^{-d-1}$, so $d$ is fit from the empirical CDF: $-\log(1-F(\mu)) = d \log \mu$.
- **Neighbourhood overlap** between the $k$-NN graph of layer $\ell$ and a reference (another layer, or ground-truth labels):
$$\chi^{\ell,\mathrm{gt}}_k = \frac{1}{N}\sum_{i=1}^N \frac{1}{k}\sum_{j \in \mathcal{N}^\ell_k(i)} \mathbb{1}[y_j = y_i],$$
which measures how semantically "pure" local neighbourhoods are.
- Correlate the ID profile with neighbourhood purity and with downstream probe performance.

## Key findings
- A consistent ID profile across models and modalities: early **expansion** to a high-ID peak, then strong **contraction** in intermediate layers, then a plateau or a shallow second peak towards the output.
- Semantic information (protein homology / remote homology; image class) is most linearly and locally accessible around the **end of the first peak / the ID minimum**, not at the last layer.
- The ID profile can therefore be used as an **unsupervised layer-selection criterion** for downstream tasks, without labels.
- The pattern emerges with training and holds across model sizes in each family (qualitatively; see paper for scaling details).

## Information-bottleneck lens
- The bottleneck is a **geometric one in intermediate layers**: after the input is "unfolded" into a high-dimensional space, the network compresses to a low-ID manifold whose coordinates align with abstract semantic categories. The late layers re-expand slightly to serve the reconstruction/generation objective.
- This mirrors the seed paper's MLM finding (context-encoding then token-reconstruction phases) and the LM finding that top layers re-specialise for prediction. As in Voita et al., what is kept near the output is dictated by the *training objective*; what is useful for *downstream* tasks peaks in the middle.
- Downstream task performance **does peak at intermediate layers** here.
- Measured at inference on trained checkpoints (with some analysis of the profile's dependence on training).

## Limitations / critiques
- The core experiments are on protein LMs and image transformers, **not natural-language decoder LLMs**; the natural-language analogue is studied by Cheng et al. (2024), who find a *peak*, not a minimum, aligned with abstraction.
- ID estimators are sensitive to scale, noise and sample size; TwoNN gives a single global number per layer.
- Geometric compression is not the same as Shannon compression; no MI quantity is estimated.

## Connections
- **Seed (Voita et al., 2019):** geometric counterpart to MI-based layer analysis; shared conclusion that the objective shapes top layers.
- **Cheng et al., 2024, *Emergence of a High-Dimensional Abstraction Phase*:** same group/tooling applied to text LLMs; there the *high-ID* phase marks abstraction — an instructive contrast in sign.
- **Razzhigaev et al., 2023, *The Shape of Learning*:** ID and anisotropy profiles in text encoders/decoders.
- **Skean et al., 2025, *Layer by Layer*:** large-scale confirmation that intermediate layers beat the final layer on embedding tasks.

## Open questions / ideas
- Does the ID minimum coincide with a minimum of estimated $I(X;T_\ell)$ at fixed $I(T_\ell;Y)$ (a true IB optimum)?
- Is the location of the minimum task-dependent (homology vs. structure vs. function), as the IB view would predict?
- Can ID be monitored during pre-training as a cheap observability signal for when abstraction layers form?
