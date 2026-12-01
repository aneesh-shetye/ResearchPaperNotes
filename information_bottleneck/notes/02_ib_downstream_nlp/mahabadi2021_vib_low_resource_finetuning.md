# Variational Information Bottleneck for Effective Low-Resource Fine-Tuning

**Authors:** Rabeeh Karimi Mahabadi, Yonatan Belinkov, James Henderson · **Venue / Year:** ICLR 2021 · **Link:** [arXiv:2106.05469](https://arxiv.org/abs/2106.05469)
**Theme:** Task-dependent bottlenecks in (pre-LLM) Transformers · **Tags:** `VIB` `fine-tuning` `low-resource` `regularization` `dataset-bias` `BERT`

## TL;DR
**VIBERT** adds a variational information bottleneck between BERT's sentence representation and the classifier during fine-tuning. The bottleneck suppresses features that are irrelevant to the target task, which reduces overfitting on small datasets. The authors report gains on seven low-resource benchmarks over standard fine-tuning and prior regularizers, and better out-of-domain generalization on 13 of 15 NLI benchmarks, consistent with reduced reliance on dataset biases.

## Why it matters for this store
Pretraining leaves the representation with far more information than any single downstream task needs. This is the seed paper's point: what is kept depends on the *pretraining* objective, not the downstream one. VIBERT is the simplest way to **re-establish the bottleneck for a downstream task** at fine-tuning time, and its KL term gives a training-time read-out of how much input information the task head consumes.

## Problem & setup
- **Model:** BERT-base. The fine-tuning head is placed after a stochastic bottleneck on the pooled sentence representation.
- **Data:** low-resource text classification and inference, including subsampled datasets and small GLUE-style tasks (e.g., RTE, MRPC, STS-B, SciTail), plus 15 out-of-domain NLI test sets for transfer from (subsampled) SNLI/MNLI.
- **Baselines:** standard fine-tuning, dropout, Mixout and other fine-tuning regularizers.

## Method
Let $h=f(x)$ be BERT's sentence encoding. A small MLP gives $\mu(h),\Sigma(h)$, and $z\sim p_\theta(z\mid x)=\mathcal N(\mu(h),\Sigma(h))$. The classifier $q_\phi(y\mid z)$ sees only $z$. The objective is the VIB bound (Alemi et al., 2017):
$$\mathcal L_{\text{VIB}} = \mathbb E_{x,y}\Big[\mathbb E_{z\sim p_\theta(z\mid x)}\big[-\log q_\phi(y\mid z)\big]\Big] + \beta\,\mathbb E_x\Big[\mathrm{KL}\big(p_\theta(z\mid x)\,\|\,r(z)\big)\Big],$$
with $r(z)=\mathcal N(0,I)$ and the reparameterization trick. The KL term upper-bounds $I(X;Z)$ and the first term lower-bounds $I(Z;Y)$ up to a constant. The method is end-to-end, model-agnostic, and adds only the small bottleneck MLP. At inference the mean $\mu(h)$ is used.

## Key findings
- Better accuracy than standard fine-tuning and prior regularization methods on seven low-resource datasets, with the largest gains at the smallest training sizes.
- Better out-of-domain generalization on 13 of 15 NLI benchmarks when training on NLI and testing on held-out NLI datasets.
- Analysis suggests less reliance on superficial dataset biases (for example, hypothesis-only cues in NLI), consistent with the bottleneck removing easily learned but task-irrelevant features.
- Training curves show reduced overfitting: the gap between train and validation loss is smaller with VIB.

## Information-bottleneck lens
- **Bottleneck location:** an explicit Gaussian bottleneck on the sentence-level representation, between the pretrained encoder and the task head. The encoder is also fine-tuned, so pressure propagates into BERT.
- **Set by the downstream task:** only features predictive of $Y$ on the *fine-tuning distribution* survive. With small data, spurious features can be predictive too. VIB helps because spurious features tend to be more input-specific and cost more KL per bit of label information.
- $\beta$ controls the trade-off. The KL term is a **training-time observability signal**, tracking how much of BERT's general-purpose information the task really uses.
- Measured during training (KL and loss) and evaluated at inference.

## Limitations / critiques
- The bottleneck is on a single pooled vector, so token-level information flow is not controlled.
- $\beta$ needs tuning per task, and the gains shrink with more data.
- The VIB KL is an upper bound on $I(X;Z)$, and the link to the bias-robustness findings is empirical rather than theoretical.

## Connections
- **Seed (Voita et al., 2019):** downstream fine-tuning reshapes the representation shaped by pretraining. VIB makes that reshaping explicit.
- **Specializing Word Embeddings (for Parsing) by Information Bottleneck:** the same VIB at token level with a frozen encoder, for structured prediction.
- **InfoBERT:** IB-style regularization for fine-tuning aimed at adversarial robustness, not low-resource generalization.
- **Understanding Dataset Difficulty with V-Usable Information:** gives a tool (PVI) for diagnosing the artifact-laden examples that VIB implicitly down-weights.

## Open questions / ideas
- Place VIB at *different layers* during fine-tuning and see which layer's bottleneck helps most per task. Does this match Tenney-style task localization?
- Monitor the KL rate during LLM instruction tuning or RLHF as a cheap signal of how much input information the policy head uses.
- Compare VIB's learned rate with MDL probe codelength for the same task on the frozen encoder. Is a short MDL code predictive of a low optimal rate?
