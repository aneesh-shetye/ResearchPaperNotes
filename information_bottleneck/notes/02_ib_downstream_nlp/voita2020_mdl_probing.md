# Information-Theoretic Probing with Minimum Description Length

**Authors:** Elena Voita, Ivan Titov · **Venue / Year:** EMNLP 2020 · **Link:** [arXiv:2003.12298](https://arxiv.org/abs/2003.12298)
**Theme:** Task-dependent bottlenecks in (pre-LLM) Transformers · **Tags:** `probing` `MDL` `online-coding` `variational-coding` `control-tasks`

## TL;DR
The paper replaces probe accuracy with the **minimum description length (MDL)** of the labels given the representations: how many bits are needed to transmit the labels when sender and receiver share the representations. MDL combines probe quality with the *effort* needed to reach it. Two estimators, *variational* and *online* codelength, agree with each other. MDL separates real linguistic tasks from control tasks, and pretrained from randomly initialized models, where accuracy cannot. It is also more stable across seeds and hyperparameters.

## Why it matters for this store
This is the direct information-theoretic follow-up from the seed paper's first author. The seed paper measures MI between layers and inputs/outputs. MDL probing gives a practical and well-founded way to ask *how easily* a layer gives up a downstream variable $Y$. That is the quantity that matters for whether a bottleneck has been set up "for" a task. It also gives the "MDL vs. accuracy" axis of this theme.

## Problem & setup
- **Representations:** ELMo layers, plus randomly initialized counterparts as baselines. Further experiments use edge-probing tasks on pretrained encoders.
- **Tasks:** POS tagging and the control tasks of Hewitt & Liang (2019), plus several edge-probing tasks (Tenney et al.).
- **Question:** can a single probe quantity tell real structure from memorization without hand-tuning probe size?

## Method
Labels $y_{1:n}$ are transmitted given representations $x_{1:n}$. The uniform code costs $n\log_2 K$ bits.

**Online (prequential) code.** Split the data at timesteps $1=t_0<t_1<\dots<t_S=n$. Send the first block with the uniform code. Then, for each block, train a probe $\theta_i$ on the data seen so far and encode the next block with it:
$$L^{\text{online}} = t_1\log_2 K - \sum_{i=1}^{S-1}\log_2 p_{\theta_i}\big(y_{t_i+1:t_{i+1}}\mid x_{t_i+1:t_{i+1}}\big).$$
**Variational code.** A Bayesian probe with a sparsity-inducing prior $\alpha$ and posterior $\beta$ over weights, encoded with bits-back:
$$L^{\text{var}} = \mathrm{KL}(\beta\,\|\,\alpha) - \mathbb E_{\theta\sim\beta}\Big[\sum_i \log_2 p_\theta(y_i\mid x_i)\Big].$$
**Compression** is reported as $n\log_2 K / L$, and higher means more regular.

Intuition: if $Y$ is easy to extract from $X$, the online probe learns quickly from little data and the code is short. If the probe has to memorize (as in control tasks), the early blocks cost many bits.

## Key findings
- Online and variational codelengths give the same rankings across tasks and layers.
- With accuracy, linguistic tasks and control tasks can reach similar values. Codelength clearly separates them: control tasks have much longer codes.
- Accuracy barely distinguishes pretrained from randomly initialized representations on some tasks. Codelength shows a large gap.
- MDL results are stable across random seeds and probe hyperparameters, whereas accuracy and selectivity depend on the probe configuration.
- The variational code also finds *how much* of the representation the probe actually uses, through the pruned architecture.

## Information-bottleneck lens
- MDL measures the **ease of extraction** of a task variable $Y$ from a layer $T_\ell$, which is a finite-sample, computationally limited relative of $I(T_\ell;Y)$. A layer that has formed a good bottleneck for $Y$ shows high compression.
- **Downstream dependence:** for the same layer, codelength varies sharply across tasks (POS vs. control vs. edge-probing tasks). This gives a per-task profile of how close the representation is to a usable sufficient statistic.
- Online codelength is the area under the probe's learning curve, so it also reflects *data efficiency*, which is related to $\mathcal V$-information (Ethayarajh et al., 2022).
- Measured at inference on frozen models. Applying the same estimator to checkpoints is straightforward.

## Limitations / critiques
- Results depend on the probe family (and the prior for variational coding). Codelength is still relative to a model class.
- The block schedule for online coding is a design choice, though the authors report robustness.
- It is costly for very large models and datasets, since one probe is trained per block.

## Connections
- **Seed (Voita et al., 2019):** same authors and the same goal of quantifying what layers keep. This paper replaces the clustering-based MI with a principled codelength.
- **Designing and Interpreting Probes with Control Tasks:** uses their control tasks and makes "selectivity" unnecessary.
- **Information-Theoretic Probing for Linguistic Structure:** a contrasting view, where the best probe estimates MI and simplicity is a separate question. MDL takes probe complexity into account.
- **Understanding Dataset Difficulty with V-Usable Information:** a related "usable information" measure, taken from the dataset side.
- **BERT Rediscovers the Classical NLP Pipeline:** a natural target for rerunning the layer analysis with MDL.

## Open questions / ideas
- MDL-per-layer curves across pretraining checkpoints for MT, LM and MLM objectives, as an MDL version of the seed paper.
- Apply online codelength to LLM residual streams for behavioural variables (refusal, truthfulness), with control tasks.
- Relate the online-code learning curve to the probe's $\mathcal V$-information and PVI.
