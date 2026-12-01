# The Information Bottleneck Method

**Authors:** Naftali Tishby, Fernando C. Pereira, William Bialek · **Venue / Year:** Proc. 37th Annual Allerton Conference on Communication, Control and Computing, 1999 (arXiv April 2000) · **Link:** [arXiv:physics/0004057](https://arxiv.org/abs/physics/0004057)
**Theme:** IB foundations & estimating information in deep nets · **Tags:** `information-bottleneck` `rate-distortion` `mutual-information` `Blahut-Arimoto` `theory`

## TL;DR
Defines "relevant information" in a signal $X$ as the information it carries about another signal $Y$, and casts extracting it as lossy compression: find a compressed code $T$ of $X$ that keeps as much information about $Y$ as possible. This yields a variational principle (the IB Lagrangian), closed-form self-consistent equations for the optimal stochastic encoder, and an iterative algorithm that generalises Blahut–Arimoto.

## Why it matters for this store
This is the source of the objective the seed paper (Voita et al., 2019, arXiv:1909.01380) uses to read the Transformer layer stack: every layer's token representation is a candidate $T$, and the training objective (MT / LM / MLM) fixes what $Y$ is. The central idea of this store, that *what is kept vs. discarded depends on the target variable*, is already in the formulation. Change $Y$ and the optimal compression of the same $X$ changes.

## Problem & setup
- Joint distribution $p(x,y)$ over discrete variables, assumed known.
- Wanted: a (soft) partition / codebook $T$ of $X$ with the Markov chain $Y \leftrightarrow X \leftrightarrow T$, i.e. $T$ sees $Y$ only through $X$.
- Classic rate–distortion theory needs a distortion measure picked ahead of time. IB replaces it with the requirement that $T$ remain informative about $Y$. The distortion measure *emerges* from the problem instead of being assumed.

## Method
The IB functional to minimise over stochastic encoders $p(t\mid x)$:

$$
\mathcal{L}[p(t\mid x)] \;=\; I(X;T) \;-\; \beta\, I(T;Y), \qquad \beta \ge 0 .
$$

$I(X;T)$ is the *rate* (how much of $X$ is kept) and $I(T;Y)$ the *relevance*. The Lagrange multiplier $\beta$ moves along the trade-off. At $\beta\to 0$ everything is compressed away; as $\beta\to\infty$ the solution approaches a minimal sufficient statistic of $X$ for $Y$.

The stationary points satisfy the self-consistent equations

$$
p(t\mid x) = \frac{p(t)}{Z(x,\beta)} \exp\!\Big(-\beta\, D_{\mathrm{KL}}\big[p(y\mid x)\,\|\,p(y\mid t)\big]\Big),
$$
$$
p(t) = \sum_x p(x)\,p(t\mid x), \qquad
p(y\mid t) = \frac{1}{p(t)}\sum_x p(y\mid x)\,p(t\mid x)\,p(x).
$$

So the effective distortion between $x$ and codeword $t$ is $d(x,t)=D_{\mathrm{KL}}[p(y\mid x)\,\|\,p(y\mid t)]$. The distortion is derived from the problem, not chosen. Iterating the three equations (alternating projections) converges to a local optimum, which generalises the Blahut–Arimoto algorithm for rate–distortion. Sweeping $\beta$ traces the **information curve** $I(T;Y)$ vs. $I(X;T)$, which is concave and bounded above by $I(X;Y)$ (data-processing inequality). As $\beta$ increases, the solution goes through **bifurcations (phase transitions)** where clusters split.

## Key findings
- The relevance-constrained compression problem has an exact formal solution that mirrors rate–distortion theory.
- The KL divergence between predictive distributions arises naturally as the distortion, which justifies "soft clustering by predictive similarity".
- The trade-off parameter $\beta$ produces a hierarchy of increasingly fine representations, separated by structural phase transitions.
- The paper is a theory/method paper. Applications (e.g. word and document clustering) appear in companion and follow-up work, not as headline results here.

## Information-bottleneck lens
The bottleneck is the code $T$ itself. *Compressed:* every distinction among $x$'s that does not change $p(y\mid x)$. *Preserved:* the distinctions that do. Which is which depends **entirely on the choice of $Y$**. This is the formal version of the seed paper's claim that LM, MT and MLM objectives carve out different representations from identical inputs. The framework is static: no training dynamics and no inference-time measurement. It is an optimality criterion that later work uses as a lens on learned representations.

## Limitations / critiques
- Assumes $p(x,y)$ is known and variables are discrete. Continuous, high-dimensional settings need approximations (variational IB, MINE, noise injection).
- Non-convex in $p(t\mid x)$: the iterative algorithm finds local optima.
- For **deterministic** encoders of continuous $X$ (as in standard neural nets), $I(X;T)$ is infinite or degenerate. This becomes the core estimation problem in deep-learning applications (Saxe et al., 2018; Goldfeld et al., 2019).
- Shannon MI ignores computational accessibility of information (critique formalised by Xu et al., 2020).

## Connections
- **Deep Learning and the Information Bottleneck Principle** (Tishby & Zaslavsky, 2015) applies this functional to DNN layers via the information plane.
- **Opening the Black Box of Deep Neural Networks via Information** (Shwartz-Ziv & Tishby, 2017) measures the information-plane trajectories empirically.
- **Deep Variational Information Bottleneck** (Alemi et al., 2017) makes this Lagrangian trainable with neural encoders.
- **MINE** (Belghazi et al., 2018) gives a neural estimator usable for continuous IB.
- **Emergence of Invariance and Disentanglement** (Achille & Soatto, 2018) links minimal sufficient representations to invariance.
- **Seed:** Voita et al. (2019) use exactly $I(X;T)$ vs. $I(T;Y)$ language, with $Y$ set by the objective.

## Open questions / ideas
- For an LLM, what is the "right" $Y$? Next token, a downstream label, or a future span? Each gives a different optimal bottleneck.
- Do learned Transformer layers lie near the IB curve for their training objective, and do fine-tuning objectives move them along it or to a different curve?
- Can IB bifurcation points be detected empirically as phase transitions during pretraining?
