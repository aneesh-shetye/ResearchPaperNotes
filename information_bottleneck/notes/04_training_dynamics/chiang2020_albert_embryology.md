# Pretrained Language Model Embryology: The Birth of ALBERT

**Authors:** Cheng-Han Chiang, Sung-Feng Huang, Hung-yi Lee · **Venue / Year:** EMNLP 2020 (short paper) · **Link:** [arXiv:2010.02480](https://arxiv.org/abs/2010.02480)
**Theme:** Observability during training · **Tags:** `pretraining-dynamics` `ALBERT` `MLM` `probing` `checkpoints`

## TL;DR
The authors pretrain ALBERT from scratch and analyse intermediate checkpoints. They study (i) how well tokens of each part of speech are reconstructed under MLM, (ii) linguistic probes, (iii) world-knowledge probes, and (iv) downstream fine-tuning. Different POS are learned at **different rates**. Linguistic knowledge, world knowledge and downstream performance do **not** generally increase monotonically with more pretraining: knowledge can be gained and then partly lost.

## Why it matters for this store
The seed paper (Voita et al., 2019) finds that the MLM objective gives a two-stage layer profile: token identity is first lost ("context encoding") and then partly rebuilt in top layers ("token reconstruction"). Chiang et al. look at the same objective over *training time* rather than depth. Their result that knowledge does not grow monotonically is a direct warning against assuming that final checkpoints are the most informative, and a reason to run observability experiments along the training trajectory.

## Problem & setup
- **Model:** ALBERT (cross-layer parameter sharing, factorised embeddings), pretrained from random initialisation with its MLM (+ sentence-order prediction) objective. Checkpoints are saved throughout.
- **Analyses per checkpoint:**
  1. **Token reconstruction by POS:** MLM accuracy on masked tokens, split by POS tag.
  2. **Linguistic probes:** edge-probing-style tasks (e.g. POS, constituents, coreference) on frozen representations from different layers.
  3. **World knowledge:** LAMA-style cloze queries.
  4. **Downstream:** fine-tuning on GLUE-style tasks from each checkpoint.
- Code and checkpoints are released (`d223302/albert-embryology`).

## Method
For each POS class $c$, reconstruction accuracy at step $t$ is
$$\mathrm{Acc}_c(t)=\frac{1}{|M_c|}\sum_{i\in M_c}\mathbb{1}\big[\arg\max_v p_{\theta_t}(v\mid x_{\setminus i}) = x_i\big],$$
where $M_c$ is the set of masked positions whose gold POS is $c$. Probes are trained on frozen layer-$\ell$ features $h^{(\ell)}_{\theta_t}$ for each checkpoint $t$:
$$\min_\phi\ \mathbb{E}\big[-\log q_\phi(y\mid h^{(\ell)}_{\theta_t}(x))\big],$$
which gives a (layer × time) map of linearly or shallowly decodable information.

## Key findings
- **POS-dependent learning speed:** Tokens of different parts of speech become predictable at different stages of pretraining. Accuracy on some classes rises much earlier than on others, so the MLM does not learn the vocabulary uniformly.
- **Non-monotone knowledge:** Probing accuracy for linguistic knowledge, world-knowledge accuracy and downstream performance do not generally keep improving with pretraining. Some peak at intermediate checkpoints and then drop or flatten.
- **More steps ≠ more knowledge:** The authors' headline conclusion is that more pretraining steps do not necessarily give a model more complete knowledge.

## Information-bottleneck lens
- **Fitting → compression?** Not measured with MI. The non-monotone probe curves fit a story in which a representation first fits decodable features and later compresses or rearranges some of them as the MLM objective is optimised further. This matches the seed paper's claim that MLM keeps what the reconstruction objective needs, not everything a probe can decode.
- **Where is the bottleneck?** ALBERT's shared layers and factorised embedding are an explicit *architectural* bottleneck, which makes the model a natural testbed. Whether sharing changes the time-ordering compared with BERT is not isolated here.
- **Training-time metrics:** per-POS MLM accuracy, layer-wise probe accuracy, LAMA accuracy and fine-tuning scores against step.

## Limitations / critiques
- One architecture (ALBERT) and one pretraining run; the noise from seeds is not characterised.
- Probe accuracy mixes the information that is present with how easy it is to extract. No control tasks or MDL probing.
- It is a short paper, so the mechanistic explanation of *why* knowledge is forgotten is limited.

## Connections
- **Seed (Voita et al., 2019):** the same MLM objective. Voita's layer profile (losing and then reconstructing token identity) could itself have a training-time trajectory.
- **Probing Across Time (Liu et al., 2021):** the RoBERTa companion study with a broader probe suite. It agrees that linguistic knowledge comes early and is stable while factual and reasoning knowledge is slower or unstable.
- **SVCCA learning dynamics (Saphra & Lopez, 2019):** the LSTM-era precursor of "syntax first".
- **Sudden Drops in the Loss (Chen et al., 2024):** a mechanistic MLM phase transition behind syntax acquisition.

## Open questions / ideas
- Is the non-monotonicity real forgetting or a change of *format* (still present, but no longer linearly decodable)? MDL probes or MI estimates could tell these apart.
- **Experiment (Pythia):** Across Pythia-1B checkpoints, compute next-token loss separately by UPOS of the *target* token (tagged with spaCy on a held-out Pile slice) together with layer-wise linear probes for UPOS and for a LAMA subset. Fit a "time-to-half-final-loss" for each POS class, and flag probes whose accuracy peaks before the end of training. Repeat on the deduplicated-Pile twin to test whether non-monotonicity is caused by data repetition.
