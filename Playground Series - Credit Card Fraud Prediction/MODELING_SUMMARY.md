# Playground Series — Credit Card Fraud Prediction

Working log: one row per submission, what changed, what the data turned out to be, and what was rejected.

- Task: binary classification of `is_fraud`, scored with **ROC-AUC**. Ran 2026-11-01 – 2026-11-30.
- Data: 699,960 train / 299,984 test rows; 13 numeric, 5 categorical and 6 boolean features, no missing values.
  Original dataset: 20,000 rows (`original_data/credit_card_fraud_2026.csv`).
- Positive rate: 1.670% in train (11,689 frauds), 1.695% in the original data (339 frauds).
- Notebook: [`notebooks/credit_card_fraud_prediction.ipynb`](notebooks/credit_card_fraud_prediction.ipynb).
- Approach: the S6E10 playbook (ablation harness, decide by CV, diversity, meta-stack, keep own members private).

---

## 1. Leaderboard history

| Round | Change | OOF AUC (blend) | LB | Δ LB |
|---|---|---|---|---|
| 1 | Raw features, 5-fold LightGBM + XGBoost + CatBoost, rank blend | 0.946667 | 0.94736 | — |
| 3 | 3-leaf trees (min 500 rows per leaf): LightGBM + XGBoost + CatBoost, rank blend | 0.947865 | 0.94816 | +0.00080 |
| 4 | 96-key digit-trie target encoding, seed-bagged XGBoost d2 + LightGBM 4 leaves (3 seeds, full refit), rank blend | 0.950706 | 0.95147 | +0.00331 |
| 5 | Meta-stack on Kaggle: 39 public OOF members + our 5, hill climbing + LR (C = 0.01) mix, nested CV | 0.951596 (nested) | 0.95182 | +0.00035 |
| 6 | CV pick: goodpjw2008's 201-member wide stack as is (nothing of ours or of the bundle adds to it; section 11) | 0.952565 (nested) | 0.95285 | +0.00103 |
| 7 | Public pick: goodpjw2008's "cv2" file (their CV-led stack with part of one LM's weight moved to two GPT-2 seeds) | 0.952664 (in-sample) | 0.95379 | — |
| 8 | Final pick 1: the wide stack with the zero-fraud zones parked at the bottom (section 12) | — | 0.95293 | +0.00008 |
| 9 | Final pick 2: cv2 with the same zones | — | 0.95385 | +0.00006 |

**CV / LB:** round 1 scored 0.00069 *above* its OOF AUC. With about 1,000 frauds in the public split, the fold
AUCs (sd about 0.004 on 140k rows) imply a public-LB sd of roughly 0.006 for a single file, so this offset says
nothing yet; only differences between files on the same rows, and CV, can be read.
Round 3: OOF +0.00120, public +0.00080; round 4: OOF +0.00284, public +0.00331. Every round sits 0.0003 – 0.0008
above OOF on the public rows, and public has followed CV step for step.

## 2. What the data turned out to be (round 1 EDA)

- **Train and test are a random split**; the original data differs (values clipped at range ends, wider amounts),
  and `customer_age` has a generator comb in the synthetic files.
- **No exact overlap** with the original rows and no duplicate rows in train: the original data can only help
  through models or statistics.
- **Signal:** `cvv_retry_count` (0 → 1%, 2–3 → ~40%), the six boolean flags (12 – 17% when set, VPN and new merchant
  lower), merchant category (gift cards, crypto, gaming 5 – 7%), no authentication (6.4%), merchant risk, velocity,
  transaction count, customer age, recency. Card type, channel, device, distance, card age, balance, hour and weekday
  carry little.
- **Structure:** features are nearly independent and effects mostly monotone, close to additive.
- **Noise:** about 2,340 frauds per validation fold; fold AUCs span 0.940 – 0.951. The public LB (about 1,000 frauds)
  will be far noisier than in S6E10.

## 3. Round 1 (2026-11-01)

| candidate (fast LightGBM, lr 0.1) | OOF AUC | mean fold Δ | t | adopted |
|---|---|---|---|---|
| raw features (baseline) | 0.944910 | — | — | — |
| + `orig_pred` (model of the original data; 0.928 alone on train) | 0.942955 | −0.001971 | −4.4 | no |
| + `orig_te` (per-value fraud rates of the original data) | 0.944692 | −0.000195 | −0.6 | no |
| + `freq` (value counts) | 0.944498 | −0.000374 | −1.3 | no |
| native categoricals | 0.944804 | −0.000066 | −0.3 | no |

Full models on the raw features: XGBoost 0.946168, LightGBM 0.945949 (558 trees at lr 0.03), CatBoost 0.945704;
rank correlation 0.974 – 0.987; **rank blend 0.946667** (+0.0005, 5 of 5 folds). The fast LightGBM stops after ~100
trees: the trees overfit quickly, so round 2 tests capacity, the original rows as training data, and a binned GLM.

## 4. Round 2 (2026-11-01): capacity, original rows, binned GLM

| candidate (fast LightGBM, lr 0.1) | OOF AUC | mean fold Δ vs raw | t | adopted |
|---|---|---|---|---|
| 15 leaves, min_child 200 | 0.945956 | +0.001068 | 4.9 | yes |
| **7 leaves, min_child 500** | **0.946709** | **+0.001748** | **13.7** | **yes (best)** |
| 31 leaves, min_child 200, lambda 10 | 0.946038 | +0.001077 | 6.7 | yes |
| original rows added to training | 0.944498 | −0.000439 | −4.4 | no |

- **Capacity is the lever:** a single fast LightGBM with 7 leaves beats the round-1 blend of three full models.
  Smaller trees keep winning, consistent with the near-additive structure of the EDA.
- **The original data hurts twice** (as a teacher in round 1, as extra rows here): its fraud relationship differs from
  the synthetic one.
- **Binned GLM** (one-hot + 20 quantile bins, LogisticRegression C=0.5, 10 seconds): 0.944206 alone, rank correlation
  0.956 – 0.974 with the trees, +0.00013 on the round-1 blend (4/5 folds, t = 1.8, below the bar). Kept for round 3.
- Round 3 (in the notebook): 2 – 5 leaves and 500 – 2,000 rows per leaf, then LightGBM / XGBoost / CatBoost rebuilt at
  the best capacity, blended with and without the GLM.

## 5. Round 3 (2026-11-01): tiny trees

| fast LightGBM (lr 0.1), vs 7 leaves / 500 | OOF AUC | mean fold Δ | t | adopted |
|---|---|---|---|---|
| 2 leaves (stumps), 500 | 0.947296 | +0.000557 | 5.7 | yes |
| **3 leaves, 500** | **0.947582** | **+0.000872** | **6.2** | **yes (best)** |
| 4 leaves, 500 | 0.947560 | +0.000849 | 9.9 | yes |
| 4 leaves, 2000 | 0.945746 | −0.000959 | −8.6 | no |
| 5 leaves, 1000 | 0.946959 | +0.000259 | 1.6 | no |
| 7 leaves, 1000 | 0.946782 | +0.000138 | 1.3 | no |
| 7 leaves, 2000 | 0.945066 | −0.001564 | −11.9 | no |

Full models at 3 leaves / 500: LightGBM 0.947848 (5,669 trees, lr 0.03), XGBoost depth 2 0.947624, CatBoost depth 2
0.947265; **rank blend 0.947865** (+0.00118 over round 1, 5/5 folds; only +0.00002 over LightGBM alone). The GLM now
costs −0.00025 and is dropped. From 63 to 3 leaves: +0.0027 OOF with the same features.

**Next:** the S6E10 winners' target-first GPT-2 classifier (memory note `playground-great-storyteller`) as the main
lever; on the tabular side an EBM, seeds, and the public OOF libraries.

## 6. The GPT-2 Storyteller (S6E10 winners' target-first classifier), Colab

`notebooks/storyteller_gpt2_colab.ipynb`, Google AI Pro (Colab, 200 compute units a month; A100 at 6.73 units/hour,
so about 30 A100 hours a month).

**Smoke run (2026-11-01, A100-SXM4-40GB):** replica 239 rows/s, classifier 254 rows/s, scoring 655 sequences/s
(rows are long: 24 fields with long column names). Sanity AUC 0.5773 on 10,000 held-out rows after only 300 replica
and 1,000 classifier steps: says nothing yet. Projected A100 hours (replica 60 epochs):

| folds | epochs | orders | replica | training | scoring | total | units |
|---|---|---|---|---|---|---|---|
| 5 | 8 | 30 | 1.4 | 24.5 | 55.9 | 81.8 | ~550 |
| 5 | 4 | 16 | 1.4 | 12.3 | 29.8 | 43.5 | ~290 |
| 5 | 3 | 8 | 1.4 | 9.2 | 14.9 | 25.5 | ~170 |
| 3 | 3 | 8 | 1.4 | 4.6 | 10.8 | 16.8 | ~115 |
| 3 | 2 | 6 | 1.4 | 3.1 | 8.1 | 12.6 | ~85 |

The winners' full recipe does not fit; scoring (2 labels × orders per row) is the largest cost. Next: a **proof run**
(replica 60 epochs, saved; fold 0 for one epoch; 20,000 held-out rows scored with 8 orders, next to the round-3
LightGBM on the same rows; about 2.2 hours, ~15 units) before committing the rest. Open question: with only 1.7%
frauds (about 9,400 per training fold), the label-conditional likelihood of the fraud class is learned from far fewer
rows than in S6E10's balanced data.

## 7. Public notebooks reviewed (2026-11-03, `other notebooks/`)

The public top is **0.9518 – 0.9520** (we: 0.94816). What they all share:

- **Digits leak the label** (goodpjw2008's S6E11 series): the data is an LLM-written copy, so each piece of a number
  carries label signal (fraud rate by first decimal of `hours_since_last_txn`: .0 2.20%, .6 1.27%).
- **96 target-encoded keys** (lazyyeou, Nilanjan_Saha123): 24 exact values, 36 digit-trie keys (integer part, cents,
  `int(x/10)`, `int(10x)`, length + leading digits), 36 GPT-2 token keys; nested out-of-fold encoding, smoothing 20.
  Single depth-2 XGBoost / 4-leaf LightGBM: about **0.9505** OOF (raw-view LightGBM 0.9481, like our 0.9478).
- **Seed bagging of the encoding** (5 inner-split seeds): 0.95037 → 0.95077. **Full-data refit** for test predictions:
  +0.0001 – 0.0002 public every time they compared.
- **Joint sparse GLM** (one-hot of every value and key + splines + the 96 encoding logits, C = 0.01): 0.9501.
- **Public OOF banks** (lazyyeou, Nilanjan_Saha123, goodpjw2008's *S6E11 Fraud Series Artifacts*): pooled stacks
  reach nested CV 0.9512; blends chosen by nested CV (hill climb + logistic stack mix).
- Rejected there: pair TE (−0.0007), kNN features, trie-smoothed TE, row-format features, > 8 encoding seeds.

Our round 4 (`notebooks/digit_trie_te.ipynb`) adapts the 96-key encoding, measures it with our ablation rule, and
builds seed-bagged XGBoost (depth 2) / LightGBM (4 leaves) members with full refit. Next: a Kaggle meta-stack
pooling the public OOF banks with our members (and the Storyteller, kept private, if the proof run holds up).

## 8. Round 4 (2026-11-03): digit-trie target encoding

`notebooks/digit_trie_te.ipynb` (36 minutes on the M4's CPU for six members).

| fast LightGBM (4 leaves, lr 0.1) | OOF AUC | mean fold Δ vs previous | t | adopted |
|---|---|---|---|---|
| raw columns | 0.947608 | — | — | — |
| + counts, decimals as numbers | 0.947746 | +0.000163 | 0.7 | no |
| + value TE (24) | 0.948779 | +0.001079 | 6.9 | yes |
| + digit-trie TE (60) | 0.950066 | +0.001255 | 3.6 | yes |
| + GPT-2 token TE (96) | 0.950299 | +0.000197 | 1.1 | no (diversity) |

Members (lr 0.03, 96 keys, refit on all rows for test): XGBoost depth 2, seeds 0.950536 / 0.950387 / 0.950480, bag
**0.950657**; LightGBM 4 leaves 0.950517 / 0.950325 / 0.950380, bag **0.950619**; rank blend **0.950706**
(+0.00284 over round 3). Matches the public notebooks (single 0.9505, 5-seed bag 0.95077).

## 9. Meta-stack on Kaggle (2026-11-03): public OOF banks + our members

`notebooks/kaggle_s6e11_meta_stack.ipynb` (CPU, 8 minutes). Inputs: our private dataset `S6E11 Own Members` (TE bags
and round-3 trees), goodpjw2008's *S6E11 Fraud Series Artifacts*, and the notebooks of lazyyeou, Nilanjan_Saha123,
megayak, aphoristicartist and yekenot. 60 pairs found, 44 kept (15 seed copies, 1 duplicate).

- Best public members: goodpjw2008's `gb_bag5` **0.951506** (and its seeds 0.9514), megayak's `glm_boost` 0.951375;
  the 96-key and lazyyeou bags 0.9507 – 0.9508; ours 0.95066 / 0.95062.
- Nested CV: **mix of hill climbing + LR (C = 0.01) 0.951596**, LR alone 0.951588, hill 0.951535, rank mean 0.951254.
- **Our members add nothing:** public pool alone 0.951613, with ours 0.951596 (−0.000016, 0 of 5 folds). Our TE
  members are the same idea as the public banks, with fewer seeds. As in S6E10, only a member nobody else has can
  move this stack: the Storyteller.
- Loader fix after the run: `gb_s0` … `gb_s4` sit next to `gb_bag5` and were kept as separate members; the seed-copy
  rule now matches any `_bag*` sibling.

## 10. Storyteller proof run (2026-11-03, A100)

Replica: 60 epochs on the 20,000 original rows (37,500 steps, 79 minutes, loss 0.60 → 0.59), saved to Drive. Fold 0:
one epoch on its 560k training rows (37 minutes, loss 0.56 → 0.55), then 20,000 held-out rows scored with 8 orders
(8 minutes). (A variable-shadowing bug in the scoring function stopped the first attempt after training; the model
was still in memory and was scored after the fix.)

| on the same 20,000 rows of fold 0 (336 frauds) | AUC |
|---|---|
| Storyteller, 1 epoch, 8 orders | 0.92921 |
| LightGBM round 3 | 0.94430 |
| 50/50 rank blend | 0.94003 |
| rank correlation | 0.901 |

Far behind, unlike S6E10 (where it led the best tree by +0.0009). Most likely reason: the Storyteller learns
P(row | fraud) and P(row | legit) separately, and the fraud side has seen ~9,400 rows once (S6E10: ~250k rows per
class, 8 epochs). Next: `MODE = 'proof2'`, the same model continued for 3 balanced epochs (all frauds × 4 +
120,000 legit rows each; the prior is added back at scoring, so repeating frauds changes only how much data the fraud
side gets), scored on the same rows, ~45 minutes. Decide on the full run from that.

**Proof 2 (2026-11-03, A100, 45 minutes):** the fold-0 model continued for 3 balanced epochs (all frauds × 4 +
120,000 legit rows each), same 20,000 rows:

| | AUC |
|---|---|
| Storyteller, balanced | **0.94338** (1 epoch: 0.92921) |
| LightGBM round 3 | 0.94430 |
| blend 20 / 35 / 50% Storyteller | 0.94602 / 0.94663 / **0.94670** |
| rank correlation | 0.922 |

The imbalance diagnosis held: balanced epochs lifted it +0.014, level with the trees, and its rank correlation
(0.92, against 0.99 between trees) makes a 50/50 blend +0.0024 over LightGBM on these rows. Open: whether it adds
to the TE members, which use the same digit signal (`notebooks/storyteller_check.ipynb`, local).

**Local check against the TE members** (`notebooks/storyteller_check.ipynb`, same 20,000 rows, 300 bootstrap
resamples): TE bags 0.94880; + 10% Storyteller 0.94925 (+0.00045, gain in 98% of resamples); **+ 20% 0.94943
(+0.00063, 95%)**; + 30% +0.00058 (85%); at 50% the gain is gone. Rank correlation with the TE bags 0.923. Same order
as the S6E10 winners' GPT member on a 245-pair stack (+0.00049). **Decision: full run** (5 folds, the proof-2 recipe
per fold, 8 orders for held-out rows, 4 for test; fold 0 reuses the proof-2 model; about 14 A100 hours, ~95 units).

## 11. Storyteller full run, the public language models, and the final stack (2026-11-05 – 11-14)

**Storyteller full run** (Colab A100, 2–3 hour sessions resumed from Drive checkpoints): folds 0–3 scored, fold 4 left unrun.

| fold | ours (1 plain + 3 balanced epochs) | masayakawamata's public GPT-2 (8 epochs) |
|---|---|---|
| 0 | 0.94347 | 0.94888 |
| 1 | 0.94735 | 0.95032 |
| 2 | 0.95063 | 0.95531 |
| 3 | 0.94504 | 0.94987 |

**What changed while it ran:** target-first language models went public with OOF on our split: masayakawamata's GPT-2
(OOF 0.95003, about 120 GPU hours) and megayak's LM (0.95043), later goodpjw2008's compact LM seed 7 and a second GPT-2
seed. goodpjw2008's 201-member wide stack (`wide_lm_stack_nested.npy`, nested CV 0.952565) holds the first two; with
Part 9 at 0.3 it scored public 0.95298.

**Fold-0 check** (`notebooks/storyteller_vs_public_lm.ipynb`): ours added +0.00007 when the two public LMs were extra
inputs, nothing on top of the wide stack alone; the full run went on. That comparison was against a weakened base (see below).

**Final stack** (`notebooks/final_stack.ipynb`, local, CPU). Base: the wide stack. Candidates: the two public LMs again,
amanatar's bundle (`rank1_q17_streams.npz`, 14 more public models with OOF: two new LMs, GP+DVAE, TabPFN, GLMs, GBDTs, nets),
our TE bags, round-3 trees and the Storyteller. Three rounds of measurement (seed-7 meta folds with global ranks; then the
members' own split with within-fold ranks and mean within-fold AUC): **nothing adds**. Final round: all 14 bundle models
−0.00015 (t −4.3, 0/5 folds), every group between −0.00007 and −0.00001, Storyteller +0.00001 (t 1.1). A logistic regression
on top of the 201-member stack only adds noise; the CV pick is the wide stack itself.

**The public ladder (0.95330 – 0.95388)** starts from amanatar's 0.95370 file. Its OOF counterpart scores 0.95204
(goodpjw2008's replay) or 0.95254 (the bundle's own): not above the wide stack, while the public board puts it +0.0010 above,
about 3 – 5 sd of a public gap measured on random 60k-row samples (±0.00032). Either that file is tuned to the public rows or
the wide stack's OOF overstates it. goodpjw2008's "bold" mix (public 0.95386) and "Bold then Bolder" (0.95388, 8 public probes
in a day) build on it.

**Final-pick plan:** one CV pick (the wide stack, `submissions/submission_cv_stack.csv`) and one public-board pick from the
0.95370 family, since Kaggle keeps the better of the two and CV and the public board disagree on which is right.

## 12. Endgame (2026-11-15 – 11-30), final picks and result

**The public board after 0.95388.** The 0.95417 step came from a ridge "public model" fitted on 66 – 69 scored files
(leaderboard probing); measured on labelled rows it lost about −0.0004. The public pick therefore moved to files with
CV support: goodpjw2008's CV-led stack (public 0.95387), then its "cv2" variant (in-sample OOF 0.952664, nested +7.3
points over the CV-led file on 4 of 5 folds, public 0.95379). The public pick check is in
`notebooks/kaggle_s6e11_final_pick_check.ipynb`, published on Kaggle during the competition.

**Zero-fraud zones.** The last jump of the public board (0.9555 → 0.958) started from rule-defined zones on
`velocity_score`, `merchant_risk_score`, hours / transactions / distance and `auth_method` that contain no fraud at all
in train (66,749 rows) and cover 28,548 test rows; those rows are parked below all others. `notebooks/zone_parking.ipynb`
measured it on our files: parking on the wide stack's OOF gains **+11.8 points** (+0.000118, 5 of 5 folds, +8.8 to
+15.7), a small real gain. On the public board: wide stack 0.95285 → 0.95293, cv2 0.95379 → 0.95385. The rest of the
climb to 0.958 (extrapolations, pairwise multipliers, blends tuned on the public score) had no OOF support.

**Final picks (2026-11-30):** `submission_cv_stack_zones.csv` (public 0.95293) and `submission_cv2_zones.csv`
(public 0.95385).

**Result:** private 0.94816 as read from the final leaderboard, about rank 1,000, down about 400 places from the
public board. Still to check: which pick scored it. The number equals round 3's public score, and both picks were
expected near 0.950 on private.

**What the 2nd place did (altansener's writeup):** 274 models (139 own, 135 public on the shared split) plus 40
group-average columns from about 2,500 GBDTs; best single approach a GLM + boosting (0.9513); biggest single gain
(+7e-5) a self-supervised transformer pretrained by masked-value filling on train + test, then fine-tuned. A gain only
counted if it beat a near-copy control by at least 1e-5, on at least 4 of 5 folds, in a bootstrap, and on a second
stack version. Their only zone was `merchant_risk_score < 12.8`; wider zones failed their held-out tests. Their
public-tuned stack (public 0.95425) was their worst on private (0.94859); their honest files sat steadily +0.0004
above CV on public and scored 0.95003 – 0.95006 on private.

**Lessons:** check zero-target zones in the first week; never take a public-board climb without OOF support; a
language-model member is only an edge while nobody else has one (the public ones came within a week).
