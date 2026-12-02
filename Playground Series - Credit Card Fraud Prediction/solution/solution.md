2nd Place Solution: Beware wrath of public board notebooks poisoning your agents.
Thanks
Chris Deotte, for "Sharing Code for 500 Models" and his kaggle-playground-solutions repos. Reading complete winning solutions from earlier Playground episodes taught me how to build a large model collection and stack it.
Everyone who shared honest OOF and test predictions on the common folds: goodpjw2008 (OOF bank, compact LMs), megayak (GLM + boosting, LM, MLP), masayakawamata, mojjeed (GPT-2 Storyteller), davutkursun (GPT-2, RealMLP), busyaprime, queyrusi, dariushafshar and many more. About half of the models in my final stack are your work.
Playground Series S6E11: Predicting Credit Card Fraud (ROC-AUC)

I finished 2nd on the private leaderboard. On the public board I was only about 640th of 3,784. I never tuned anything to the public board: every decision was made on one fixed 5-fold cross-validation (CV), with a strict rule for what counts as a real improvement. This post covers what worked, what didn't, and why I think the big shake-up happened.

My two final submissions	CV (5-fold)	Public LB	Private LB
D1: my main stacked model	0.953299	0.95374	0.95003
D1P: the same, plus 3 public models' predictions	0.953269	0.95383	0.95006
A few terms I use below:

OOF (out-of-fold) predictions: each training row is predicted by a model that never saw that row during training.
Stacking: training a second model on top of many models' OOF predictions to combine them.
1e-5: 0.00001 AUC. Late in this competition, most real improvements were only a few of these.
1. Validation came first
One split, used for everything: StratifiedKFold(5, shuffle=True, random_state=42) on the training file, in file order. Many public notebooks used the exact same split and shared their OOF and test predictions. So I could add their models to my stack directly, with no leakage, without retraining anything.
Each idea was judged by what it added to the stack. A new model scoring well on its own means little. What matters is whether the stack gets better when you add it.
My rule for a real improvement:
at least +1e-5, measured against a copy control. I also added a near-copy of an existing model; that alone often reads about +0.7e-5, just because the stacker spreads its weight differently. The new idea had to beat the copy, not just zero.
better on at least 4 of the 5 folds;
still positive in a bootstrap test (95% confidence);
holds up on a second version of the stack.
I wrote each test plan down before running it. Over the competition I ran hundreds of experiments, about 100 on the last day alone. When you try that many things, the best-looking result is usually a little lucky. Deciding the rules in advance kept me honest.
I never chose anything by public score. Across my honest submissions, the public score was a steady +0.00043 above my CV, so I could trust the CV.
2. What the data showed
The synthetic data has fingerprints. There are 700k training rows, 24 features and a 1.67% fraud rate.
Some exact values repeat hundreds of times, each with its own fraud rate. Even the decimal digits carry signal.
The most useful features were target encodings: the average fraud rate for each exact value, and for each digit of a value.
These were always computed inside the training folds only, otherwise they leak.
The signal is mostly simple and additive. Very small trees (2–4 leaves) on these encodings, and logistic-regression-style models (GLMs), worked best. Models built to find complex feature interactions added nothing.
A "zero fraud" zone. In the training data, every row with merchant_risk_score < 12.8 (11,613 rows) is non-fraud. So in every submission I put the 4,980 test rows below 12.8 at the very bottom of the ranking.
Wider zones didn't work. Some public notebooks used wider "zero zones". They looked good on the training data but failed my held-out tests, and they also scored lower on private: .95003 vs .95006 for the same file with and without them.
3. The base models
My final stack combines 274 models' predictions:

139 are my own.
135 are public OOF predictions made on the same folds.
On top of those come 40 summary columns. I grouped my ~2,500 gradient-boosting models into 40 groups and averaged each group, so they fit in without swamping everything else.
Model family	Best single CV	Notes
Gradient boosting (LightGBM / XGBoost / CatBoost) on raw features + target encodings	~0.9503	the backbone, ~2,500 models
GLM + boosting: a logistic regression on the encodings, then small trees correct what it misses	0.9513	the best single approach
Target encodings at several smoothing strengths	—	a clear gain as extra stack members
GPT-2 language models that read each row as a sentence	0.9508	mine plus public ones; a small but real gain
Self-supervised transformer	0.9494	+7e-5 to the stack, the biggest single gain (details below)
RealMLP, TabM, EBM, TabPFN-3.5 with a GLM feature, a hashed-pairs logistic model	0.944–0.9509	small, but different enough to help
The self-supervised transformer: first it learned the data's structure without labels. It practiced filling in hidden values on the training and test rows. Only then was it trained to predict fraud. Without that first step it didn't help at all, so using the test rows (without labels) was the key.

4. How the models are combined
Stacker 1: a regularized logistic regression on all the model predictions.
Each model's predictions are first turned into ranks, so every model is on the same scale.
Groups of very similar models (for example, many seeds of the same recipe) get a stronger penalty, so no single group can dominate.
The 40 group-average columns were added the same way. They improved the CV by +2.1e-5 on all 5 folds, and that version became D1.
Stacker 2: forward selection with a bootstrap check. I call it LAPS.
It builds a small team of models one at a time. At each step it looks at the most promising pairs of models to add, checks them with a bootstrap test, and adds the better one.
It stops at 40 models. I ran it with 16 different random seeds and averaged them.
The final blend: 65% stacker 1 + 35% stacker 2 (on ranks). Then the "zero fraud" rows go to the bottom.
I tested the 65% weight with nested CV: anything from 65% to 80% scored the same, and 50% was clearly worse.
D1P = D1 plus 3 public models: megayak's MLP, adil's GLM and davutkursun's GPT-2. They lowered my CV a tiny bit (−3e-5) but raised the public score by about +9e-5 and the private score by +3e-5. Picking one of each, D1 and D1P, was my hedge.

5. Progress over time
Best scores from each day's submissions (106 submissions in total):

Day	Main change	Best public	Best private
Nov 14	first stacks of boosting models	0.95071	0.94783
Nov 15	forward selection of models in pairs	0.95170	0.94920
Nov 16	averaging the forward selection over many seeds	0.95218	0.94948
Nov 17	public OOF predictions added	0.95425*	0.94963
Nov 18	blending the two stackers; the self-supervised transformer	0.95343	0.94979
Nov 19	the "zero fraud" rule	0.95358	0.94994
Nov 20–22	more seeds, more models	0.95363	0.94995
Nov 24–28	cleaning up the model pool, the 3 public columns, per-group penalties	0.95387	0.95008
Nov 29	D1 / D1P, the final picks	0.95383	0.95006
Nov 30	last-day experiments (not picked)	0.95381	0.95014
* This one is the cautionary tale in section 6.

6. Why the shake-up: my own warning example
On Nov 17 I built a stack that included some public models which had been tuned to the public leaderboard.

CV	Public	Private
That stack	0.95260	0.95425, my best public score ever	0.94859, my worst late submission
Its public score was 0.00165 above its CV; my honest files were about 0.00043 above. I never picked it.

I believe most of the hundreds of public scores between 0.955 and 0.97 came from the same kind of thing. They chained public submissions, tuned blends and zones to the public score, and made "ladder" submissions. That fits the ~60k public test rows, but it doesn't carry over to the other ~240k.

7. What didn't work
Automatic feature generation (OpenFE, random feature search, featuretools): I screened hundreds of thousands of candidate features and found no real signal. Files built from the "best" ones looked better on CV but lost on the leaderboard. They were picked from so many candidates that the CV gain was luck.
Adding the original (real) dataset: it hurt, by −0.0006 to −0.0011.
Tabular foundation models alone: TabPFN v2/3.5, TabICL / TabICLv2, Mitra, Seldon-mini and fine-tuning TabPFN-3.5 all added nothing. The one exception was TabPFN-3.5 given a GLM prediction as an extra feature, which helped a tiny bit.
Other models: TabPack, FM/DeepFM, CNNs and transformers on the digits, graph neural networks, nearest-neighbour models, and an LLM scoring rows zero-shot (0.79 AUC).
Training small models to copy the big stack (distillation): it leaks, because the stack's OOF predictions already contain information from the labels.
Last-day stacking ideas (none beat D1):
stacking all ~900 available models;
a plain logistic regression stack;
averaging within model families first;
bagging the stacker;
forward selection looking at 3 models at a time instead of 2;
a third layer of blending.
Wider or "soft" zero-fraud zones: worse out-of-fold, and worse on private.
8. Hardware
**NVIDIA RTX 5070 Ti (16 GB) for last 14 days, RTX 3060 Mobile 6gb for first 2 days , I have been motivated by arrival of the GPU, Promised myself to not play video games with it.
Extra GPUs: private Kaggle notebooks (T4) and Google Colab ( L4) for some of the language-model and transformer experiments.
Workflow: I used Claude AI agents to help write, run and log the experiments + Google coal / noble gas models for reviews.
9. Lessons
Choose 42 as the honest CV split early and never change it. Then public OOF predictions become free extra models, and every comparison is fair.
Judge a new model by what it adds to the stack, compared with a copy of a model you already have. A different model beats a strong but similar one.
Use the test rows without labels (self-supervised pretraining). That was my biggest single gain.
Use the public board as a sanity check, not a target. My best public file was my worst private one.
Decide your test before you run it. That saved me from many small CV "gains" that were only luck.
Final note : I feel like public board models poisoned many people's AI agents, noteoboks section is filled with them, if you look at this competition's top 30 private, many have less than 10 submisisons, this does not seem to have happened in the past at this scale. I think i could not get 2nd place without the epidemic

Thank you all for reading

Author
Altan Sener
altansener


Share
Citation
Altan Sener. 2nd Place Solution, Agents Attempting To Survive Board Models. https://www.kaggle.com/competitions/playground-series-s6e11/writeups/2nd-place-solution. 2026. Kaggle

