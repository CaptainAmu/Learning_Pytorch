# %% [markdown]
# > ### Environment: `torch_finance`
# >
# > Run this notebook with the **`torch_finance`** conda environment
# > (kernel: **Python (torch_finance)**). If your editor shows the kernel as
# > missing, the environment does not exist yet — see
# > [README § Setup](README.md#setup) for the one-block command that creates it.
# >
# > Two things this environment exists to guarantee:
# >
# > 1. **`numpy` stays below 2.0.** NumPy 2.x breaks `torch` 2.1 and
# >    `matplotlib` 3.8 at import time, and `pip` will happily upgrade it as a
# >    transitive dependency of something else.
# > 2. **The packages stay out of `~/.local`.** A `pip install --user` is
# >    account-global *and* sits ahead of an environment's own `site-packages`
# >    on `sys.path` — even inside a conda env. This environment sets
# >    `PYTHONNOUSERSITE=1` (in its activation hook and in its kernel spec) so
# >    that cannot happen.

# %% [markdown]
# # A2 · Interview drills
#
# **Appendix to:** *PyTorch & ML for quant research interviews*
#
# 48 questions of the kind that get asked **verbally**, at speed, in a quant
# research interview. Each has a target time. Answers are collapsed — click
# `answer` to open, but **say your answer out loud first**, because the failure
# mode in a real interview is knowing something and not being able to
# articulate it in 40 seconds.
#
# ### How to use this
#
# 1. **Cold pass.** Cover the answers. Speak each one aloud, timed. Mark
#    yourself: ✓ fluent / ~ knew it but rambled / ✗ didn't know.
# 2. Everything marked ~ or ✗ → go back to the notebook cited in the answer.
# 3. **Second pass 48 hours later.** Spaced repetition matters more here than
#    additional reading.
# 4. The last section (§G) is live-coding: type the solution before opening it.
#
# ### The three things being tested
#
# Interviewers are checking, in roughly this order:
#
# * **Can you be wrong out loud?** Saying "I'd guess X, and here's how I'd
#   check" beats silence, and beats bluffing.
# * **Do you reach for the right order of magnitude?** ($R^2$ on daily returns,
#   how many years for $t=2$, what an AUC of 0.53 is worth.)
# * **Do you know what would break your answer?** Every good answer ends with
#   a caveat.
#
# | § | Topic | Questions |
# |---|---|---|
# | A | Linear regression and inference | 1–11 |
# | B | Classification and probability | 12–19 |
# | C | Trees and boosting | 20–26 |
# | D | Neural networks and PyTorch | 27–35 |
# | E | Sequences and attention | 36–41 |
# | F | Quant evaluation and backtesting | 42–48 |
# | G | Live coding | 6 tasks |

# %%
import sys, math, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
sys.path.insert(0, "src")
print("Ready. Cover the answers, start a timer, and speak out loud.")

# %% [markdown]
# ---
# ## A · Linear regression and inference
#
# **Q1.** Derive the OLS estimator. *(45s)*
#
# <details><summary>answer</summary>
#
# Minimise $S(\beta)=\|y-X\beta\|^2$. Expand: $y'y - 2\beta'X'y + \beta'X'X\beta$.
# Set the gradient to zero: $-2X'y + 2X'X\beta = 0$, giving the **normal
# equations** $X'X\hat\beta = X'y$, so $\hat\beta = (X'X)^{-1}X'y$. The Hessian
# is $2X'X\succeq0$, so it is a minimum — strict if $X$ has full column rank.
#
# Geometrically: $\hat y = Hy$ with $H=X(X'X)^{-1}X'$ the orthogonal projection
# onto $\mathrm{col}(X)$. (Notebook 02 §1, A1 §1.)
# </details>
#
# **Q2.** What does the $t$-statistic on a coefficient actually tell you, and
# what does it not? *(45s)*
#
# <details><summary>answer</summary>
#
# $t_j = \hat\beta_j/\mathrm{SE}(\hat\beta_j)$ is the number of standard errors
# the estimate sits from zero. It tests **only** $H_0:\beta_j=0$ — i.e. whether
# the effect *exists*.
#
# It says nothing about **size**, economic meaning, or tradability. With
# $n=18{,}000$ a feature explaining 0.2% of variance can have $|t|=5$. Notebook
# 02 §11 shows exactly that: $R^2=0.004$ with $F$-test $p=5\times10^{-11}$.
#
# It also assumes the standard error is right — which under heteroskedasticity
# or autocorrelation it is not (Q7).
# </details>
#
# **Q3.** Why $n-k$ in $\hat\sigma^2 = e'e/(n-k)$? *(40s)*
#
# <details><summary>answer</summary>
#
# Because $e=(I-H)\varepsilon$ and $E[\varepsilon'A\varepsilon]=\sigma^2\mathrm{tr}(A)$
# for symmetric $A$, so $E[e'e]=\sigma^2\mathrm{tr}(I-H)=\sigma^2(n-k)$ — using
# $\mathrm{tr}(H)=\mathrm{tr}((X'X)^{-1}X'X)=k$.
#
# Intuitively: you spent $k$ degrees of freedom fitting the mean surface, so the
# residuals are "too small". Dividing by $n$ biases $\hat\sigma^2$ down by
# $(n-k)/n$ — 25% when $n=20,k=5$. The sample-variance $n-1$ is the case $k=1$.
# </details>
#
# **Q4.** State Gauss–Markov, and three things it does not say. *(45s)*
#
# <details><summary>answer</summary>
#
# Under linearity, exogeneity, full rank, homoskedasticity and no
# autocorrelation, OLS is **BLUE** — minimum variance among *linear unbiased*
# estimators.
#
# It does not say: (1) anything about **non-linear** estimators; (2) anything
# about **biased** ones — which is the gap ridge exploits to win on MSE;
# (3) anything requiring **normality** (that is only needed for exact $t$/$F$).
# Also, under heteroskedasticity OLS is still unbiased but no longer efficient —
# GLS is.
# </details>
#
# **Q5.** Individual $t$-stats are all insignificant but the $F$-test is highly
# significant. What is going on? *(40s)*
#
# <details><summary>answer</summary>
#
# **Multicollinearity.** The regressors jointly explain a lot, but they are so
# correlated that no single coefficient is separately identified — each $t$-test
# asks "is $x_j$ needed *given all the others*?", and the answer is no for each
# in turn because the others can substitute. The $F$-test asks whether they
# matter *as a group*, and the answer is yes.
#
# The reverse also happens: all $t$-stats significant, $F$ insignificant, is
# essentially impossible; but individually significant coefficients with the
# "wrong" signs is the classic collinearity signature. Diagnose with VIF
# $=1/(1-R_j^2)$ and $\mathrm{cond}(X'X)$. (Notebook 02 §4, §8.)
# </details>
#
# **Q6.** What does a multiple-regression coefficient *mean*? *(30s)*
#
# <details><summary>answer</summary>
#
# By **Frisch–Waugh–Lovell**: $\hat\beta_j$ is the slope from regressing the
# part of $y$ orthogonal to all other regressors on the part of $x_j$ orthogonal
# to all other regressors. It is a **partial** effect — the effect of the
# *residual* variation in $x_j$.
#
# That is why collinearity destabilises it (little orthogonal variation is
# left) and why "controlling for" a variable and "residualising against" it are
# the same operation. (A1 §6.)
# </details>
#
# **Q7.** Your target is 21-day forward volatility, sampled daily. What is
# wrong with your standard errors, and by roughly how much? *(60s)*
#
# <details><summary>answer</summary>
#
# The targets **overlap**: consecutive observations share 20 of 21 days, so the
# residuals are heavily autocorrelated. Classical SEs assume independence, so
# they are too small and every $t$-stat is inflated.
#
# Order of magnitude: the effective sample size is roughly $n/21$, so SEs are
# understated by about $\sqrt{21}\approx4.6$ in the worst case. Notebook 02 §7
# measures an average inflation of **2.3×** on real data, with one coefficient
# going from $t=-4.9$ to $t=-1.8$ — from "certain" to "noise".
#
# Fix: **Newey–West / HAC** standard errors with lag $L\ge$ the overlap (21),
# using Bartlett weights $w_l = 1-l/(L+1)$ to guarantee a PSD covariance.
# </details>
#
# **Q8.** Explain ridge in one sentence, then explain what it does in the SVD
# basis. *(50s)*
#
# <details><summary>answer</summary>
#
# Ridge adds $\lambda\|\beta\|^2$ to the least-squares objective, giving
# $\hat\beta_\lambda=(X'X+\lambda I)^{-1}X'y$ — always invertible, even when
# $k>n$.
#
# With $X=UDV'$, ridge multiplies the OLS component along the $i$-th principal
# direction by $d_i^2/(d_i^2+\lambda)$. So it **shrinks the low-variance
# directions hardest** — exactly the directions the data does not pin down.
# Effective degrees of freedom $=\sum_i d_i^2/(d_i^2+\lambda)$.
#
# Bayesian reading: it is the posterior mode under a $N(0,\tau^2I)$ prior with
# $\lambda=\sigma^2/\tau^2$. (A1 §7.)
# </details>
#
# **Q9.** Why does lasso give exact zeros and ridge does not? *(45s)*
#
# <details><summary>answer</summary>
#
# Because $|\beta|$ is non-differentiable at 0. The subgradient condition gives
# **soft-thresholding**: $\hat\beta_j = \mathrm{sign}(\rho_j)(|\rho_j|-\lambda)_+$
# where $\rho_j$ is the correlation of $x_j$ with the partial residual. Any
# $|\rho_j|\le\lambda$ maps to exactly zero. Ridge's coordinate solution is
# $\rho_j/(1+\lambda)$ — proportional shrinkage, never reaching zero.
#
# Geometrically: the $L_1$ ball has corners on the axes, so the tangency point
# with the elliptical loss contours often lands on one. (A1 §8.)
# </details>
#
# **Q10.** I add 40 pure-noise features to a regression. What happens to $R^2$
# and to adjusted $R^2$, quantitatively? *(40s)*
#
# <details><summary>answer</summary>
#
# $R^2$ **never decreases** — it rises by roughly $p(1-R^2)/n$ in expectation.
# With $n=18{,}000$, $p=40$, $R^2=0.43$: about $+0.0013$, negligible. With
# $n=200$: about $+0.11$, which is enough to fabricate a finding.
#
# Adjusted $R^2 = 1-(1-R^2)\frac{n-1}{n-k}$ penalises $k$ and can fall — it did,
# in notebook 02 §5. Neither substitutes for out-of-sample $R^2$.
# </details>
#
# **Q11.** How do you compute out-of-sample $R^2$, and what is the trap? *(35s)*
#
# <details><summary>answer</summary>
#
# $R^2_{oos} = 1 - \frac{\sum(y-\hat y)^2}{\sum(y-\bar y_{\text{train}})^2}$ —
# benchmarked against the **training** mean, which is the only mean you could
# have known.
#
# The trap is using $\bar y_{\text{test}}$: that credits you with knowing the
# test period's average level, a mild look-ahead. On notebook 07's data the two
# differ by 0.07 in $R^2$. Also: OOS $R^2$ can be **negative**, which simply
# means you did worse than the constant forecast.
# </details>

# %% [markdown]
# ---
# ## B · Classification and probability
#
# **Q12.** Derive the logistic regression gradient. *(45s)*
#
# <details><summary>answer</summary>
#
# NLL $=\sum_i[\log(1+e^{z_i}) - y_iz_i]$ with $z_i=x_i'\beta$. Since
# $\frac{d}{dz}\log(1+e^z)=\sigma(z)$, the gradient is
# $\sum_i(\sigma(z_i)-y_i)x_i = X'(p-y)$.
#
# Compare OLS: $\frac2nX'(X\beta-y)$. **Same structure** — $X'$ times the
# prediction error. That holds for every GLM with its canonical link, and it is
# worth saying out loud.
#
# Hessian: $X'WX$ with $W=\mathrm{diag}(p_i(1-p_i))\succ0$, so the loss is
# convex — one global optimum.
# </details>
#
# **Q13.** Why log loss and not MSE for classification? Give more than one
# reason. *(60s)*
#
# <details><summary>answer</summary>
#
# Three separate reasons:
#
# 1. **It is the MLE loss** for a Bernoulli target; MSE is the MLE loss for a
#    Gaussian, which a 0/1 variable is not.
# 2. **Gradients don't vanish when you're confidently wrong.** With MSE through
#    a sigmoid, $\partial/\partial z = (\sigma-y)\sigma'$, and $\sigma'\to0$ in
#    the tails: predict 0.999 when $y=0$ and the gradient is $\sim10^{-3}$. With
#    log loss the $\sigma'$ cancels and the gradient is $(\sigma-y)\to1$.
# 3. **Convexity and properness.** Log loss is convex in $\beta$; MSE through a
#    sigmoid is not. Log loss is a *strictly proper scoring rule*, so its unique
#    minimiser is the true probability. Accuracy is **not** proper — which is
#    why you never train on it.
# </details>
#
# **Q14.** Is the test statistic on a logistic coefficient a $t$ or a $z$? Why?
# *(25s)*
#
# <details><summary>answer</summary>
#
# A **$z$**. There is no separately estimated scale parameter $\sigma^2$ — the
# variance is determined by the mean through $p(1-p)$ — so no $\chi^2$ in the
# denominator and no $t$ distribution. Inference is purely asymptotic:
# $\hat\beta \dot\sim N(\beta,(X'WX)^{-1})$ via the Fisher information.
#
# Small but cheap signal of competence to get right.
# </details>
#
# **Q15.** My classifier gets 80% accuracy. Am I happy? *(30s)*
#
# <details><summary>answer</summary>
#
# Unanswerable without the **base rate**. On the credit dataset the majority
# class is 78%, so 80% is a 2-point edge over "always predict no". Ask for:
# base rate, then precision/recall or the confusion matrix, then AUC and PR-AUC.
#
# Remember the trivial baselines: all-negative gets accuracy $\max(p,1-p)$;
# all-positive gets F1 $=2p/(1+p)$ (0.36 at $p=0.22$ — **not zero**); any
# constant forecast gets AUC 0.5 and PR-AUC $=p$.
# </details>
#
# **Q16.** ROC-AUC or PR-AUC? *(40s)*
#
# <details><summary>answer</summary>
#
# ROC uses FPR $=FP/(FP+TN)$; with a huge negative class, thousands of false
# positives barely move it, so ROC-AUC is nearly **invariant to imbalance**.
# Precision uses $FP/(FP+TP)$ and does move.
#
# So: if positives are rare and you care about them (fraud, default, a rare
# signal firing), **PR-AUC**. If you want a measure of pure ranking quality
# comparable across datasets with different base rates, ROC-AUC. Notebook 07 §3
# shows the same model at four base rates: ROC-AUC moves 0.75→0.76 while PR-AUC
# moves 0.51→0.04.
#
# ROC-AUC has a clean interpretation — $P(\text{score}_+>\text{score}_-)$, the
# Mann–Whitney statistic — which PR-AUC lacks.
# </details>
#
# **Q17.** What is calibration, how do you measure it, and when do you care?
# *(50s)*
#
# <details><summary>answer</summary>
#
# Calibrated means: among cases assigned probability $p$, a fraction $p$ are
# actually positive. Measure with a **reliability diagram** (binned predicted vs
# observed), summarised by **ECE** $=\sum_b\frac{n_b}{n}|\bar y_b-\bar p_b|$,
# or via the Brier decomposition $=\text{reliability}-\text{resolution}+\text{uncertainty}$.
#
# You care whenever you **act on the number** — sizing a position, pricing a
# loan, computing expected value. You don't if you only rank.
#
# Key fact: **AUC cannot see calibration.** Any monotone transform of your
# scores leaves AUC and resolution untouched while destroying reliability
# (notebook 07 §4 demonstrates three models with identical AUC and 100× different
# reliability). Fix with Platt scaling (2 parameters) or isotonic regression.
# </details>
#
# **Q18.** How do you handle a 99:1 class imbalance? *(45s)*
#
# <details><summary>answer</summary>
#
# **Preferred: leave the model alone and move the threshold.** Fit on the
# natural distribution to get calibrated probabilities, then choose the
# operating point from a cost matrix: $\tau^*=\frac{C_{FP}}{C_{FP}+C_{FN}}$.
#
# Class weights (`scale_pos_weight`) and resampling (SMOTE, undersampling) both
# work but **destroy calibration** — predicted probabilities become inflated —
# and mostly re-derive the same trade-off less transparently. Notebook 03 §8
# shows weighting leaves AUC unchanged to 3 decimals while making log loss and
# ECE much worse.
#
# The exception: extreme imbalance where the optimiser effectively never sees a
# positive, or a model class that cannot express the needed asymmetry.
# </details>
#
# **Q19.** Softmax is shift-invariant. Give the consequence for
# parameterisation and for implementation. *(35s)*
#
# <details><summary>answer</summary>
#
# $\mathrm{softmax}(z+c\mathbf{1})=\mathrm{softmax}(z)$.
#
# **Parameterisation:** the model is over-complete by one degree of freedom —
# only differences of the $\beta_k$ are identified. Fix by setting $\beta_K=0$
# or by regularising. For $K=2$ this reduces exactly to logistic regression with
# $\beta=\beta_1-\beta_2$.
#
# **Implementation:** subtract $\max_kz_k$ before exponentiating, which is what
# `log_softmax` / `CrossEntropyLoss` do. And pass **logits**, never softmax
# outputs, to `CrossEntropyLoss` — it applies log-softmax internally, so the
# gradient simplifies analytically to $p-y$.
# </details>

# %% [markdown]
# ---
# ## C · Trees and boosting
#
# **Q20.** Walk me through how a decision tree picks a split, and give the cost.
# *(50s)*
#
# <details><summary>answer</summary>
#
# For each node, for each feature: sort the values, then sweep the threshold
# across the $n-1$ gaps, evaluating the weighted child impurity at each. Take
# the best $(j,t)$ over all features. Recurse.
#
# The efficiency trick: as the threshold moves right, one point moves from the
# right child to the left, so **prefix sums** evaluate all $n-1$ candidates in a
# single pass — e.g. $\text{SSE}_L(k)=\sum_{i\le k}y_i^2 - (\sum_{i\le k}y_i)^2/k$.
#
# Cost: $O(np\log n)$ for the sorts plus $O(np)$ per node; a depth-$d$ tree is
# $O(dnp\log n)$. Greedy, because the optimal tree is NP-hard — which is why
# single trees are unstable and ensembles are the real answer.
# </details>
#
# **Q21.** Why Gini or entropy rather than misclassification error? *(40s)*
#
# <details><summary>answer</summary>
#
# Gini and entropy are **strictly concave** in the class proportions, so by
# Jensen any split that changes the proportions strictly reduces weighted child
# impurity — information gain is always positive.
#
# Misclassification error $1-\max_kp_k$ is only **piecewise linear**, so gain is
# exactly zero for many splits that genuinely improve purity without flipping
# the majority class. A1 §13 measures it: over 20,000 random splits, Gini and
# entropy never give zero gain; misclassification error does 33% of the time.
#
# Hence: grow with Gini/entropy, **prune** with error.
# </details>
#
# **Q22.** Bagging vs boosting, in terms of bias and variance. *(45s)*
#
# <details><summary>answer</summary>
#
# **Bagging** fits models in parallel on bootstrap samples and averages, to
# reduce **variance**. Averaging leaves bias unchanged, so you grow the base
# trees **deep** (low bias, high variance). The variance of the average is
# $\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$, so past a few hundred trees more
# trees do nothing and the only way to improve is to **decorrelate** them —
# hence random forests' per-split feature sampling.
#
# **Boosting** fits models sequentially, each correcting the ensemble's current
# errors, to reduce **bias**. So the base trees are **shallow** — the opposite
# choice. It can overfit, so you need shrinkage ($\eta$) and early stopping.
# </details>
#
# **Q23.** Write the XGBoost gain formula and say where each hyperparameter
# appears in it. *(60s)*
#
# <details><summary>answer</summary>
#
# $$\text{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L{+}G_R)^2}{H_L{+}H_R+\lambda}\right]-\gamma$$
#
# with $G=\sum g_i$, $H=\sum h_i$ the sums of first and second derivatives of
# the loss, and leaf weight $w^*=-G/(H+\lambda)$.
#
# * `reg_lambda` ($\lambda$): in the denominators — shrinks leaf values, most in
#   low-$H$ (low-confidence) leaves.
# * `gamma` ($\gamma$): subtracted — a split must earn at least $\gamma$; direct
#   pruning.
# * `min_child_weight`: constrains $H_L,H_R$ — **total Hessian**, not row count.
# * `eta`: shrinkage applied outside, $\hat y \mathrel{+}= \eta f_m$.
#
# Derivation: second-order Taylor expand the loss, group by leaf (each leaf
# becomes an independent 1-D quadratic), solve, and take the improvement from
# splitting. (A1 §14.)
# </details>
#
# **Q24.** `min_child_weight=5` on a logistic objective — how many rows does a
# leaf need? *(40s)*
#
# <details><summary>answer</summary>
#
# For log loss $h_i=p_i(1-p_i)\le\frac14$, so you need **at least 20 rows** —
# and many more once the model is confident, because $h_i\to0$ as $p_i\to0$ or
# 1.
#
# That is what makes it a better regulariser than `min_samples_leaf`: it demands
# a minimum amount of *information*, not of rows, so leaves in regions the model
# already predicts confidently need many more observations before they can be
# split further.
# </details>
#
# **Q25.** Why do gradient-boosted trees beat neural nets on tabular data?
# *(50s)*
#
# <details><summary>answer</summary>
#
# 1. **Matched inductive bias.** Tabular features are heterogeneous with sharp
#    thresholds; axis-aligned splits express that natively, while an MLP must
#    build steps out of smooth activations.
# 2. **Invariance** to feature scaling and any monotone transform — no
#    preprocessing decisions to get wrong.
# 3. **Robustness to irrelevant features**: a split on noise yields no gain and
#    simply never happens; an MLP must learn to zero those weights.
# 4. **Native missing-value handling** (a learned default direction).
# 5. **Engineering cost**: no architecture, no LR schedule, no seed lottery.
#
# Be honest about the size of the effect: notebook 05 measures XGBoost beating a
# tuned MLP by 0.0008 AUC — *smaller than the MLP's own seed-to-seed range of
# 0.0022*. The real argument is cost and reliability, not accuracy.
#
# NNs take over on raw sequences, images, text, very large data, and whenever
# you need representation learning or end-to-end differentiability.
# </details>
#
# **Q26.** When would you *not* use gradient boosting? *(40s)*
#
# <details><summary>answer</summary>
#
# **When you need to extrapolate.** A tree predicts the value of its nearest
# boundary leaf outside the training range — a flat line forever. Notebook 04 §5
# shows a vol model trained on 2011–19 saturating at the highest vol it ever
# saw, and losing badly to ridge on the crisis subset while winning overall. If
# your P&L lives in the tail, that is unacceptable.
#
# Also: when the true relationship is close to linear (notebook 04 §11 — ridge
# beats tuned XGBoost on the vol target, and HAR-RV is still a respected
# benchmark); when you need smooth derivatives (hedging, Greeks); when you need
# an end-to-end differentiable pipeline; and on raw sequences.
#
# Mitigation: model a **transform** the tree can handle — a ratio or a log
# change rather than a level.
# </details>

# %% [markdown]
# ---
# ## D · Neural networks and PyTorch
#
# **Q27.** `view` vs `reshape`. *(25s)*
#
# <details><summary>answer</summary>
#
# `view` returns a view and **requires** the target shape to be expressible with
# the existing strides — it raises on non-contiguous input. `reshape` returns a
# view when it can and silently **copies** when it cannot.
#
# Prefer `reshape` unless you specifically want the error as a guard. After a
# `permute`/`transpose` you usually need `.contiguous()` before `.view()`.
#
# And the rule that prevents real bugs: **reshape only ever splits or merges
# adjacent axes.** For a non-adjacent regrouping — like splitting a model
# dimension into heads and moving the head axis forward — you must reshape *then*
# permute. Doing it in one reshape gives the right shape with the wrong contents
# and no error.
# </details>
#
# **Q28.** Name the most common silent bug in PyTorch training code. *(35s)*
#
# <details><summary>answer</summary>
#
# **Broadcasting a loss.** `y_pred` of shape $(N,1)$ from `nn.Linear(.,1)` minus
# `y_true` of shape $(N,)$ broadcasts to $(N,N)$: your loss becomes the mean of
# $N^2$ pairwise differences, nothing raises, and the model trains to garbage.
#
# Defences, in order: `squeeze(-1)` once at the model output; keep targets
# consistently shaped; and `assert pred.shape == target.shape` before every loss.
#
# Runners-up: forgetting `zero_grad()` (gradients accumulate), forgetting
# `model.eval()` (dropout stays on and BatchNorm keeps updating its running
# statistics *from your validation data* — and your validation number becomes
# random), forgetting `no_grad()` in evaluation (graph retained, OOM), and
# appending `loss` instead of `loss.item()` to a list (keeps every batch's graph
# alive).
# </details>
#
# **Q29.** Derive He initialisation. Why is it different from Xavier? *(45s)*
#
# <details><summary>answer</summary>
#
# For $y=Wx$ with iid $W_{ij}$ of variance $\sigma_w^2$ and fan-in $n_{in}$:
# $\mathrm{Var}(y_i)=n_{in}\sigma_w^2\sigma_x^2$. To preserve activation variance
# through depth you need $n_{in}\sigma_w^2=1$.
#
# **Xavier** uses $\sigma_w^2=2/(n_{in}+n_{out})$ — a compromise between
# preserving forward variance ($1/n_{in}$) and backward variance ($1/n_{out}$),
# assuming a symmetric activation like tanh.
#
# **He** uses $\sigma_w^2=2/n_{in}$: ReLU zeroes half its inputs, halving the
# variance, so you put the factor 2 back.
#
# Say it as: *"He for ReLU, Xavier for tanh, because ReLU throws away half the
# variance."* Follow-up honesty: at depth 6 on tabular data the choice barely
# matters (notebook 05 §3 — the three sane inits land within 0.007 of each
# other); it matters at depth 50+ or without normalisation layers.
# </details>
#
# **Q30.** Adam vs AdamW. *(40s)*
#
# <details><summary>answer</summary>
#
# In Adam, weight decay is implemented by adding $\lambda\theta$ to the
# **gradient**, so it then passes through the $1/\sqrt{\hat v}$ rescaling:
# parameters with large historical gradients receive *less* decay, and the
# effective regularisation strength becomes an accident of the gradient history.
#
# **AdamW decouples it**: $\theta \leftarrow \theta-\eta(\hat m/(\sqrt{\hat v}+\epsilon)+\lambda\theta)$,
# so decay is uniform. Use AdamW whenever you use weight decay — it is the
# default for transformers for exactly this reason.
#
# While you are there: bias correction ($\hat m = m/(1-\beta_1^t)$) exists
# because the EMAs start at 0 and would otherwise badly underestimate the first
# few steps.
# </details>
#
# **Q31.** BatchNorm vs LayerNorm — why do transformers use LayerNorm? *(40s)*
#
# <details><summary>answer</summary>
#
# BatchNorm normalises **per feature across the batch**, so its statistics
# couple the examples in a batch: noisy at small batch size, and train/eval
# computations genuinely differ (running averages at inference). With
# variable-length sequences it is a mess — which timesteps do you pool over?
#
# LayerNorm normalises **per sample across features**: identical in train and
# eval, indifferent to batch size and sequence length. That is the whole answer
# for sequences.
# </details>
#
# **Q32.** A network won't train. What do you check, in order? *(50s)*
#
# <details><summary>answer</summary>
#
# 1. **Can it overfit 100 samples?** If not, the bug is in your code, not your
#    hyperparameters. Twenty seconds, and the single most useful step in deep
#    learning.
# 2. **Loss at initialisation.** For $K$-class cross-entropy it should be
#    $\approx\log K$; for BCE, the base-rate log loss. If it isn't, your output
#    layer or targets are wrong.
# 3. **Learning rate.** Run an LR finder. GD on a quadratic diverges for
#    $\eta > 2/\lambda_{\max}(H)$ — and "loss went to NaN" is almost always that
#    bound violated.
# 4. **Gradient norms** over training: exploding → clip or lower LR; vanishing →
#    check init, activations, normalisation.
# 5. **Dead ReLUs** — the fraction of units that output 0 for every input.
#    Above ~50% you are wasting capacity, usually from too high an LR.
# 6. **Learning curves**: train down + valid up = overfitting; both flat and
#    high = underfitting or a broken LR.
# </details>
#
# **Q33.** What is a buffer in an `nn.Module`, and why does it matter? *(30s)*
#
# <details><summary>answer</summary>
#
# A tensor registered with `register_buffer` — it is **in `state_dict`** and
# **moves with `.to(device)`**, but gets **no gradients** and is not seen by the
# optimiser. Use it for BatchNorm running statistics, positional encodings and
# causal masks.
#
# The bug it prevents: a plain tensor attribute (`self.mask = torch.triu(...)`)
# is neither saved nor moved, so it stays on the CPU and you get a device
# mismatch the first time you call `.cuda()`.
# </details>
#
# **Q34.** Explain mixed precision, and why `GradScaler` exists. *(35s)*
#
# <details><summary>answer</summary>
#
# AMP runs matmuls in fp16/bf16 while keeping fp32 master weights and fp32 loss
# accumulation — roughly 2–3× faster on tensor cores with no accuracy loss
# (notebook 05 §12 measures 42 ms → 14 ms per step).
#
# `GradScaler` exists because **fp16 has a narrow exponent range and small
# gradients underflow to zero**. It multiplies the loss by a large factor before
# `backward()`, then unscales before `step()` (skipping the step if it sees
# inf/NaN). **bf16 has the same exponent range as fp32**, so it needs no scaler
# — prefer it where available.
# </details>
#
# **Q35.** I improved validation AUC from 0.784 to 0.786 by tuning. Have I
# improved the model? *(35s)*
#
# <details><summary>answer</summary>
#
# **Unknown, and probably not.** You have to compare that gap to the noise. For
# the MLP in notebook 05 §12, the seed-to-seed range on this exact task is
# **0.0022 AUC** — larger than the claimed 0.002 improvement. Any claimed gain
# smaller than the seed spread is noise.
#
# Report **mean ± std over seeds**, not a single number. And if you tried many
# configurations, apply a multiple-testing correction (Q47) — the max of $N$
# noisy estimates is biased upward.
# </details>

# %% [markdown]
# ---
# ## E · Sequences and attention
#
# **Q36.** Why do vanilla RNNs fail on long sequences? Be quantitative. *(50s)*
#
# <details><summary>answer</summary>
#
# BPTT makes the gradient a **product of Jacobians**:
# $\frac{\partial h_T}{\partial h_k}=\prod_{t=k+1}^T\mathrm{diag}(\phi'(z_t))W_h$.
# Its magnitude behaves like $(\max|\phi'|\cdot\|W_h\|)^{T-k}$ — geometric in
# distance. If the spectral radius $\rho<1$ it vanishes; if $\rho>1$ it
# explodes.
#
# Notebook 06 §3 measures it: at $\rho=0.9$ the gradient 40 steps back is
# $4\times10^{-3}$ of the gradient at the last step; at $\rho=0.5$ it is
# $4\times10^{-13}$ — numerically zero. Note that even $\rho=1.0$ decays (to
# 0.12), because $\tanh'\le1$ at every step.
#
# The usable band is razor-thin and it **moves during training**. So the fix has
# to be architectural, not a matter of initialisation.
# </details>
#
# **Q37.** Which term in the LSTM fixes that, exactly? *(40s)*
#
# <details><summary>answer</summary>
#
# $c_t=f_t\odot c_{t-1}+i_t\odot g_t$, so $\frac{\partial c_t}{\partial c_{t-1}}=\mathrm{diag}(f_t)$
# and $\frac{\partial c_T}{\partial c_k}=\prod_t\mathrm{diag}(f_t)$.
#
# Three differences from the RNN: it is a product of **elementwise** factors,
# not matrices (no spectral-radius explosion); $f_t\in(0,1)$ is **learned and
# input-dependent**, so the network can hold it near 1 per channel; and with
# $f_t\equiv1$ the path is the exact identity.
#
# This is the same device as a **residual connection** ($\partial(x+f(x))/\partial x = I+f'$)
# and the transformer's residual stream: give the gradient an additive highway.
#
# Free tip: initialise the forget-gate bias to +1. PyTorch doesn't, and
# notebook 06 §5 measures the 60-step gradient ratio improving from $10^{-13}$
# to $10^{-6}$.
# </details>
#
# **Q38.** Write scaled dot-product attention and justify the $\sqrt{d_k}$.
# *(50s)*
#
# <details><summary>answer</summary>
#
# $\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\big(\frac{QK^\top}{\sqrt{d_k}}\big)V$
# — a soft dictionary lookup: compare each query to every key, softmax the
# similarities into weights, take the weighted average of the values.
#
# For $q,k$ with iid unit-variance components, $q\cdot k=\sum_{i}^{d_k}q_ik_i$
# has mean 0 and **variance $d_k$**, so the logits have sd $\sqrt{d_k}$, growing
# with head dimension. Large logits saturate softmax into a hard argmax, and its
# Jacobian $\mathrm{diag}(a)-aa'$ goes to **zero** — no gradient flows at
# initialisation, so the layer never trains. Dividing by $\sqrt{d_k}$ restores
# unit variance for any $d_k$.
#
# A1 §18 measures the Jacobian norm collapsing without the scaling and staying
# flat with it. For components of variance $\sigma^2$ the correct denominator is
# $\sigma^2\sqrt{d_k}$.
# </details>
#
# **Q39.** Why does attention need positional encoding? *(30s)*
#
# <details><summary>answer</summary>
#
# Attention is a weighted average over a **set** — it is permutation-equivariant,
# so it literally cannot tell which timestep came first. Notebook 06 §8 verifies
# it: permuting the input permutes the output exactly, until you add a
# positional encoding.
#
# Sinusoidal encodings use a different wavelength per dimension; the useful
# property is that $PE_{t+\Delta}$ is a **linear** function of $PE_t$, so
# relative position is linearly decodable and it extrapolates beyond training
# lengths. Learned embeddings often do slightly better in-distribution but
# cannot extrapolate past `max_T`. Modern models mostly use RoPE or ALiBi, which
# inject **relative** position directly into the scores.
# </details>
#
# **Q40.** Compare the complexity of self-attention and an RNN, then tell me
# which is faster in practice. *(50s)*
#
# <details><summary>answer</summary>
#
# | | Time | Memory | Sequential steps | Max path length |
# |---|---|---|---|---|
# | RNN/LSTM | $O(Td^2)$ | $O(Td)$ | $O(T)$ | $O(T)$ |
# | Attention | $O(T^2d)$ | $O(T^2)$ scores | $O(1)$ | $O(1)$ |
#
# **In practice, at moderate sizes, the LSTM is faster.** Notebook 06 §9
# measures it: at $T=512$, batch 32, $d=128$, cuDNN's fused LSTM takes 8.9 ms
# forward+backward versus 31.9 ms for a naive einsum attention — and attention
# OOMs at $T=1024$ because the score tensor is 268 MB.
#
# So why did attention win? Not micro-benchmark speed: (1) **$O(1)$ path
# length**, so no gradient decay with distance; (2) it **parallelises over the
# sequence**, so it scales across many GPUs where an LSTM's $T$ sequential steps
# cannot be split; (3) cost scales with $d^2$, so you buy capacity by widening —
# the axis the scaling laws exploit. FlashAttention removes the memory wall by
# tiling and never materialising the scores.
# </details>
#
# **Q41.** What is a KV cache and why does it matter commercially? *(35s)*
#
# <details><summary>answer</summary>
#
# When generating autoregressively, the keys and values for positions
# $1..t{-}1$ never change, so recomputing them for every new token is waste.
# Cache them: each new step costs $O(Td)$ instead of $O(T^2d)$.
#
# Commercially: the cache is $2\times n_{\text{layers}}\times T\times d$ per
# sequence and grows **linearly with context length** — tens of GB for a large
# model at long context. That is why serving cost and memory scale with context
# length, and why MQA/GQA (sharing K/V across heads) exist.
# </details>

# %% [markdown]
# ---
# ## F · Quant evaluation and backtesting
#
# **Q42.** What $R^2$ do you expect predicting tomorrow's stock return? *(25s)*
#
# <details><summary>answer</summary>
#
# **On the order of 0.001–0.01.** Notebook 02 §11 gets $R^2=0.0044$ on a
# 15-feature model, with the strongest single predictor (1-day reversal) at
# correlation $\approx-0.05$.
#
# If a candidate reports $R^2=0.4$ on daily returns, they have a look-ahead bug.
# Knowing the order of magnitude is itself the test. And note that a correlation
# of 0.03, traded across thousands of names with proper risk management, is a
# business — the same number is a "failure" or a "business" depending on
# breadth.
# </details>
#
# **Q43.** Why is `KFold(shuffle=True)` wrong for financial data? Give three
# distinct reasons. *(50s)*
#
# <details><summary>answer</summary>
#
# 1. **Temporal leakage** — you train on 2023 and test on 2015; the model has
#    seen the future.
# 2. **Overlapping targets** — a 21-day forward target at $t$ and at $t{+}3$
#    share 18 days, so a training row's target overlaps a test row's. You are
#    testing on data you trained on.
# 3. **Cross-sectional contamination** — on one date all names move together;
#    put SPY's 2020-03-16 in train and QQQ's in test and the test row is nearly
#    a copy.
#
# Fixes: chronological splits, **purging** (drop training rows whose target
# window overlaps the test block) and an **embargo** of at least the target
# horizon. Notebook 00 §7 measures the damage: random 5-fold gives $R^2=0.469$
# where purged walk-forward gives $0.337$ — 0.13 of pure optimism.
# </details>
#
# **Q44.** Define the information coefficient. What is the trap? *(50s)*
#
# <details><summary>answer</summary>
#
# The correlation between forecast and realised outcome. But there are **three**
# things called IC:
#
# * **Pooled** — one correlation over all (date, asset) rows.
# * **Cross-sectional** — correlate across assets *within* each date, then
#   average. This is the usual meaning and what a market-neutral book harvests.
# * **Time-series** — within each asset across time.
#
# The trap: pooled IC is dominated by the common market factor, which a
# dollar-neutral portfolio cannot trade. Notebook 07 §5 finds a pooled IC of
# **+0.027** and a cross-sectional IC of **−0.007** on the same forecast —
# *opposite signs*. Always report the cross-sectional one, plus **ICIR**
# $=\mathrm{mean}(IC_t)/\mathrm{sd}(IC_t)$ and its $t$-stat $=\mathrm{ICIR}\sqrt{N_{\text{periods}}}$.
#
# Prefer **rank IC** (Spearman): a single outlier return can dominate a Pearson
# IC.
# </details>
#
# **Q45.** Relate the $t$-statistic of a strategy's mean return to its Sharpe
# ratio. *(35s)*
#
# <details><summary>answer</summary>
#
# Regress returns on a constant: $\hat\mu=\bar r$, $\mathrm{SE}=\hat\sigma/\sqrt T$,
# so
#
# $$t=\frac{\bar r}{\hat\sigma/\sqrt T}=\mathrm{SR}_{\text{per period}}\sqrt T=\mathrm{SR}_{\text{ann}}\sqrt{\text{years}}$$
#
# Consequences to quote: reaching $t=2$ needs $(2/\mathrm{SR})^2$ years — **4
# years at Sharpe 1.0, 16 years at Sharpe 0.5**. Conversely a 1-year Sharpe of
# 1.0 has a 95% CI of roughly $[-1.0, +3.0]$: anyone showing you a one-year
# track record is showing you noise.
#
# Standard error: $\mathrm{sd}(\widehat{SR})\approx\sqrt{(1+SR^2/2)/T}$.
# </details>
#
# **Q46.** A signal has a gross Sharpe of 0.5 and an IC $t$-stat of 2.8. Do you
# trade it? *(50s)*
#
# <details><summary>answer</summary>
#
# **Not without the turnover.** Cost scales with turnover; gross alpha does not.
# Notebook 07 §8 measures exactly this signal (1-day reversal): gross Sharpe
# 0.49, IC $t=2.8$, but **1.29× daily turnover** — so it breaks even at 1.57 bps
# and is negative at 2 bps. Meanwhile 12-month momentum has a gross Sharpe of
# only 0.12 but 0.085× turnover, and survives past 10 bps.
#
# A weaker signal beats a stronger one because it trades 15× less. So ask for:
# turnover, the **break-even cost in bps**, net Sharpe at a realistic cost
# (1–5 bps for liquid US equities), capacity/market impact, and Sharpe per unit
# of turnover.
#
# Then ask about drawdown and skew — a Sharpe of 0.8 came with a 34% drawdown
# and years underwater on SPY.
# </details>
#
# **Q47.** I tested 1,000 signals and my best has a Sharpe of 1.1. What do you
# say? *(50s)*
#
# <details><summary>answer</summary>
#
# That you have found **nothing**, and here is the arithmetic. The expected
# maximum Sharpe from $N$ zero-skill trials is
#
# $$SR^*=\sqrt{V}\Big[(1-\gamma)\Phi^{-1}\big(1-\tfrac1N\big)+\gamma\,\Phi^{-1}\big(1-\tfrac{1}{Ne}\big)\Big]$$
#
# with $V$ the variance of Sharpes across trials and $\gamma\approx0.577$. For
# notebook 07's data at $N=1000$ that is $SR^*=1.10$ — exactly the reported
# number. The **deflated Sharpe ratio** is the probability the true Sharpe
# exceeds $SR^*$, and it collapses from 0.97 at $N=1$ to 0.011 at $N=1000$.
#
# For $p$-values: Bonferroni ($\alpha/N$), Holm, or Benjamini–Hochberg for FDR.
#
# The process answer: **decide how many things you will try before you try
# them, and state the number.** Then use combinatorial purged CV to get a
# *distribution* of backtest paths rather than one number.
# </details>
#
# **Q48.** How do you know your features are point-in-time? *(45s)*
#
# <details><summary>answer</summary>
#
# Run a **truncation test**: rebuild every feature using only data up to some
# past date $T$, and compare against the values your full-history pipeline
# produced for dates $\le T$. They must be identical.
#
# Check **two** things, and people usually only check the first: the **values**,
# and the **NaN pattern**. If the full-history run can compute a number where
# the real-time run cannot, that number required the future — and a naive
# `(a-b).abs().max()` silently skips `NaN - NaN` and reports a clean bill of
# health. Notebook 00 §5 catches a centred rolling window *only* via the NaN
# pattern, and a global standardisation *only* via the values.
#
# The three classic leaks: centred windows, normalising with full-sample
# statistics, and survivorship/point-in-time universe issues. Put the assertion
# in CI and in the first cell of any take-home you submit.
# </details>

# %% [markdown]
# ---
# ## G · Live coding
#
# Six tasks of the kind you get in a shared editor. Write your solution in the
# cell **before** running the one below it — each solution cell verifies itself,
# so you can check your own version against it.
#
# ### Task 1 — Rolling z-score, no loops
#
# Given `X` of shape `(T, N)`, compute a 21-day trailing z-score per column
# using only tensor operations. Verify against pandas. *(4 min)*

# %%
import qdata
mk = qdata.load_market()
piv = mk.pivot_table(index="date", columns="ticker", values="ret1").dropna()
X = torch.tensor(piv.to_numpy(), dtype=torch.float64)
print(f"input {tuple(X.shape)} = (T, N)")

# ---- your solution here ----

# ---- reference solution ----
def rolling_z(X, w=21):
    """Trailing z-score. unfold gives (T-w+1, N, w) sliding windows."""
    win = X.unfold(0, w, 1)                       # (T-w+1, N, w)
    mu = win.mean(-1)
    sd = win.std(-1, unbiased=True)
    z = (X[w - 1:] - mu) / sd                     # align to the window's LAST row
    return torch.cat([torch.full((w - 1, X.shape[1]), float("nan"),
                                 dtype=X.dtype), z])

z_mine = rolling_z(X)
z_pd = ((piv - piv.rolling(21).mean()) / piv.rolling(21).std()).to_numpy()
d = np.nanmax(np.abs(z_mine.numpy() - z_pd))
print(f"max |difference| vs pandas: {d:.3e}   -> {'PASS' if d < 1e-10 else 'FAIL'}")
print("Key points the interviewer is looking for: unfold (or as_strided) rather")
print("than a loop; aligning the window to its LAST row, not its first (that is")
print("the look-ahead bug); and ddof matching pandas' default of 1.")

# %% [markdown]
# ### Task 2 — Batched OLS with einsum
#
# For each of the 8 tickers, regress `y_vol_fwd21` on `[1, vol_21, range_5]`.
# Get all 8 coefficient vectors **at once** — build $X$ of shape `(N, T, 3)`
# and $y$ of `(N, T)`, then use `einsum` plus one `linalg.solve`. *(5 min)*

# %%
FEATS = ["vol_21", "range_5"]
tickers = sorted(mk["ticker"].unique())
Ts = mk.groupby("ticker").size().min()
Xb = np.stack([np.c_[np.ones(Ts), mk[mk.ticker == t][FEATS].to_numpy()[:Ts]]
               for t in tickers])                                    # (N, T, 3)
yb = np.stack([mk[mk.ticker == t]["y_vol_fwd21"].to_numpy()[:Ts] for t in tickers])
print(f"X {Xb.shape}, y {yb.shape}")

# ---- your solution here ----

# ---- reference solution ----
XtX = np.einsum("ntk,ntl->nkl", Xb, Xb)          # (N, 3, 3) per-ticker Gram
Xty = np.einsum("ntk,nt->nk", Xb, yb)            # (N, 3)
betas = np.linalg.solve(XtX, Xty)                # batched solve, one call

betas_loop = np.stack([np.linalg.lstsq(Xb[i], yb[i], rcond=None)[0]
                       for i in range(len(tickers))])
print(f"max |difference| vs the loop: {np.abs(betas - betas_loop).max():.3e}")
print(pd.DataFrame(betas, index=tickers,
                   columns=["const"] + FEATS).round(4).to_string())
print("\nNote linalg.solve broadcasts over leading batch dimensions -- one call,")
print("no loop. 'ntk,ntl->nkl' reads: for each ticker n, contract over time t,")
print("leaving a k-by-l matrix.")

# %% [markdown]
# ### Task 3 — Attention in three lines
#
# Implement causal scaled dot-product attention for `q, k, v` of shape
# `(B, H, T, d)` using `einsum`, and check against
# `F.scaled_dot_product_attention`. *(4 min)*

# %%
import torch.nn.functional as F
B, H, T, dk = 2, 4, 16, 8
q, k, v = (torch.randn(B, H, T, dk, dtype=torch.float64) for _ in range(3))

# ---- your solution here ----

# ---- reference solution ----
def causal_attention(q, k, v):
    d = q.shape[-1]
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(d)
    mask = torch.triu(torch.ones(scores.shape[-2], scores.shape[-1],
                                 dtype=torch.bool, device=q.device), diagonal=1)
    attn = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
    return torch.einsum("bhqk,bhkd->bhqd", attn, v), attn

out, A = causal_attention(q, k, v)
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print(f"max |difference| vs the fused kernel: {float((out - ref).abs().max()):.3e}")
print(f"row 0 attends to {int((A[0,0,0] > 1e-12).sum())} key(s), "
      f"row {T-1} to {int((A[0,0,-1] > 1e-12).sum())}")
print("Traps: diagonal=1 (not 0) or you leak the current step's key into a")
print("prediction of itself; -inf before softmax (not 0 after); and softmax")
print("over dim=-1, the KEY axis.")

# %% [markdown]
# ### Task 4 — The confusion matrix and F1, from scratch
#
# No sklearn. Then verify against it. *(4 min)*

# %%
rng = np.random.default_rng(0)
y_true = (rng.random(2000) < 0.2).astype(int)
scores = np.clip(0.15 + 0.5 * y_true + rng.normal(0, 0.3, 2000), 0, 1)

# ---- your solution here ----

# ---- reference solution ----
def prf(y, p, thr=0.5, beta=1.0):
    yh = (p > thr).astype(int)
    tp = int(((y == 1) & (yh == 1)).sum()); fp = int(((y == 0) & (yh == 1)).sum())
    fn = int(((y == 1) & (yh == 0)).sum()); tn = int(((y == 0) & (yh == 0)).sum())
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    Fb = (1 + beta**2) * P * R / max(beta**2 * P + R, 1e-12)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=P, recall=R, f1=Fb,
                accuracy=(tp + tn) / len(y))

def auc_mannwhitney(y, p):
    """AUC = P(score_+ > score_-), via ranks. Handles ties correctly."""
    from scipy.stats import rankdata
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

mine = prf(y_true, scores)
from sklearn import metrics as skm
print(f"{'metric':12s} {'mine':>10s} {'sklearn':>10s}")
for kk, ref_v in [("precision", skm.precision_score(y_true, scores > .5)),
                  ("recall", skm.recall_score(y_true, scores > .5)),
                  ("f1", skm.f1_score(y_true, scores > .5)),
                  ("accuracy", skm.accuracy_score(y_true, scores > .5))]:
    print(f"{kk:12s} {mine[kk]:10.6f} {ref_v:10.6f}")
print(f"{'auc':12s} {auc_mannwhitney(y_true, scores):10.6f} "
      f"{skm.roc_auc_score(y_true, scores):10.6f}")
print(f"\nbaselines: majority accuracy {max(y_true.mean(), 1-y_true.mean()):.4f}, "
      f"all-positive F1 {2*y_true.mean()/(1+y_true.mean()):.4f}")

# %% [markdown]
# ### Task 5 — Purged walk-forward splitter
#
# Write a generator yielding `(train_idx, test_idx)` for an expanding-window
# walk-forward with an embargo of `h` observations after each training cut.
# *(5 min)*

# %%
dates = pd.to_datetime(mk["date"]).to_numpy()

# ---- your solution here ----

# ---- reference solution ----
def walk_forward(dates, n_folds=5, embargo=21, min_train_frac=0.4):
    d = np.asarray(dates)
    uniq = np.sort(np.unique(d))                 # split on DATES, not rows:
    start = int(len(uniq) * min_train_frac)      # all assets on a date move together
    edges = np.linspace(start, len(uniq), n_folds + 1).astype(int)
    for i in range(n_folds):
        tr_end = uniq[edges[i] - 1]
        te_lo = uniq[min(edges[i] - 1 + embargo, len(uniq) - 1)]
        te_hi = uniq[edges[i + 1] - 1]
        tr = np.where(d <= tr_end)[0]
        te = np.where((d >= te_lo) & (d <= te_hi))[0]
        if len(te):
            yield tr, te

print(f"{'fold':>5s} {'n train':>9s} {'n test':>8s}  {'train ends':>11s} "
      f"{'test starts':>12s} {'gap (days)':>11s}")
for i, (tr, te) in enumerate(walk_forward(dates), 1):
    gap = (pd.Timestamp(dates[te].min()) - pd.Timestamp(dates[tr].max())).days
    print(f"{i:5d} {len(tr):9,d} {len(te):8,d}  "
          f"{pd.Timestamp(dates[tr].max()).date()!s:>11s} "
          f"{pd.Timestamp(dates[te].min()).date()!s:>12s} {gap:11d}")
    assert dates[tr].max() < dates[te].min(), "train must precede test"
print("\nThe two things being checked: you split on unique DATES (not row")
print("indices), because all assets on one date are dependent; and there is a")
print("real embargo gap, because the target looks forward.")

# %% [markdown]
# ### Task 6 — Cross-sectional long-short backtest
#
# Given per-(date, asset) predictions and next-period returns, build a
# dollar-neutral unit-gross portfolio, and report gross Sharpe, turnover and
# net Sharpe at 2 bps. *(6 min)*

# %%
d_bt = mk.copy()
d_bt["signal"] = -d_bt["ret1_lag1"]              # 1-day reversal
d_bt = d_bt.dropna(subset=["signal", "y_ret_fwd1"])

# ---- your solution here ----

# ---- reference solution ----
def backtest(df, sig="signal", ret="y_ret_fwd1", cost_bps=2.0):
    d = df.copy()
    r = d.groupby("date")[sig].rank(pct=True)                 # cross-sectional rank
    d["w"] = r.groupby(d["date"]).transform(
        lambda v: (v - v.mean()) / np.abs(v - v.mean()).sum())  # neutral, unit gross
    W = d.pivot_table(index="date", columns="ticker", values="w").fillna(0)
    R = d.pivot_table(index="date", columns="ticker", values=ret).fillna(0)
    gross = (W * R).sum(1)
    turn = W.diff().abs().sum(1); turn.iloc[0] = W.iloc[0].abs().sum()
    net = gross - turn * cost_bps / 1e4
    sr = lambda x: float(x.mean() / x.std() * np.sqrt(252))
    return {"gross Sharpe": sr(gross), "turnover/day": float(turn.mean()),
            "net Sharpe": sr(net),
            "break-even bps": float(gross.mean() / turn.mean() * 1e4),
            "max drawdown": float((lambda e: (e / e.cummax() - 1).min())
                                  ((1 + gross).cumprod()))}

res = backtest(d_bt)
for kk, vv in res.items():
    print(f"  {kk:16s} {vv:+.4f}")
print("\nWhat the interviewer wants to see: weights that sum to 0 (dollar")
print("neutral) with |w| summing to 1 (unit gross); ranks rather than raw")
print("signal values, so one outlier cannot take the whole book; turnover")
print("computed as |w_t - w_{t-1}| summed; and -- above all -- that you")
print("volunteer the break-even cost without being asked.")

# %% [markdown]
# ---
# ## Scoring yourself
#
# | Marked ✗ or ~ in… | Revise |
# |---|---|
# | A (1–11) | [02 · linear regression and statistics](02_linear_regression_and_statistics.ipynb), [A1](A1_derivations.ipynb) §1–9 |
# | B (12–19) | [03 · logistic regression](03_logistic_regression.ipynb), [A1](A1_derivations.ipynb) §10–12 |
# | C (20–26) | [04 · trees and boosting](04_trees_and_boosting.ipynb), [A1](A1_derivations.ipynb) §13–14 |
# | D (27–35) | [01 · tensors](01_tensors_and_einsum.ipynb), [05 · MLP](05_mlp.ipynb), [A1](A1_derivations.ipynb) §15 |
# | E (36–41) | [06 · RNN and attention](06_rnn_and_attention.ipynb), [A1](A1_derivations.ipynb) §16–18 |
# | F (42–48) | [00 · data and splits](00_data_and_splits.ipynb), [07 · evaluation](07_evaluation_and_quant_metrics.ipynb) |
# | G | practise typing them cold, in a plain editor with no autocomplete |
#
# ### Three habits that matter more than any single answer
#
# 1. **State the order of magnitude first.** "Daily return $R^2$? Order
#    $10^{-3}$." Then justify.
# 2. **Finish every answer with the caveat.** "…but that assumes the residuals
#    are independent, which with an overlapping target they are not."
# 3. **Say what would change your mind.** "I'd believe it if it survived
#    purged walk-forward on a held-out period and a 2 bps cost charge."
#
# ---
# **Back to:** [README](README.md)
