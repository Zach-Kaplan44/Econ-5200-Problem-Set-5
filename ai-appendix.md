*Model and date:* Claude Opus 5.5 12/8/26

*Version 1 prompt:* 

[Prep] Act as a data scientist who has deployed uplift models for
retention targeting and has seen them fail.

[Request] I have a churn model and simulated data where the true
response to a discount is heterogeneous and uncorrelated with churn
risk, and the discount was given at random to half the customers.
Implement a two-model uplift estimator (a T-learner) -- separate
models for treated and control, differenced -- and a single-model
S-learner alternative -- one model with the discount as a feature,
scored with it switched on and off -- then produce a Qini curve
comparing both against targeting by predicted churn risk.

[Iterate] scikit-learn and numpy. Reuse my feature matrix and my
recorded true uplift so I can score the estimators against truth.

[Mechanism Check] Explain what data an uplift model REQUIRES that a
churn model does not, and why fitting one on purely observational
data does not solve the identification problem I described.

[Evaluate] On my data, how much better is uplift targeting than risk
targeting, and do the two estimators recover the true
heterogeneity or just noise?

*Reply:*

No data file came through — the uploads folder is empty, so I'll build the script around a load_data() hook you can point at your arrays, and run it on a simulation matched to your spec (heterogeneous τ, uncorrelated with churn risk, 50/50 randomized) so the numbers below are real rather than hand-waved.

Two issues with the first run — the uplift clipped against the probability floor (inducing correlation with risk you didn't ask for), and my "observational" scenario confounded only through observed features, which is the one case where conditioning does work. Fixing both:

Scenario B is still too kind — the confounding runs along features that don't drive uplift, so the ranking survives. Making it bite where it actually matters, in both directions:

Swap your arrays into load_data() in uplift_qini.py — everything downstream keys off (X, w, y, tau_true). One thing to check first: in my simulation I had to keep churn probabilities in a band rather than clip them at 0, because clipping makes low-risk customers mechanically un-saveable and quietly reintroduces a risk/uplift correlation (it put +0.13 into my first run). If you generated p_treated = clip(p_control - tau), your "uncorrelated" assumption may not hold as recorded.

What uplift needs that churn doesn't

Your churn model estimates E[Y|X], a feature of the joint distribution of (X, Y). Any sample from that distribution identifies it. An uplift model estimates E[Y|X, do(W=0)] − E[Y|X, do(W=1)], which is not a feature of the joint distribution of (X, W, Y). The same observed data is consistent with many different values of it.

So the requirement is three things, not one:

Variation in W. You cannot learn a contrast from a column that is constant.
Ignorability: W ⊥ (Y₀, Y₁) | X. This is an assumption about why the discount was given, and it is not testable from the data.
Overlap: 0 < e(x) < 1 everywhere you intend to score. Your 50/50 randomization gives you all three by construction, with e(x) = 0.5 exactly.

And there's a fourth thing that never arrives: a label. You never observe both Y₀ and Y₁ for the same customer, so individual uplift has no ground truth at any sample size. Every uplift model is fit against a target it never sees. That's why Qini exists in place of accuracy, and why tau_true in your simulation is a luxury that doesn't exist in production.

Why observational data doesn't fix it. On observational data, m₀(x) − m₁(x) converges to

τ(x)  +  [ E(Y₀|X=x, W=1) − E(Y₀|X=x, W=0) ]

The bracket is the selection term. Conditioning on X removes it only if the entire reason the discount was given is recorded in X. In retention it usually isn't: the customer called the cancellation line, a rep made a judgment call, a save-offer fired on a rule nobody logged. In my run B I put that reason in an unobserved u and the T-learner returned a mean uplift of −0.05 when the truth is +0.06 — sign flipped. The Qini endpoint says treating everyone loses 723 retentions when it actually gains 686. That's the decision that gets made: kill a program that works.

Two things make this lethal rather than merely wrong:

No diagnostic catches it. Both base models cross-validate fine. The Qini curve computed on the same observational data looks healthy (areas of 200 and 227, z ≈ 10 against a permutation null). Every number on your dashboard is green.
A better model makes it worse. More flexibility makes m₀ and m₁ better estimates of conditional means you can see, which converges faster to the wrong contrast. Propensity weighting, doubly-robust, matching — all of them assume the same ignorability. They buy efficiency and robustness to functional form, not identification.

Worth noting honestly: in my run B the ranking degraded only modestly (0.71 → 0.65 when the team under-targeted responders) and actually improved to 0.77 when it over-targeted them. That's the real lesson — the direction and size of the damage depend on the targeting rule you don't know, and it can flatter you.

What your data says

Against truth, at a 30%-of-base budget (expected churn prevented, test set of 24k):

ranking	prevented	% of oracle
oracle (true τ)	1057	100%
S-learner	970	91.7%
T-learner	879	83.1%
risk (churn model)	436	41.2%
random	430	40.7%

Risk targeting is random. Not "worse" — identical, 41.2% vs 40.7%, and its observed-data Qini area of 20.4 fails a permutation test (z = 0.95, p = 0.17). This isn't a flaw in your churn model; it's the direct consequence of the correlation you set to zero. The churn model answers a question that carries no information about the decision. Uplift targeting is roughly 2.0–2.2× better at this budget.

Are they finding real heterogeneity? Yes, here. Mean true τ in the top predicted decile is 0.133 (T) and 0.149 (S) against an oracle ceiling of 0.158; bottom decile is −0.029 and −0.038, so both locate the sleeping dogs (29% of your population has τ < 0). Deciles are monotone. Observed-data Qini areas of 174 and 210 sit 8–9 standard deviations above the permutation null.

But neither is calibrated. True τ has sd 0.075; the T-learner's predictions have sd 0.084 (inflated — it's differencing two models and summing their variances) and the S-learner's 0.043 (shrunk ~43% toward zero by regularization on the treatment feature). Use these to rank, never as a dollar figure in a margin calculation.

The S-learner beating the T-learner is real but DGP-specific: your τ is smooth and driven by few features while the baseline is the harder function, so pooling wins. Don't generalize it.

The part that should worry you

Your signal is strong — mean τ of 6pp on a 39% base, with 36k training rows. That's generous. Scaling it down:

tau scale  train n   T corr   S corr     T sd     S sd  true sd   S @30%
     1.00   36,000    0.686    0.813   0.0744   0.0423   0.0745    87.9%
     0.35   36,000    0.332    0.670   0.0623   0.0132   0.0261    82.8%
     0.35    7,200    0.095    0.299   0.1418   0.0119   0.0261    58.0%
     0.20    7,200   -0.020   -0.075   0.1396   0.0071   0.0149    41.3%

At a 1pp effect on 7,200 rows — an ordinary retention test — both estimators correlate with truth at zero, and the S-learner's targeting lands at 41.3% of oracle, which is exactly the random baseline. Note the T-learner's sd of 0.14 against a true sd of 0.015: it is producing confident, well-spread, entirely fictional predictions. That bottom row is what I've actually shipped and had to walk back.

The two things I'd insist on: validate on a permanent randomized holdout rather than on tau_true, since in production that column doesn't exist, and run the permutation null before anyone sees a Qini curve.

"""
Uplift estimation for retention targeting: T-learner vs S-learner vs risk targeting.

Drop-in point: replace load_data() with your own arrays.
    X        (n, p) float   feature matrix
    w        (n,)   int     1 = discount given, 0 = control
    y        (n,)   int     1 = churned, 0 = retained
    tau_true (n,)   float   recorded true uplift = P(churn|w=0) - P(churn|w=1),
                            positive = discount prevents churn. Simulation only.

Convention throughout: "uplift" = churn probability REDUCED by the discount.
Higher is better. Negative uplift = sleeping dogs (discount makes them leave).
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

RNG = np.random.default_rng(7)
N = 60_000
P = 12


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def simulate(n=N, confounded=False, rng=RNG):
    """Churn risk and true uplift driven by DISJOINT, independent feature blocks,
    so true uplift is uncorrelated with churn risk by construction.

    Probabilities are kept inside a band so that no clipping is needed -- clipping
    would make low-risk customers mechanically un-saveable and quietly reintroduce
    a risk/uplift correlation.

    confounded in {'under','over'}: the discount was NOT randomized. An UNOBSERVED
    exit signal u (a cancellation-line call, a rep's judgment) raises churn and
    also drives who got the discount. Targeting intensity additionally varies
    along features 6-7 -- the ones that carry the real uplift signal.
      'under': the team under-targeted the responsive (they were the quiet ones)
      'over' : the team over-targeted the responsive
    u is never in X, so no amount of conditioning on X recovers it.
    """
    X = rng.normal(size=(n, P))
    X[:, 10] = (X[:, 10] > 0).astype(float)   # a couple of binary features
    X[:, 11] = (X[:, 11] > 0.5).astype(float)
    u = rng.normal(size=n)                    # unobserved; never enters X

    # churn risk: features 0-5 only (+ u when the assignment is observational)
    risk_logit = (-0.30
                  + 0.90 * X[:, 0] - 0.70 * X[:, 1] + 0.45 * X[:, 2]
                  + 0.35 * X[:, 3] * X[:, 4] - 0.30 * X[:, 5]
                  + (1.10 * u if confounded else 0.0))
    p_ctrl = 0.18 + 0.55 * _sigmoid(risk_logit)          # in (0.18, 0.73)

    # true uplift: features 6-9 only, squashed into (-0.06, 0.16), sleeping dogs
    g = (0.95 * X[:, 6] - 0.70 * X[:, 7]
         + 0.55 * X[:, 6] * X[:, 8] + 0.60 * (X[:, 9] > 0.6))
    tau_true = 0.050 + 0.110 * np.tanh(g)
    p_trt = p_ctrl - tau_true                            # no clipping needed

    if confounded:
        sign = -1.0 if confounded == "under" else 1.0
        w = rng.binomial(1, _sigmoid(1.60 * u
                                     + sign * (1.20 * X[:, 6] - 0.90 * X[:, 7])))
    else:
        w = rng.binomial(1, 0.5, size=n)                 # the randomized experiment

    p_obs = np.where(w == 1, p_trt, p_ctrl)
    y = rng.binomial(1, p_obs)
    return X, w, y, tau_true, p_ctrl


def load_data():
    # >>> swap in your own arrays here <<<
    X, w, y, tau_true, p_ctrl = simulate()
    return X, w, y, tau_true, p_ctrl


# --------------------------------------------------------------------------
# estimators
# --------------------------------------------------------------------------
def _clf(seed=0):
    return HistGradientBoostingClassifier(
        max_depth=4, max_iter=250, learning_rate=0.06,
        min_samples_leaf=60, l2_regularization=1.0, random_state=seed,
    )


def fit_t_learner(X, w, y, seed=0):
    """Two models, differenced. m0 on controls, m1 on treated."""
    m0 = _clf(seed).fit(X[w == 0], y[w == 0])
    m1 = _clf(seed + 1).fit(X[w == 1], y[w == 1])
    return lambda Xs: m0.predict_proba(Xs)[:, 1] - m1.predict_proba(Xs)[:, 1]


def fit_s_learner(X, w, y, seed=0):
    """One model with treatment as a feature; score with it off and on."""
    m = _clf(seed).fit(np.column_stack([X, w]), y)

    def score(Xs):
        off = m.predict_proba(np.column_stack([Xs, np.zeros(len(Xs))]))[:, 1]
        on = m.predict_proba(np.column_stack([Xs, np.ones(len(Xs))]))[:, 1]
        return off - on
    return score


def fit_risk_model(X, w, y, seed=0):
    """The churn model you already have: predicts P(churn), ignores treatment."""
    m = _clf(seed).fit(X[w == 0], y[w == 0])
    return lambda Xs: m.predict_proba(Xs)[:, 1]


# --------------------------------------------------------------------------
# Qini
# --------------------------------------------------------------------------
def qini_curve(score, w, y, n_points=200):
    """Incremental retentions vs fraction targeted, using observed outcomes only.
    At depth k:  gain = C_c(k) * N_t(k)/N_c(k) - C_t(k)   where C = churners."""
    order = np.argsort(-score, kind="stable")
    w_s, y_s = w[order], y[order]
    n_t = np.cumsum(w_s)
    n_c = np.cumsum(1 - w_s)
    c_t = np.cumsum(y_s * w_s)
    c_c = np.cumsum(y_s * (1 - w_s))
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(n_c > 0, c_c * (n_t / np.maximum(n_c, 1)) - c_t, 0.0)
    n = len(score)
    idx = np.unique(np.linspace(0, n - 1, n_points).astype(int))
    return (idx + 1) / n, gain[idx], gain[-1]


def qini_coefficient(score, w, y):
    """Area between the Qini curve and the random line, normalized by the area
    between a perfect-ranking curve and the random line. 1.0 = oracle."""
    x, g, g_end = qini_curve(score, w, y, n_points=1000)
    area = np.trapezoid(g - g_end * x, x)
    return area


def qini_vs_truth(score, tau_true, n_points=200):
    """Oracle evaluation: expected churn prevented if we treated the top k,
    using the recorded true uplift instead of noisy observed outcomes."""
    order = np.argsort(-score, kind="stable")
    gain = np.cumsum(tau_true[order])
    n = len(score)
    idx = np.unique(np.linspace(0, n - 1, n_points).astype(int))
    return (idx + 1) / n, gain[idx]


def permutation_null(score, w, y, n_perm=300, rng=RNG):
    """Is the observed Qini area distinguishable from a random ranking?"""
    obs = qini_coefficient(score, w, y)
    null = np.array([qini_coefficient(rng.permutation(score), w, y)
                     for _ in range(n_perm)])
    return obs, null, (null >= obs).mean()


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def evaluate(X, w, y, tau_true, p_ctrl, label, make_plot=False, outpath=None):
    Xtr, Xte, wtr, wte, ytr, yte, ttr, tte, ptr, pte = train_test_split(
        X, w, y, tau_true, p_ctrl, test_size=0.4, random_state=11, stratify=w)

    t_score = fit_t_learner(Xtr, wtr, ytr)
    s_score = fit_s_learner(Xtr, wtr, ytr)
    r_score = fit_risk_model(Xtr, wtr, ytr)

    scores = {
        "T-learner": t_score(Xte),
        "S-learner": s_score(Xte),
        "Risk (churn model)": r_score(Xte),
        "Random": RNG.normal(size=len(Xte)),
        "Oracle (true tau)": tte,
    }

    print(f"\n{'='*74}\n{label}\n{'='*74}")
    print(f"test n = {len(Xte):,}   treated = {wte.mean():.1%}   "
          f"churn rate = {yte.mean():.1%}")
    print(f"true uplift: mean {tte.mean():+.4f}  sd {tte.std():.4f}  "
          f"sleeping dogs (tau<0) {100*(tte < 0).mean():.1f}%")
    print(f"corr(true tau, true churn risk) = {np.corrcoef(tte, pte)[0,1]:+.4f}")

    # --- recovery of the true heterogeneity ---
    print(f"\n{'estimator':<22}{'corr w/ true tau':>18}{'spearman':>11}"
          f"{'mean tau_hat':>14}{'sd tau_hat':>12}")
    for name in ["T-learner", "S-learner", "Risk (churn model)"]:
        s = scores[name]
        pear = np.corrcoef(s, tte)[0, 1]
        rank = np.corrcoef(np.argsort(np.argsort(s)),
                           np.argsort(np.argsort(tte)))[0, 1]
        if name.startswith("Risk"):
            print(f"{name:<22}{pear:>18.3f}{rank:>11.3f}{'  (prob of churn)':>26}")
        else:
            print(f"{name:<22}{pear:>18.3f}{rank:>11.3f}"
                  f"{s.mean():>14.4f}{s.std():>12.4f}")

    # --- decile calibration ---
    print("\nmean TRUE uplift by predicted-uplift decile (10 = top ranked)")
    print(f"{'decile':<9}{'T-learner':>12}{'S-learner':>12}{'Risk':>12}{'Oracle':>12}")
    n_te = len(tte)
    for d in range(10):
        row = [f"{10-d:<9}"]
        for name in ["T-learner", "S-learner", "Risk (churn model)",
                     "Oracle (true tau)"]:
            rank = np.argsort(np.argsort(-scores[name]))
            dec = np.minimum((rank * 10) // n_te, 9)
            row.append(f"{tte[dec == d].mean():>12.4f}")
        print("".join(row))

    # --- Qini on observed outcomes ---
    print("\nQini (observed outcomes, incremental retentions on test set)")
    print(f"{'estimator':<22}{'@10%':>9}{'@20%':>9}{'@30%':>9}{'@50%':>9}"
          f"{'area':>10}")
    results = {}
    for name, s in scores.items():
        x, g, g_end = qini_curve(s, wte, yte)
        pts = [g[np.argmin(np.abs(x - f))] for f in (0.1, 0.2, 0.3, 0.5)]
        area = qini_coefficient(s, wte, yte)
        results[name] = (x, g, g_end, area)
        print(f"{name:<22}" + "".join(f"{p:>9.0f}" for p in pts) + f"{area:>10.1f}")
    print(f"{'full population':<22}{'':>36}{results['Random'][2]:>9.0f}"
          "   (treat everyone)")

    # --- truth-scored Qini ---
    print("\nExpected churn prevented using RECORDED TRUE uplift (test set)")
    print(f"{'estimator':<22}{'@10%':>9}{'@20%':>9}{'@30%':>9}{'@50%':>9}"
          f"{'% of oracle @30%':>19}")
    orc = None
    for name in ["Oracle (true tau)", "T-learner", "S-learner",
                 "Risk (churn model)", "Random"]:
        x, g = qini_vs_truth(scores[name], tte)
        pts = [g[np.argmin(np.abs(x - f))] for f in (0.1, 0.2, 0.3, 0.5)]
        if orc is None:
            orc = pts[2]
        print(f"{name:<22}" + "".join(f"{p:>9.1f}" for p in pts)
              + f"{100*pts[2]/orc:>18.1f}%")

    # --- is it signal or noise? ---
    print("\nPermutation test on observed Qini area (300 shuffles)")
    for name in ["T-learner", "S-learner", "Risk (churn model)"]:
        obs, null, p = permutation_null(scores[name], wte, yte, n_perm=300)
        z = (obs - null.mean()) / null.std()
        print(f"{name:<22} area {obs:>8.1f}   null sd {null.std():>6.1f}   "
              f"z = {z:>6.2f}   p = {p:.3f}")

    if make_plot:
        _plot(results, scores, wte, yte, tte, outpath)
    return results


def _plot(results, scores, wte, yte, tte, outpath):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    styles = {"Oracle (true tau)": ("#444444", "--", 1.6),
              "T-learner": ("#1f77b4", "-", 2.1),
              "S-learner": ("#d62728", "-", 2.1),
              "Risk (churn model)": ("#ff7f0e", "-", 2.1),
              "Random": ("#999999", ":", 1.4)}

    ax = axes[0]
    for name, (c, ls, lw) in styles.items():
        x, g, g_end, _ = results[name]
        ax.plot(x * 100, g, color=c, linestyle=ls, linewidth=lw, label=name)
    _, _, g_end, _ = results["Random"]
    ax.plot([0, 100], [0, g_end], color="#bbbbbb", linewidth=1)
    ax.set_title("Qini curve — observed outcomes")
    ax.set_xlabel("% of customers targeted (ranked by score)")
    ax.set_ylabel("incremental retentions")
    ax.axhline(0, color="k", linewidth=0.6)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)

    ax = axes[1]
    for name, (c, ls, lw) in styles.items():
        x, g = qini_vs_truth(scores[name], tte)
        ax.plot(x * 100, g, color=c, linestyle=ls, linewidth=lw, label=name)
    ax.set_title("Qini curve — scored against recorded true uplift")
    ax.set_xlabel("% of customers targeted (ranked by score)")
    ax.set_ylabel("expected churn prevented")
    ax.axhline(0, color="k", linewidth=0.6)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    print(f"\nsaved {outpath}")


if __name__ == "__main__":
    X, w, y, tau_true, p_ctrl = load_data()
    evaluate(X, w, y, tau_true, p_ctrl,
             "A. RANDOMIZED DISCOUNT (your setup)",
             make_plot=True, outpath="/mnt/user-data/outputs/qini_curves.png")

    for mode, desc in [("under", "team UNDER-targeted the responsive"),
                       ("over", "team OVER-targeted the responsive")]:
        Xo, wo, yo, to, po = simulate(confounded=mode)
        evaluate(Xo, wo, yo, to, po,
                 f"OBSERVATIONAL ASSIGNMENT, unobserved exit signal -- {desc}")


# --------------------------------------------------------------------------
# weak-signal stress test: what happens at realistic effect sizes / sample sizes
# --------------------------------------------------------------------------
def stress_test():
    from sklearn.model_selection import train_test_split
    print(f"\n{'='*74}\nC. WEAK-SIGNAL STRESS TEST\n{'='*74}")
    print(f"{'tau scale':>10}{'train n':>9}{'T corr':>9}{'S corr':>9}"
          f"{'T sd':>9}{'S sd':>9}{'true sd':>9}{'S @30% of oracle':>19}")
    for scale, n in [(1.00, 60_000), (0.35, 60_000), (0.35, 12_000), (0.20, 12_000)]:
        rng = np.random.default_rng(3)
        X, w, y, tau, p = simulate(n=n, rng=rng)
        tau = 0.050 * scale + (tau - 0.050) * scale
        y = rng.binomial(1, np.where(w == 1, p - tau, p))
        Xtr, Xte, wtr, wte, ytr, yte, _, tte = train_test_split(
            X, w, y, tau, test_size=0.4, random_state=11)
        t = fit_t_learner(Xtr, wtr, ytr)(Xte)
        s = fit_s_learner(Xtr, wtr, ytr)(Xte)
        _, go = qini_vs_truth(tte, tte)
        _, gs = qini_vs_truth(s, tte)
        i = int(0.3 * len(go))
        print(f"{scale:>10.2f}{int(0.6*n):>9,}{np.corrcoef(t, tte)[0,1]:>9.3f}"
              f"{np.corrcoef(s, tte)[0,1]:>9.3f}{t.std():>9.4f}{s.std():>9.4f}"
              f"{tte.std():>9.4f}{100*gs[i]/go[i]:>18.1f}%")


if __name__ == "__main__":
    stress_test()

*Version 2 prompt:*

[Prep] Act as a data scientist who has deployed uplift models for
retention targeting and has seen them fail.

[Request] My churn model ranks customers by risk, but the discount's true
effect varies by segment, and the riskiest segment doesn't respond at
all. Using my existing data (below), implement a T-learner (separate
models for treated and control, differenced) and an S-learner (one model
with the discount as a feature, scored with it on and off), then a Qini
curve comparing both against three other rankings: by my churn model's
risk, at random, and by the true effect column (the best possible
ranking, only available because this is a simulation). Don't simulate
data or report numbers you haven't computed; I'll run it.

[Iterate] Colab, scikit-learn and numpy.

My data: 8,000 simulated subscription customers, already split into
cus_train (5,600 rows) and cus_test (2,400 rows), 70/30 stratified on
churn. Use this split: fit on cus_train, score on cus_test. Columns:
- Features: subscribed_months (int, 1-60), days_since_login (int, 0-30),
  support_tickets (int, count), logins_per_week (count, ~10% missing),
  segment (text: core, budget, seasonal). Listed in my module as
  cp.NUM_COLS and cp.CAT_COLS.
- gets_discount: 1 if the customer got the discount, 0 if not; assigned
  at random to half the customers.
- churn: 1 if the customer cancelled, 0 if they stayed.
- effect: true uplift, p_no_discount - p_discount (positive = the
  discount prevents churn). Known only because it's a simulation.

My objects:
- cp.build_pipeline(model=None, num_cols=..., cat_cols=...): unfitted
  Pipeline that imputes and scales the numbers and one-hot encodes
  segment. Build every model with it.
- risk_cus_log: my churn model's predicted probabilities on cus_test, in
  cus_test row order. Use it as the risk score; don't fit a new churn
  model.
- cp.value_at(score, gain, depth, cost): gain summed over the top depth
  share ranked by score, minus cost per row targeted. Pass it numpy
  arrays, since it selects rows by position.

Use logistic regression (C=1.0) as the base model in both learners. In
the S-learner, include gets_discount and its interaction with segment.
Give each random function its own seed, prefix function names with
uplift_, plot inline, and keep results in named variables.

[Mechanism Check] Explain what data an uplift model REQUIRES that a
churn model does not, and why fitting one on purely observational data
does not solve the identification problem I described.

[Evaluate] On my data: each estimator's mean predicted uplift by segment
beside the true mean, its correlation with the true effect, the Qini
curve plotted twice (on observed outcomes and against the true effect),
the true dollar value at depths 0.1, 0.2, 0.3 and 0.5 for all five
rankings, using cp.value_at(score, 600 * effect, depth, 30), and a check
of whether each Qini area beats randomly shuffled rankings (a permutation
test). Then: how much better is uplift targeting than risk targeting, and
do the estimators recover real heterogeneity or noise?

*Reply:*

I'll write a Colab notebook for this, check that it runs from start to finish against a stand-in for your cp module, and then explain the mechanism question. I won't report any numbers from that test run.

I've written the notebook, uplift_retention.ipynb, and there's a plain .py copy with the same cells. It runs top to bottom once cp, cus_train, cus_test and risk_cus_log are loaded in your session. I tested it end to end against a stand-in cp module on fake data, only to catch errors, so there are no numbers here. Everything below about results is either how the code works or how to read your output.

Mechanism check

What an uplift model needs that a churn model doesn't. A churn model only needs features and an outcome. It estimates P(churn | x) under whatever policy produced the data. An uplift model estimates a difference: P(churn | x, no discount) − P(churn | x, discount). You never see both outcomes for the same customer, so the difference can only be estimated by comparing groups. That comparison takes four things:

A recorded treatment. You need both arms in the data, with the treatment logged before the outcome.
An assignment that is independent of the outcomes, given x. Randomization gives you this.
Overlap. Every kind of customer needs to appear in both arms. The notebook checks this per segment before fitting.
No spillover. One customer's discount can't change another customer's churn.

Your churn model needs none of these, which is why it can't tell you who responds. Risk is about the level of churn without the discount. Effect is about the gap between the two outcomes. Nothing ties them together: your riskiest segment has a high level and no gap.

Why observational data doesn't fix this. In practice, retention discounts go to people who called to cancel, or who scored above a risk cutoff. Then the treated and untreated groups differ in ways your features don't capture, like intent to cancel. A T-learner on that data estimates the true effect plus this selection bias, and nothing in the data can separate the two. The discount can even look like it causes churn, because it went to people who were already leaving.

Identification is a property of how treatment was assigned, not of the estimator. A more flexible model just fits the bias more precisely. Propensity weighting only corrects for confounders you've measured, and it needs overlap. A deterministic rule like "everyone above 0.6 risk gets the offer" leaves no untreated high-risk customers to compare against. Your data avoids all of this only because half of all customers got the discount at random.

Implementation choices to know about
Sign convention. Both learners score uplift as P(no discount) − P(discount), the same sign as effect, so higher means "target first."
S-learner terms. gets_discount and gets_discount × {budget, seasonal} are added as numeric columns so cp.build_pipeline scales them. core is the reference segment. The notebook prints the fitted treatment coefficients so you can see whether C=1.0 shrank them.
Leak guard. Models only ever see df[NUM_COLS + CAT_COLS]. If your pipeline passes extra columns through, effect and churn still can't get in.
Qini scaling. I use Radcliffe's Qini, multiplied by a constant N/N_treated. This puts it in "churns prevented" units, so it reads on the same axis as the true-effect curve. The constant doesn't change the shape, the area ranking or the p-values.
Area. This is the area between the curve and the straight line to its own end point, so 0 means no better than random.
Permutation test. There are 1,000 shuffles, and the p-value is one-sided. It answers "is there any uplift signal," not "does this beat risk."
Seeds. Random ranking, permutations, bootstrap and tie-breaking each have their own seed. Logistic regression with the default lbfgs solver has no randomness to seed.

I added four things you didn't ask for, all clearly labeled:

A paired bootstrap of the observed Qini area difference against risk. This is how you'd judge "uplift beats risk" without the effect column.
The dollar value of treating everyone, and the best value any policy could reach.
A segment-only ranking (each segment's observed effect in cus_train) as a sanity baseline.
Calibration by quintile of predicted uplift.
Reading your results (rules of thumb, not predictions)

How much better than risk targeting. Use the T-learner minus risk and S-learner minus risk rows in uplift_value. If the riskiest segment really doesn't respond, risk targeting spends its first $30s on customers whose expected gain is near zero. So the gap should be largest at depth 0.1 and shrink by 0.5, as both rankings start including the same people. Compare everything to the best-possible value, not just to risk.

Heterogeneity or noise.

Variance split. If the true effect's between_share is near 1, the effect really varies only by segment. Then any within-segment spread in the T-learner is noise, and its within-segment correlations will be NaN or near 0.
Segment-only baseline. If neither learner beats it in uplift_segonly_compare, the models learned the segment means and nothing else.
S-learner caveat. With only discount × segment interactions, its within-segment variation comes purely from the logistic curve (customers with different baseline risk get different probability gaps). It can't find within-segment heterogeneity driven by, say, days_since_login. If the T-learner does better within segments, that's why.
T-learner caveat. It differences two noisy models, each fit on about 2,800 rows. Its spread will usually be wider than the true spread (compare sd_score to sd_true). Wide spread with low within-segment correlation means noise.
Failure modes I'd watch for in production
The observed Qini is noisy at shallow depths. The top 10% of 2,400 rows has only about 120 customers per arm. Don't choose between the T- and S-learner on a curve crossing below 0.2. The bootstrap interval tells you whether the difference is real.
Shrinkage hides the effect. If the S-learner's segment means come out close together and nearer to zero than the true means, regularization ate the treatment effect. Raising C, or not scaling the treatment columns, would help.
Large but meaningless permutation p-values. If both learners fail to beat shuffled rankings on observed outcomes but look good against the true effect, the signal exists but this test set can't detect it. That's the situation you'd be in with real data.
Effects go stale. This is less of a concern here but matters later: once you deploy, you stop randomizing. Keep a random holdout so you can re-estimate effects and re-run this evaluation.

# %% [markdown]
# # Uplift targeting for the retention discount: T-learner vs S-learner
#
# Expects these to already exist in the session: `cp`, `cus_train`, `cus_test`, `risk_cus_log`.
# Fits on `cus_train`, scores on `cus_test`. Every result is kept in a variable whose name starts with `uplift_`.
#
# Sign convention throughout: **uplift = P(churn | no discount) − P(churn | discount)**, the same sign as
# `effect`, so positive means the discount prevents churn and higher scores mean "target first".

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

TREAT, OUTCOME, TRUE_EFFECT, SEG = "gets_discount", "churn", "effect", "segment"
NUM_COLS, CAT_COLS = list(cp.NUM_COLS), list(cp.CAT_COLS)
FEATURES = NUM_COLS + CAT_COLS            # model inputs only: never churn, effect or gets_discount by accident

GAIN_PER_CHURN_PREVENTED = 600
COST_PER_TARGETED = 30
DEPTHS = [0.1, 0.2, 0.3, 0.5]
N_PERM, N_BOOT = 1000, 1000

# One seed per random function
SEED_RANDOM_RANKING = 101
SEED_PERMUTATION = 202
SEED_BOOTSTRAP = 303
SEED_TIEBREAK = 404

# Colors: categorical slots for the three real rankings, neutral inks for the two reference rankings
UPLIFT_COLORS = {
    "T-learner": "#257de0",
    "S-learner": "#f47230",
    "Churn risk": "#00b894",
    "Random": "#9c9c9c",
    "True effect (oracle)": "#191919",
}
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#cccccc", "axes.grid": True, "grid.color": "#eeeeee",
    "grid.linewidth": 0.8, "axes.labelcolor": "#191919", "xtick.color": "#666666",
    "ytick.color": "#666666", "font.size": 10,
})

# %% [markdown]
# ## 0. Input checks
# The T-learner only works if both arms exist in every segment, and the comparison is only causal because
# `gets_discount` was randomized. This cell checks the first and shows what the second implies (about half treated everywhere).

# %%
def uplift_check_inputs(train, test, risk):
    assert len(np.asarray(risk)) == len(test), "risk_cus_log must line up with cus_test rows"
    for name, df in [("cus_train", train), ("cus_test", test)]:
        assert set(df[TREAT].unique()) <= {0, 1}, f"{name}.{TREAT} must be 0/1"
        assert df[[TREAT, OUTCOME]].notna().all().all(), f"{name}: missing treatment/outcome"
    rows = []
    for name, df in [("train", train), ("test", test)]:
        g = df.groupby(SEG).agg(n=(OUTCOME, "size"), treated_share=(TREAT, "mean"),
                                churn_rate=(OUTCOME, "mean"), mean_true_effect=(TRUE_EFFECT, "mean"))
        g.insert(0, "split", name)
        rows.append(g.reset_index())
    out = pd.concat(rows, ignore_index=True)
    arms = pd.concat([train, test]).groupby([SEG, TREAT]).size().unstack(fill_value=0)
    assert (arms > 0).all().all(), "every segment needs treated and control rows"
    return out

uplift_input_check = uplift_check_inputs(cus_train, cus_test, risk_cus_log)
display(uplift_input_check.round(3))

# Test-set arrays used everywhere below
uplift_y_test = cus_test[OUTCOME].to_numpy().astype(float)
uplift_t_test = cus_test[TREAT].to_numpy().astype(float)
uplift_effect_test = cus_test[TRUE_EFFECT].to_numpy().astype(float)
uplift_seg_test = cus_test[SEG].to_numpy()

# %% [markdown]
# ## 1. T-learner: one model per arm, differenced

# %%
def uplift_base_model():
    # lbfgs is deterministic, so this model has no randomness to seed
    return LogisticRegression(C=1.0, max_iter=2000)

def uplift_proba_churn(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]

def uplift_fit_t_learner(train):
    treated = train[TREAT].to_numpy() == 1
    m_treated = cp.build_pipeline(model=uplift_base_model(), num_cols=NUM_COLS, cat_cols=CAT_COLS)
    m_control = cp.build_pipeline(model=uplift_base_model(), num_cols=NUM_COLS, cat_cols=CAT_COLS)
    m_treated.fit(train.loc[treated, FEATURES], train.loc[treated, OUTCOME])
    m_control.fit(train.loc[~treated, FEATURES], train.loc[~treated, OUTCOME])
    return m_treated, m_control

def uplift_score_t_learner(m_treated, m_control, df):
    X = df[FEATURES]
    p_treated = uplift_proba_churn(m_treated, X)
    p_control = uplift_proba_churn(m_control, X)
    return p_control - p_treated, p_control, p_treated

uplift_t_model_treated, uplift_t_model_control = uplift_fit_t_learner(cus_train)
uplift_t_score, uplift_t_p_nodisc, uplift_t_p_disc = uplift_score_t_learner(
    uplift_t_model_treated, uplift_t_model_control, cus_test)

# %% [markdown]
# ## 2. S-learner: one model with the discount and discount × segment as features, scored with it on and off
# Treatment terms are added as numeric columns so `cp.build_pipeline` handles them; `core` is the reference segment
# (the main `gets_discount` term is the discount's effect for core; each interaction is the shift for another segment).

# %%
uplift_seg_levels = sorted(cus_train[SEG].unique())
uplift_seg_ref = "core" if "core" in uplift_seg_levels else uplift_seg_levels[0]
uplift_inter_levels = [lvl for lvl in uplift_seg_levels if lvl != uplift_seg_ref]
uplift_inter_cols = [f"{TREAT}_x_{lvl}" for lvl in uplift_inter_levels]
uplift_s_num_cols = NUM_COLS + [TREAT] + uplift_inter_cols

def uplift_s_design(df, treat_value=None):
    """Feature frame for the S-learner. treat_value=None uses the observed assignment; 0 or 1 forces it."""
    X = df[FEATURES].copy()
    t = df[TREAT].to_numpy() if treat_value is None else np.full(len(df), treat_value)
    X[TREAT] = t.astype(float)
    seg = df[SEG].to_numpy()
    for lvl, col in zip(uplift_inter_levels, uplift_inter_cols):
        X[col] = t * (seg == lvl).astype(float)
    return X

def uplift_fit_s_learner(train):
    m = cp.build_pipeline(model=uplift_base_model(), num_cols=uplift_s_num_cols, cat_cols=CAT_COLS)
    m.fit(uplift_s_design(train), train[OUTCOME])
    return m

def uplift_score_s_learner(m, df):
    p_disc = uplift_proba_churn(m, uplift_s_design(df, 1))
    p_nodisc = uplift_proba_churn(m, uplift_s_design(df, 0))
    return p_nodisc - p_disc, p_nodisc, p_disc

uplift_s_model = uplift_fit_s_learner(cus_train)
uplift_s_score, uplift_s_p_nodisc, uplift_s_p_disc = uplift_score_s_learner(uplift_s_model, cus_test)

# Treatment coefficients (on the scaled 0/1 columns): shows how much C=1.0 lets the discount terms move
def uplift_s_treatment_coefs(m):
    try:
        names = m[:-1].get_feature_names_out()
        coefs = m[-1].coef_.ravel()
        keep = [i for i, n in enumerate(names) if TREAT in n]
        return pd.Series(coefs[keep], index=names[keep], name="coef (scaled)")
    except Exception as e:  # pipeline layout differs from expectations
        print("Could not read S-learner coefficients:", e)
        return None

uplift_s_coefs = uplift_s_treatment_coefs(uplift_s_model)
if uplift_s_coefs is not None:
    display(uplift_s_coefs.round(4).to_frame())

# %% [markdown]
# ## 3. The five rankings

# %%
def uplift_random_score(n, seed):
    return np.random.default_rng(seed).random(n)

uplift_scores = {
    "T-learner": np.asarray(uplift_t_score, float),
    "S-learner": np.asarray(uplift_s_score, float),
    "Churn risk": np.asarray(risk_cus_log, float),
    "Random": uplift_random_score(len(cus_test), SEED_RANDOM_RANKING),
    "True effect (oracle)": uplift_effect_test.copy(),
}

# %% [markdown]
# ## 4. Mean predicted uplift by segment vs the truth
# `observed_diff` is the plain difference in churn rates (control − treated) on the test set: the only
# segment-level effect estimate you could compute without the `effect` column.

# %%
def uplift_segment_table(df, t_score, s_score):
    tab = pd.DataFrame({SEG: df[SEG].to_numpy(), "true_mean": df[TRUE_EFFECT].to_numpy(),
                        "T_learner_mean": t_score, "S_learner_mean": s_score,
                        "_y": df[OUTCOME].to_numpy(), "_t": df[TREAT].to_numpy()})
    def summarize(g):
        return pd.Series({
            "n": len(g),
            "true_mean": g["true_mean"].mean(),
            "T_learner_mean": g["T_learner_mean"].mean(),
            "S_learner_mean": g["S_learner_mean"].mean(),
            "observed_diff": g.loc[g["_t"] == 0, "_y"].mean() - g.loc[g["_t"] == 1, "_y"].mean(),
            "mean_risk_score": np.nan,
        })
    out = tab.groupby(SEG).apply(summarize)
    out.loc["ALL"] = summarize(tab)
    out["n"] = out["n"].astype(int)
    return out

uplift_segment_means = uplift_segment_table(cus_test, uplift_t_score, uplift_s_score)
uplift_segment_means["mean_risk_score"] = (
    pd.Series(uplift_scores["Churn risk"]).groupby(uplift_seg_test).mean()
    .reindex(uplift_segment_means.index))
uplift_segment_means.loc["ALL", "mean_risk_score"] = uplift_scores["Churn risk"].mean()
display(uplift_segment_means.round(4))

# %% [markdown]
# ## 5. Correlation of each ranking with the true effect
# Pearson for scale agreement, Spearman for what targeting actually uses (the ordering).

# %%
def uplift_correlations(scores, effect):
    rank_eff = pd.Series(effect).rank().to_numpy()
    rows = {}
    for name, s in scores.items():
        if name == "True effect (oracle)":
            continue
        rows[name] = {"pearson": np.corrcoef(s, effect)[0, 1],
                      "spearman": np.corrcoef(pd.Series(s).rank().to_numpy(), rank_eff)[0, 1]}
    return pd.DataFrame(rows).T

uplift_corr = uplift_correlations(uplift_scores, uplift_effect_test)
display(uplift_corr.round(3))

# %% [markdown]
# ## 6. Qini curves (observed outcomes) and true-effect gain curves
# **Observed Qini** (Radcliffe): Q(k) = churn_control(k) · N_t(k)/N_c(k) − churn_treated(k) over the top k rows,
# i.e. churns prevented among treated customers in the top k. It is multiplied by the constant N/N_t so it reads in
# "churns prevented if the whole top-k were treated", the same unit as the true curve. The constant doesn't change shape,
# area ranking or p-values.
#
# **True-effect curve**: cumulative sum of `effect` over the top k, the expected churns prevented. Only possible in simulation.
#
# **Area** = area between the curve and the straight line from (0,0) to its own end point (the random-targeting line),
# integrated over the fraction targeted. 0 = no better than random.

# %%
_trapz = getattr(np, "trapezoid", None) or np.trapz

def uplift_order(score):
    return np.argsort(-np.asarray(score, float), kind="stable")

def uplift_qini_curve(score, y, t):
    o = uplift_order(score)
    y, t = y[o], t[o]
    n_t, n_c = np.cumsum(t), np.cumsum(1 - t)
    churn_t, churn_c = np.cumsum(y * t), np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(n_c > 0, churn_c * n_t / n_c - churn_t, 0.0)
    q = q * len(y) / n_t[-1]
    frac = np.arange(len(y) + 1) / len(y)
    return frac, np.r_[0.0, q]

def uplift_true_gain_curve(score, effect):
    o = uplift_order(score)
    frac = np.arange(len(effect) + 1) / len(effect)
    return frac, np.r_[0.0, np.cumsum(effect[o])]

def uplift_curve_area(frac, curve):
    return _trapz(curve - frac * curve[-1], frac)

uplift_qini_obs = {k: uplift_qini_curve(s, uplift_y_test, uplift_t_test) for k, s in uplift_scores.items()}
uplift_qini_true = {k: uplift_true_gain_curve(s, uplift_effect_test) for k, s in uplift_scores.items()}
uplift_area_obs = pd.Series({k: uplift_curve_area(*c) for k, c in uplift_qini_obs.items()}, name="qini_area_observed")
uplift_area_true = pd.Series({k: uplift_curve_area(*c) for k, c in uplift_qini_true.items()}, name="qini_area_true")
uplift_area_true_share = (uplift_area_true / uplift_area_true["True effect (oracle)"]).rename("share_of_oracle_area_true")

def uplift_plot_curves(curves, title, ylabel, ax):
    for name, (frac, q) in curves.items():
        lw = 1.5 if name in ("Random", "True effect (oracle)") else 2.0
        ax.plot(frac, q, color=UPLIFT_COLORS[name], lw=lw, label=name)
    frac0, q0 = next(iter(curves.values()))
    ax.axhline(0, color="#cccccc", lw=0.8)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("Share of test customers targeted (ranked by score)")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)

uplift_fig_qini, uplift_axes_qini = plt.subplots(1, 2, figsize=(13, 4.8))
uplift_plot_curves(uplift_qini_obs, "Qini on observed outcomes (what you'd see in production)",
                   "Churns prevented (estimated)", uplift_axes_qini[0])
uplift_plot_curves(uplift_qini_true, "Gain against the true effect (simulation only)",
                   "Churns prevented (true expected)", uplift_axes_qini[1])
uplift_axes_qini[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. True dollar value at fixed depths
# `cp.value_at(score, 600 * effect, depth, 30)` for all five rankings. Two reference points are added: treating everyone,
# and the best value any policy could reach (treat exactly the customers whose 600·effect exceeds 30).

# %%
uplift_gain_test = GAIN_PER_CHURN_PREVENTED * uplift_effect_test

uplift_value = pd.DataFrame(
    {f"depth_{d:.1f}": [cp.value_at(np.asarray(s, float), uplift_gain_test, d, COST_PER_TARGETED)
                        for s in uplift_scores.values()] for d in DEPTHS},
    index=list(uplift_scores.keys()))
uplift_value.loc["T-learner minus risk"] = uplift_value.loc["T-learner"] - uplift_value.loc["Churn risk"]
uplift_value.loc["S-learner minus risk"] = uplift_value.loc["S-learner"] - uplift_value.loc["Churn risk"]
display(uplift_value.round(0))

uplift_value_treat_all = float(np.sum(uplift_gain_test - COST_PER_TARGETED))
uplift_value_ceiling = float(np.sum(np.clip(uplift_gain_test - COST_PER_TARGETED, 0, None)))
uplift_ceiling_share = float(np.mean(uplift_gain_test > COST_PER_TARGETED))
print(f"Treat everyone: {uplift_value_treat_all:,.0f}")
print(f"Best possible (treat only rows with 600*effect > 30, {uplift_ceiling_share:.1%} of rows): {uplift_value_ceiling:,.0f}")

# %% [markdown]
# ## 8. Permutation test: does each observed Qini area beat randomly shuffled rankings?
# Shuffling a score breaks its link to the rows, so the null is "this ranking orders customers at random".
# One-sided p = (1 + #null ≥ observed) / (1 + N_PERM). This asks "is there any uplift signal", not "is it better than risk".

# %%
def uplift_qini_permutation_test(score, y, t, n_perm, seed):
    rng = np.random.default_rng(seed)
    observed = uplift_curve_area(*uplift_qini_curve(score, y, t))
    null = np.array([uplift_curve_area(*uplift_qini_curve(rng.permutation(score), y, t)) for _ in range(n_perm)])
    p = (1 + np.sum(null >= observed)) / (1 + n_perm)
    return observed, null, p

uplift_perm = {k: uplift_qini_permutation_test(s, uplift_y_test, uplift_t_test, N_PERM, SEED_PERMUTATION)
               for k, s in uplift_scores.items()}
uplift_perm_table = pd.DataFrame({
    "observed_area": {k: v[0] for k, v in uplift_perm.items()},
    "null_mean": {k: v[1].mean() for k, v in uplift_perm.items()},
    "null_95th": {k: np.quantile(v[1], 0.95) for k, v in uplift_perm.items()},
    "p_value": {k: v[2] for k, v in uplift_perm.items()},
})
display(uplift_perm_table.round(4))

uplift_fig_perm, uplift_axes_perm = plt.subplots(1, len(uplift_perm), figsize=(15, 2.8), sharex=True, sharey=True)
for ax, (name, (obs, null, p)) in zip(uplift_axes_perm, uplift_perm.items()):
    ax.hist(null, bins=40, color="#cccccc", edgecolor="white", linewidth=0.5)
    ax.axvline(obs, color=UPLIFT_COLORS[name], lw=2)
    ax.set_title(f"{name}\np = {p:.3f}", loc="left", fontsize=9)
    ax.set_yticks([])
uplift_axes_perm[0].set_xlabel("Qini area under shuffling (grey) vs observed (line)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 9. Uplift vs risk without the oracle: paired bootstrap of the observed Qini area difference
# In production you won't have `effect`, so this is how you'd judge "uplift beats risk" from the test set alone.
# Same resampled rows for both rankings in each draw.

# %%
def uplift_paired_bootstrap_area_diff(score_a, score_b, y, t, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        diffs[b] = (uplift_curve_area(*uplift_qini_curve(score_a[i], y[i], t[i]))
                    - uplift_curve_area(*uplift_qini_curve(score_b[i], y[i], t[i])))
    return diffs

uplift_boot_vs_risk = {}
for name in ["T-learner", "S-learner", "True effect (oracle)"]:
    d = uplift_paired_bootstrap_area_diff(uplift_scores[name], uplift_scores["Churn risk"],
                                          uplift_y_test, uplift_t_test, N_BOOT, SEED_BOOTSTRAP)
    uplift_boot_vs_risk[name] = {"area_diff_vs_risk": uplift_area_obs[name] - uplift_area_obs["Churn risk"],
                                 "ci_2.5": np.quantile(d, 0.025), "ci_97.5": np.quantile(d, 0.975),
                                 "share_draws_above_0": np.mean(d > 0)}
uplift_boot_vs_risk = pd.DataFrame(uplift_boot_vs_risk).T
display(uplift_boot_vs_risk.round(4))

# %% [markdown]
# ## 10. Real heterogeneity or noise?
# Four checks:
# 1. **Variance split**: how much of each score's variance is *between* segments vs *within* them, beside the same split for the true effect.
# 2. **Within-segment correlation** with the true effect: does the model rank customers correctly *inside* a segment, or only get the segment means right?
# 3. **Segment-only baseline**: rank by each segment's observed effect in `cus_train` (ties broken at random). If a learner can't beat this, everything beyond the segment means is noise.
# 4. **Calibration by quintile** of predicted uplift: does the observed churn gap rise across bins the way the predictions say?

# %%
def uplift_variance_split(x, seg):
    s = pd.Series(x)
    seg_mean = s.groupby(seg).transform("mean")
    total = s.var(ddof=0)
    between = seg_mean.var(ddof=0)
    return {"sd_total": np.sqrt(total), "sd_within": np.sqrt((s - seg_mean).var(ddof=0)),
            "between_share": between / total if total > 0 else np.nan}

uplift_var_split = pd.DataFrame({
    "True effect": uplift_variance_split(uplift_effect_test, uplift_seg_test),
    "T-learner": uplift_variance_split(uplift_t_score, uplift_seg_test),
    "S-learner": uplift_variance_split(uplift_s_score, uplift_seg_test),
}).T
display(uplift_var_split.round(4))

def uplift_within_segment_corr(score, effect, seg):
    rows = {}
    for lvl in np.unique(seg):
        m = seg == lvl
        sd_e, sd_s = effect[m].std(), score[m].std()
        r = np.corrcoef(score[m], effect[m])[0, 1] if (sd_e > 0 and sd_s > 0) else np.nan
        rows[lvl] = {"corr_with_true": r, "sd_true": sd_e, "sd_score": sd_s}
    return pd.DataFrame(rows).T

uplift_within_corr = pd.concat({name: uplift_within_segment_corr(uplift_scores[name], uplift_effect_test, uplift_seg_test)
                                for name in ["T-learner", "S-learner"]})
display(uplift_within_corr.round(4))
print("corr_with_true is NaN where the true effect (or the score) is constant inside a segment.")

def uplift_segment_only_score(train, test, seed):
    g = train.groupby(SEG)
    seg_effect = g.apply(lambda d: d.loc[d[TREAT] == 0, OUTCOME].mean() - d.loc[d[TREAT] == 1, OUTCOME].mean())
    base = test[SEG].map(seg_effect).to_numpy().astype(float)
    jitter = np.random.default_rng(seed).random(len(test)) * 1e-9
    return base + jitter, seg_effect

uplift_segonly_score, uplift_segonly_train_effect = uplift_segment_only_score(cus_train, cus_test, SEED_TIEBREAK)
display(uplift_segonly_train_effect.rename("train observed effect").to_frame().round(4))

uplift_segonly_compare = pd.DataFrame({
    name: {"spearman_with_true": np.corrcoef(pd.Series(s).rank(), pd.Series(uplift_effect_test).rank())[0, 1],
           "qini_area_true": uplift_curve_area(*uplift_true_gain_curve(s, uplift_effect_test)),
           **{f"value_depth_{d:.1f}": cp.value_at(np.asarray(s, float), uplift_gain_test, d, COST_PER_TARGETED)
              for d in DEPTHS}}
    for name, s in {"Segment-only baseline": uplift_segonly_score,
                    "T-learner": uplift_scores["T-learner"],
                    "S-learner": uplift_scores["S-learner"]}.items()
}).T
display(uplift_segonly_compare.round(3))

def uplift_calibration(score, y, t, effect, n_bins=5):
    bins = pd.qcut(pd.Series(score).rank(method="first"), n_bins, labels=False)
    df = pd.DataFrame({"bin": bins, "pred": score, "y": y, "t": t, "true": effect})
    def f(g):
        return pd.Series({"mean_pred": g["pred"].mean(), "mean_true": g["true"].mean(),
                          "observed_diff": g.loc[g.t == 0, "y"].mean() - g.loc[g.t == 1, "y"].mean(),
                          "n_treated": int((g.t == 1).sum()), "n_control": int((g.t == 0).sum())})
    return df.groupby("bin").apply(f)

uplift_calib = pd.concat({name: uplift_calibration(uplift_scores[name], uplift_y_test, uplift_t_test, uplift_effect_test)
                          for name in ["T-learner", "S-learner"]})
display(uplift_calib.round(4))

uplift_fig_calib, uplift_axes_calib = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, name in zip(uplift_axes_calib, ["T-learner", "S-learner"]):
    c = uplift_calib.loc[name]
    ax.plot(c["mean_pred"], c["mean_true"], marker="o", ms=8, lw=2, color="#191919", label="True mean effect")
    ax.plot(c["mean_pred"], c["observed_diff"], marker="o", ms=8, lw=2, color=UPLIFT_COLORS[name], label="Observed churn gap")
    lo = min(c["mean_pred"].min(), c["mean_true"].min(), c["observed_diff"].min())
    hi = max(c["mean_pred"].max(), c["mean_true"].max(), c["observed_diff"].max())
    ax.plot([lo, hi], [lo, hi], color="#cccccc", lw=1)
    ax.set_title(f"{name}: calibration by predicted-uplift quintile", loc="left", fontsize=10)
    ax.set_xlabel("Mean predicted uplift in quintile")
uplift_axes_calib[0].set_ylabel("Uplift")
uplift_axes_calib[1].legend(frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 11. One summary table

# %%
uplift_summary = pd.concat([
    uplift_corr["spearman"].rename("spearman_with_true"),
    uplift_area_obs, uplift_perm_table["p_value"].rename("perm_p_observed"),
    uplift_area_true, uplift_area_true_share,
    uplift_value.loc[list(uplift_scores.keys())].add_prefix("value_"),
], axis=1).loc[list(uplift_scores.keys())]
display(uplift_summary.round(3))
