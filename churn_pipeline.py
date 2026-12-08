"""Churn model pipeline (ECON 5200 PS5)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

customer_value = 600
discount_cost = 30
save_rate = 0.30
fn_cost, fp_cost = customer_value * save_rate, discount_cost
cost_t = np.linspace(0.01, 0.9, 200)
depths = [0.1, 0.2, 0.3, 0.5]


NUM_COLS = ["subscribed_months", "days_since_login", "support_tickets", "logins_per_week"]
CAT_COLS = ["segment"]

segment_share = {"core": 0.5, "seasonal": 0.2, "budget": 0.3}
segment_risk = {"core": 0.0, "seasonal": 1.0, "budget": 0.5}
segment_shift = {"core": -0.1, "seasonal": 0.0, "budget": -0.5}


def expit(z):
    """Log-odds to a probability."""
    return 1 / (1 + np.exp(-z))

def make_customers(n, seed):
  r = np.random.default_rng(seed)
  segment = r.choice(list(segment_share), size = n, p=list(segment_share.values()))
  subscribed_months = r.integers(1, 61, n)
  days_since_login = r.integers(0, 31, n)
  support_tickets = r.poisson(0.8, n)
  logins_per_week = r.poisson(4, n)
  log_odds = (-1.9 - 0.02 * (subscribed_months - 30) + 0.03 * (days_since_login - 15) + 
              0.4 * (support_tickets - 0.8) - 0.1 * (logins_per_week - 4) + 
              pd.Series(segment).map(segment_risk).to_numpy())
  p_no_discount = expit(log_odds)
  p_discount = expit(log_odds + pd.Series(segment).map(segment_shift).to_numpy())
  u = r.random(n)
  churn_wo_discount = (u < p_no_discount).astype(int)
  churn_w_discount = (u < p_discount).astype(int)
  gets_discount = (r.random(n) < 0.5)
  churn = np.where(gets_discount == 1, churn_w_discount, churn_wo_discount )
  seen_logins_per_week = np.where(r.random(n) < 0.10, np.nan, logins_per_week)
  return pd.DataFrame({"segment": segment, "logins_per_week": seen_logins_per_week, "subscribed_months": subscribed_months,
                       "days_since_login": days_since_login, "support_tickets": support_tickets,
                       "p_no_discount": p_no_discount, "p_discount": p_discount, "effect": p_no_discount - p_discount,
                       "churn_wo_discount": churn_wo_discount,
                       "churn_w_discount": churn_w_discount, "churn": churn, "gets_discount": gets_discount.astype(int)})

def value_at(score, gain, depth, cost):
    """`gain` summed over the top `depth` share ranked by `score`, minus `cost` for each row targeted."""
    top = np.argsort(-score, kind="stable")[:round(depth * len(score))]
    return gain[top].sum() - cost * len(top)


def accuracy_at_half(y_true, y_prob):
    """Share of rows called right when every probability of at least 0.5 is called a 1."""
    return metrics.accuracy_score(y_true, y_prob >= 0.5)


def cost_per_row(y_true, y_prob, t, fn_cost=fn_cost, fp_cost=fp_cost):
    """Average cost per row of flagging every row with a probability of at least t."""
    flag = y_prob >= t
    missed = np.sum(~flag & (y_true == 1))
    false_alarms = np.sum(flag & (y_true == 0))
    return (fn_cost * missed + fp_cost * false_alarms) / len(y_true)


def min_cost(y_true, y_prob):
    """The lowest cost_per_row over the 200 thresholds in cost_t."""
    return min(cost_per_row(y_true, y_prob, t) for t in cost_t)

def calibration_error(y_true, y_prob, n_bins = 10):
  bins = np.minimum(np.floor(y_prob * n_bins).astype(int), n_bins - 1)
  ece = 0
  for b in range(n_bins):
    in_bin = bins == b
    if np.sum(in_bin) == 0:
      continue
    else:
      share_def = (y_true[in_bin]).mean()
      mean_pred = (y_prob[in_bin]).mean()
      gap = abs(share_def - mean_pred)
      weight = in_bin.mean()
      ece = ece + (gap * weight)
  return ece

def metric_interval(y_true, y_prob, metric_fn, boots=1000, seed=42):
    """The metric on all rows, and a 95% percentile bootstrap interval for it."""
    gen = np.random.default_rng(seed)
    n = len(y_true)
    values = []
    for _ in range(boots):
        rows = gen.integers(0, n, n)          # n row positions, drawn with replacement
        values.append(metric_fn(y_true[rows], y_prob[rows]))
    low, high = np.percentile(values, [2.5, 97.5])
    return metric_fn(y_true, y_prob), low, high

METRICS = {"accuracy": accuracy_at_half, "ROC AUC": metrics.roc_auc_score,
           "AP": metrics.average_precision_score, "min cost": min_cost,
           "brier_score": metrics.brier_score_loss, "calibration error": calibration_error}




def build_pipeline(model: BaseEstimator | None = None, num_cols: list[str]=NUM_COLS, cat_cols: list[str]=CAT_COLS) -> Pipeline:
    """Return an unfited pipeline: median imputationand scaling for the numeric columns, 
    and one-hot encoding for the categorical ones, then the model.
    with no model given, it defaults to logistic regression with C = 1.0. 
    The column lists default to the churn data's columns."""
    if model is None:
      model = LogisticRegression(max_iter=1000, C=1.0)
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
    ])
    return Pipeline([("prep", prep), ("model", model)])


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series | np.ndarray) -> pd.DataFrame:
    """Return the fitted model's metric metric set on X and Y, calibration included.
    
    One row per metric, accuracy at a 0.5 threshold, ROC AUC, average precision, min. cost per customer,
    Brier Score and calibration error, each with 95% percentile bootstrap interval from 1,000 resamples.
    For min cost, Brier Score, and calibration error, lower values mean a better model
    (less money lost, smaller squared error, probabilities closer to true rates).
    For accuracy, ROC AUC, and average precision, a higher value is a better model (more customers ranked or classified correctly)"""
    y_prob = model.predict_proba(X)[:, 1]
    y_true = np.asarray(y)
    metric_rows = []
    for metric, fn in METRICS.items():
      value, low, high = metric_interval(y_true, y_prob, fn)
      metric_rows.append({"metric": metric, "value": value, "low": low, "high": high})
    metric_rows.append({"metric": "mean predicted", "value": y_prob.mean(), "low": np.nan, "high": np.nan})
    metric_rows.append({"metric": "true churn rate", "value": y_true.mean(), "low": np.nan, "high": np.nan})
    metric_df = pd.DataFrame(metric_rows)
    return metric_df



    


def targeting_value(model: Pipeline, X: pd.DataFrame, y: pd.Series | np.ndarray, cost: float, depth: float, save_rate: float) -> float:
    """Return the expected retained revenue from targeting the top `depth` share,
    when the discount keeps a `save_rate` share of the targeted customers who would churn.
    Each targeted customer who churns is worth customer_value * save_rate. It is assumed that the discount will keep churners who are targeted.
    Every targeted customer costs 'cost', regardless of if they would have churned. The result is retained revenue minus spend.
    customer_value comes from the module constant ($600)"""
    assert (depth > 0) & (depth <= 1), "depth must be entered as a decimal above 0 and less than or equal to 1."
    assert (save_rate > 0) & (save_rate <= 1), "save_rate must be entered as a decimal above 0 and less than or equal to 1."
    y_prob = model.predict_proba(X)[:, 1]
    y_true = np.asarray(y)
    gain = customer_value * save_rate * y_true
    return value_at(y_prob, gain, depth, cost)

def check_prep_fitted_on(model: Pipeline, X_train: pd.DataFrame) -> None:
    """Raise if the model's preprocessing learned anything from rows outside X_train.

    Refits a fresh copy of every step but the model on X_train alone, then compares how
    that copy and the fitted one transform X_train. Any median, mean, scale or category
    list learned elsewhere changes the transformed rows. Returns None when they match.
    """
    refit = clone(model[:-1]).fit(X_train)
    assert np.allclose(refit.transform(X_train), model[:-1].transform(X_train)), \
        "Leakage: the preprocessing learned from rows outside X_train"


    

if __name__ == "__main__": # end to end, with an assertion that fails if preprocessing leaks across the split
  customers = make_customers(8_000, seed=42)
  cus_train, cus_test = train_test_split(customers, test_size=0.3, stratify=customers["churn"], random_state=0)
  X_train, y_train = cus_train[NUM_COLS + CAT_COLS], cus_train["churn"]
  X_test, y_test = cus_test[NUM_COLS + CAT_COLS], cus_test["churn"]
  model = build_pipeline().fit(X_train, y_train)
  check_prep_fitted_on(model, X_train)
  print("Leak check passed, no leakage detected.")
  print(evaluate(model, X_test, y_test).to_string(index=False, float_format="{:.4f}".format))
  for depth in depths:
    print(targeting_value(model, X_test, y_test, discount_cost, depth, save_rate))
