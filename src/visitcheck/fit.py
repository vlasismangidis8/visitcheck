"""Models: a quick one to run the check with, and training on the gap.

quick_predictions  out-of-season predictions from a gradient-boosted model,
                   for anyone who has records and inputs but no model yet
                   (needs scikit-learn)
interval_objective an XGBoost objective that trains on the bracket instead
                   of the recorded date (needs xgboost and scipy)
fit_interval       train it; predict_interval to use it

The interval objective is the probability that a normal distribution
around the prediction falls inside the bracket, written in days. A narrow
bracket pins the prediction down; a wide one hardly constrains it; a record
with one end counts as "before" or "after" that day. Records with one end
should be given a floor first (see brackets.apply_floor).
"""
import numpy as np

FLOOR = 1e-4
EPS = 1e-12


def quick_predictions(table, features, target, season, model=None):
    """Predict each season from a model trained on the other seasons."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    X = table[features].to_numpy(float)
    y = table[target].to_numpy(float)
    s = table[season].to_numpy()
    pred = np.full(len(table), np.nan)
    for k in np.unique(s):
        te = s == k
        if te.all() or (~te).sum() < 20:
            continue
        m = model() if model is not None else HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, random_state=0)
        m.fit(X[~te], y[~te])
        pred[te] = m.predict(X[te])
    return pred


def interval_objective(lo, hi, scale):
    """Gradient and curvature of the interval likelihood, times scale^2."""
    from scipy.stats import norm
    lo = np.where(np.isnan(np.asarray(lo, float)), -np.inf, lo)
    hi = np.where(np.isnan(np.asarray(hi, float)), np.inf, hi)

    def obj(mu, dtrain):
        a, b = (lo - mu) / scale, (hi - mu) / scale
        p = np.clip(norm.cdf(b) - norm.cdf(a), EPS, None)
        fa, fb = norm.pdf(a), norm.pdf(b)
        r = (fb - fa) / p
        afa = np.where(np.isfinite(a), a, 0.0) * fa
        bfb = np.where(np.isfinite(b), b, 0.0) * fb
        return scale * r, np.clip((bfb - afa) / p + r ** 2, FLOOR, None)
    return obj


def fit_interval(X, lo, hi, params=None, rounds=400, scale=None):
    """Train gradient-boosted trees on brackets. Returns (model, offset)."""
    import xgboost as xgb
    lo = np.where(np.isnan(np.asarray(lo, float)), -np.inf, lo)
    hi = np.where(np.isnan(np.asarray(hi, float)), np.inf, hi)
    two = np.isfinite(lo) & np.isfinite(hi)
    if not two.any():
        raise ValueError('no record has both ends: give one-sided records a floor')
    mids = (lo[two] + hi[two]) / 2.0
    base = float(np.median(mids))
    scale = float(np.std(mids)) if scale is None else float(scale)
    p = dict(tree_method='hist', max_depth=6, eta=0.02, subsample=0.8,
             colsample_bytree=0.8, min_child_weight=5, seed=0)
    p.update(params or {})
    p.pop('objective', None)
    p['disable_default_eval_metric'] = 1
    d = xgb.DMatrix(np.asarray(X, np.float32), missing=np.nan)
    d.set_base_margin(np.full(len(lo), base))
    return xgb.train(p, d, num_boost_round=rounds,
                     obj=interval_objective(lo, hi, scale)), base


def predict_interval(model, base, X):
    import xgboost as xgb
    d = xgb.DMatrix(np.asarray(X, np.float32), missing=np.nan)
    d.set_base_margin(np.full(d.num_row(), base))
    return np.asarray(model.predict(d, output_margin=True), float)
