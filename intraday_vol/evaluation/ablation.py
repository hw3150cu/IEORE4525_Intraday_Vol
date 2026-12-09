"""Feature ablation: does a fitted model's feature group carry signal?

Run this after every regression run (OLS / ridge / lasso / XGBoost; any model
with a ``predict``) on the validation rows of each fold. It answers:
**is each selected feature group signal or noise, out of sample?**

Metric: conditional permutation loss increase (cPLI)
----------------------------------------------------
For a feature group G and a fitted model f:

    cPLI_G = mean over rows [ loss(y, f(X with G conditionally permuted)) - loss(y, f(X)) ]

How the pieces are chosen:
- **Conditional permutation.** The value of G at (asset a, session d,
  minute m) is replaced by G's value at (a, d', m) for a random other
  session d': the same asset at the same minute of the day. Each feature
  keeps its per-asset level and its intraday shape, so cPLI_G > 0 means G
  carries information *beyond* "which asset" and "what time of day". A plain
  row shuffle would credit every diurnal feature with the U-shape, which the
  model gets for free from the calendar columns.
- **Groups move together.** All columns in G take the same d'. Correlated
  families (all RV windows, all spread stats) are judged jointly, because
  one-at-a-time permutation understates a group of substitutes.
- **Losses.** The primary loss for the verdict is squared error in log-RV
  (the model's own training loss). The secondary loss is normalized QLIKE
  per row, ``exp(2d) - 2d - 1`` with d = y - prediction, matching
  ``evaluation.qlike``. QLIKE is right for *reporting* forecast accuracy
  (Patton 2011), but it is a poor basis for this *test*. Its loss
  differences have an exponential tail, so a few sessions dominate the
  mean, and the Diebold-Mariano t-stat (which assumes finite variance)
  stops being informative: a large mean QLIKE increase can come with
  t ~ 1 while the same permutation under MSE gives a clear t. Read QLIKE
  deltas as a robustness check.

Significance
------------
Rows inside one session are strongly dependent: they share market shocks and
their forward targets overlap. Row-level standard errors are therefore far
too small. Instead:
1. average the per-row loss differences into one number per session, pooled
   across assets;
2. run a session-clustered Diebold-Mariano test on those daily means,
   t = mean(d_s) / (sd(d_s) / sqrt(S));
3. use one-sided p-values (H1: cPLI > 0), Benjamini-Hochberg adjusted across
   groups.
Every reported number uses that session weighting: ``delta`` and
``base_loss`` are means of per-session means (each session weighs the same,
however many rows it has), so ``delta_pct``, the noise floor and the t-stat
are on one footing. Rows with a NaN target are dropped first; NaN *features*
stay, because the model sees them (e.g. warm-up minutes) and must handle them.

Verdicts (given for each loss):
- ``SIGNAL``: cPLI > 0, BH-adjusted p < alpha, **and** cPLI above the
  noise floor.
- ``HARMFUL``: cPLI < 0 and two-sided p < alpha. The model forecasts
  *better* with scrambled values, which points to overfitting or instability.
- ``NOISE``: everything else.

The noise floor is the largest |cPLI| among the probe groups in the same
slice and loss (see ``add_probe_features``), or ``min_effect_pct`` of the
base loss, whichever is larger. Why it is needed: on 900k rows, a tiny,
economically meaningless effect can be "significant". Benjamini-Hochberg
also becomes lenient when most groups are strong signals, because it
controls the *share* of false discoveries, not each one, so pure-noise
probes can pass BH alone with effects of a few thousandths of a percent.
The floor removes such calls.

Prediction clipping: ``FoldRun.clip`` (e.g. the 0.1%-99.9% quantiles of the
training target) bounds every prediction, before and after permutation.
QLIKE grows like exp(2 * error) when the model under-predicts, so a
permutation that produces a handful of absurd forecasts would otherwise
dominate the whole table.

Permutation vs refit
--------------------
``permutation_ablation`` asks: does the *fitted* model use G out of sample?
It needs no refitting, so it is cheap enough for every run.

``refit_ablation`` asks: is G's information *unique*? It drops G and refits.
When two groups are substitutes (e.g. RV levels and OHLC ranges), both can
be SIGNAL under permutation yet each be removable under refit. Use refit for
the final feature-set decision.

For lasso, also report ``selection_stability``: the share of folds in which
each coefficient is non-zero (stability selection, Meinshausen and Buhlmann
2010).

Typical use after a run (one fold)::

    meta = make_meta(val_index, val_assets)
    report = permutation_ablation(model.predict, X_val, y_val, meta)
    report.query("loss == 'mse'")[["group", "delta_pct", "t_stat", "p_bh", "noise_floor_pct", "verdict"]]

Across folds: collect ``FoldRun(model.predict, X_val, y_val, meta)`` per fold
and call ``cross_fold_permutation_ablation(runs)``. The validation months are
disjoint, so the sessions are simply pooled.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

TIMEZONE = "America/New_York"
OPEN_MINUTE = 9 * 60 + 30
BUCKET_MINUTES = 30  # same buckets as modeling_support.time_of_day_bucket

Predict = Callable[[pd.DataFrame], np.ndarray]


# --------------------------------------------------------------------------
# losses (per row, log-RV space)
# --------------------------------------------------------------------------
def qlike_loss(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Per-row normalized QLIKE, the same convention as ``evaluation.qlike``."""
    d = y - pred
    return np.exp(2.0 * d) - 2.0 * d - 1.0


def squared_loss(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return (y - pred) ** 2


LOSSES: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "qlike": qlike_loss,
    "mse": squared_loss,
}
PRIMARY_LOSS = "mse"


# --------------------------------------------------------------------------
# row metadata and feature groups
# --------------------------------------------------------------------------
def make_meta(index: pd.DatetimeIndex, assets: Sequence[str] | str) -> pd.DataFrame:
    """Row metadata needed by the tests: asset, session, minute, tod_bucket.

    ``index`` is the timezone-aware timestamp of each row, in row order.
    ``assets`` is one asset name or one name per row.
    """
    local = pd.DatetimeIndex(index).tz_convert(TIMEZONE)
    minute = np.asarray(local.hour * 60 + local.minute - OPEN_MINUTE)
    asset = np.full(len(local), assets, dtype=object) if isinstance(assets, str) else np.asarray(assets)
    return pd.DataFrame({
        "asset": asset,
        "session": np.asarray(local.tz_localize(None).normalize()),
        "minute": minute,
        "tod_bucket": minute // BUCKET_MINUTES,
    })


# Ordered rules for the intraday_vol.features column names: the first match
# wins. Each group is one idea, so its columns are permuted together.
GROUP_RULES: tuple[tuple[str, str], ...] = (
    ("staleness", r"Stale Indicator$"),                       # V4 cleaning: carried (not observed) price / quote
    ("calendar", r"^(minutes_since_open|day_of_week|dow_\d|tod_(sin|cos))"),  # cross_asset.build_calendar_features
    ("market", r"^xasset_"),                                  # cross_asset.build_cross_asset_features (4.4)
    ("returns", r"^ret_\d+m$"),                               # 4.1 returns
    ("rv_level", r"^rv_\d+m$"),                               # 4.1 backward RV
    ("rv_day_so_far", r"^rv_day_so_far$"),                    # HAR daily-cascade analogue
    ("rv_tod_ratio", r"^rv_tod_ratio_\d+m$"),                 # periodicity-normalized RV
    ("rv_lag1d", r"^rv\d+m_lag1d$"),                          # same time yesterday
    ("vol_ratio", r"^vol_ratio_"),
    ("range_ohlc", r"^(range_|dist_from_)"),                  # 4.1 range / distance from high-low
    ("return_shape", r"^(rskew_|rkurt_|ret1m_autocorr_)"),    # extended block: moments, autocorrelation
    ("overnight_gap", r"^overnight_gap_ret$"),
    ("activity_tod", r"^volume_tod_ratio$"),
    ("activity", r"^((volume|value|ticks)_(sum|mean)_|volume_accel_|avg_trade_size_)"),  # 4.2
    ("spread", r"^spread"),                                   # 4.3 spread level / change / mean / std / z-score
    ("mid_returns", r"^mid_ret_"),                            # 4.3 midquote returns
    ("quote_imbalance", r"^qa_"),                             # 4.3 bid/ask activity imbalance
)


def default_feature_groups(columns: Sequence[str]) -> dict[str, list[str]]:
    """Map column names to feature families. Unmatched columns get their own group."""
    groups: dict[str, list[str]] = {}
    for column in columns:
        if column.startswith("probe_"):  # each probe is its own group, so FP rate = share of probes
            groups[column] = [column]
            continue
        name = next((g for g, pattern in GROUP_RULES if re.search(pattern, column)), column)  # unmatched: own group
        groups.setdefault(name, []).append(column)
    return groups


def singleton_groups(columns: Sequence[str]) -> dict[str, list[str]]:
    """One group per feature (finer, but understates correlated substitutes)."""
    return {c: [c] for c in columns}


# --------------------------------------------------------------------------
# conditional permutation and probes
# --------------------------------------------------------------------------
def conditional_permutation_index(meta: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Row index that swaps sessions within each (asset, minute) stratum.

    ``X[perm]`` gives every row the values of the same asset at the same
    minute on a random session.
    """
    strata = pd.factorize(pd.MultiIndex.from_arrays([meta["asset"], meta["minute"]]))[0]
    n = len(strata)
    in_order = np.lexsort((np.arange(n), strata))
    shuffled = np.lexsort((rng.random(n), strata))
    perm = np.empty(n, dtype=np.int64)
    perm[in_order] = shuffled
    return perm


def add_probe_features(X: pd.DataFrame, meta: pd.DataFrame, n_noise: int = 3,
                       mimic: Sequence[str] = (), seed: int = 0) -> pd.DataFrame:
    """Append known-noise columns for calibrating the false-positive rate.

    The appended columns are:
    - ``probe_noise_i``: Gaussian noise;
    - ``probe_mimic_<feature>``: a conditionally permuted copy of a real
      feature. It keeps that feature's asset and diurnal distribution but
      carries no row-level information.

    Train with these included. Every probe should come out NOISE.
    """
    rng = np.random.default_rng(seed)
    out = X.copy()
    for i in range(n_noise):
        out[f"probe_noise_{i}"] = rng.standard_normal(len(X)).astype(np.float32)
    for feature in mimic:
        out[f"probe_mimic_{feature}"] = X[feature].to_numpy()[conditional_permutation_index(meta, rng)]
    return out


# --------------------------------------------------------------------------
# core: per-row loss differences and session-clustered tests
# --------------------------------------------------------------------------
@dataclass
class FoldRun:
    """Validation rows of one fold plus the model fitted on that fold's training rows."""

    predict: Predict
    X: pd.DataFrame
    y: np.ndarray
    meta: pd.DataFrame
    clip: tuple[float, float] | None = None  # plausible prediction range, from training targets


def _row_deltas(run: FoldRun, groups: dict[str, list[str]], n_repeats: int,
                rng: np.random.Generator):
    """Per-row loss of the full model, and per-row increases when each group is permuted."""
    y = np.asarray(run.y, dtype=float)
    keep = np.isfinite(y)
    X = run.X.loc[keep].reset_index(drop=True)
    meta = run.meta.loc[keep].reset_index(drop=True)
    y = y[keep]
    def predict(frame: pd.DataFrame) -> np.ndarray:
        pred = np.asarray(run.predict(frame), dtype=float)
        return np.clip(pred, *run.clip) if run.clip is not None else pred

    base_pred = predict(X)
    base = {name: fn(y, base_pred) for name, fn in LOSSES.items()}
    deltas: dict[str, dict[str, np.ndarray]] = {}
    work = X.copy()
    for group, columns in groups.items():
        columns = [c for c in columns if c in X.columns]
        if not columns:
            continue
        acc = {name: np.zeros(len(y)) for name in LOSSES}
        original = X[columns].to_numpy()
        for _ in range(n_repeats):
            perm = conditional_permutation_index(meta, rng)
            work[columns] = original[perm]
            pred = predict(work)
            for name, fn in LOSSES.items():
                acc[name] += fn(y, pred) - base[name]
        work[columns] = original
        deltas[group] = {name: a / n_repeats for name, a in acc.items()}
    return meta, base, deltas


def _session_mean(values: np.ndarray, session: np.ndarray) -> float:
    """Mean of per-session means: every session weighs the same."""
    return float(pd.Series(values).groupby(session).mean().mean()) if len(values) else np.nan


def _clustered_test(delta: np.ndarray, session: np.ndarray) -> tuple[float, float, float, float, int]:
    """Session-clustered DM test.

    Returns (session-mean delta, t, p one-sided, p two-sided, sessions). The
    reported effect is the mean of the per-session means, the same quantity
    the t-stat tests, so effect and significance use one weighting.
    """
    daily = pd.Series(delta).groupby(session).mean()
    s = len(daily)
    if s < 3 or daily.std(ddof=1) == 0:
        return float(daily.mean()) if s else np.nan, np.nan, np.nan, np.nan, s
    t = daily.mean() / (daily.std(ddof=1) / np.sqrt(s))
    return float(daily.mean()), float(t), float(stats.t.sf(t, s - 1)), float(2 * stats.t.sf(abs(t), s - 1)), s


def _benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        order = np.argsort(p[ok])
        ranked = p[ok][order] * ok.sum() / np.arange(1, ok.sum() + 1)
        adjusted = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
        tmp = np.empty(ok.sum())
        tmp[order] = adjusted
        out[ok] = tmp
    return out


def _summarize(meta, base, deltas, groups, by, alpha, min_effect_pct: float = 0.0) -> pd.DataFrame:
    by = list(by or [])
    slices = [((), np.ones(len(meta), dtype=bool))] if not by else [
        (key if isinstance(key, tuple) else (key,), meta.index.isin(idx))
        for key, idx in meta.groupby(by, sort=True).groups.items()]
    records = []
    for key, mask in slices:
        session = meta["session"].to_numpy()[mask]
        for group, by_loss in deltas.items():
            for loss, delta in by_loss.items():
                base_loss = _session_mean(base[loss][mask], session)  # same weighting as delta
                mean, t, p1, p2, s = _clustered_test(delta[mask], session)
                records.append({**dict(zip(by, key)), "group": group, "loss": loss,
                                "n_features": len(groups[group]), "base_loss": base_loss,
                                "delta": mean, "delta_pct": 100 * mean / base_loss if base_loss else np.nan,
                                "t_stat": t, "p_value": p1, "p_two_sided": p2,
                                "n_sessions": s, "n_rows": int(mask.sum())})
    table = pd.DataFrame(records)
    table["p_bh"] = table.groupby(by + ["loss"], dropna=False)["p_value"].transform(
        lambda p: _benjamini_hochberg(p.to_numpy())) if by else \
        table.groupby("loss")["p_value"].transform(lambda p: _benjamini_hochberg(p.to_numpy()))
    is_probe = table["group"].str.startswith("probe_")
    keys = by + ["loss"]
    probe_floor = (table["delta"].abs().where(is_probe)
                   .groupby([table[k] for k in keys], dropna=False).transform("max").fillna(0.0))
    table["noise_floor"] = np.maximum(probe_floor, min_effect_pct / 100 * table["base_loss"])
    table["noise_floor_pct"] = 100 * table["noise_floor"] / table["base_loss"]
    table["verdict"] = np.select(
        [(table["delta"] > table["noise_floor"]) & (table["p_bh"] < alpha) & ~is_probe
         | (table["delta"] > 0) & (table["p_bh"] < alpha) & is_probe,
         (table["delta"] < 0) & (table["p_two_sided"] < alpha)],
        ["SIGNAL", "HARMFUL"], "NOISE")
    return table.sort_values(by + ["loss", "delta"], ascending=[True] * len(by) + [True, False]).reset_index(drop=True)


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def cross_fold_permutation_ablation(runs: Sequence[FoldRun], groups: dict[str, list[str]] | None = None,
                                    n_repeats: int = 3, by: Sequence[str] | None = None,
                                    alpha: float = 0.05, seed: int = 0,
                                    min_effect_pct: float = 0.0) -> pd.DataFrame:
    """Conditional-permutation ablation pooled over the validation sessions of several folds.

    Args:
        runs: One ``FoldRun`` per fold: that fold's fitted ``predict`` and its
            validation rows (features, target, ``make_meta`` metadata).
        groups: group -> columns. Defaults to ``default_feature_groups``.
            Columns absent from X are ignored.
        n_repeats: Permutations per group, averaged to reduce permutation noise.
        by: Optional slice columns of ``meta`` (e.g. ``["asset"]`` or
            ``["tod_bucket"]``) to get one test per slice. This is what
            ``signal_decay.model_slices`` uses.
        alpha: Level for the verdicts.
        min_effect_pct: Smallest cPLI, in % of the base loss, that can count
            as SIGNAL. It applies on top of the probe-based noise floor.

    Returns:
        One row per (slice, group, loss) with these columns:
        - ``base_loss``: the full model's mean loss;
        - ``delta``: the cPLI;
        - ``delta_pct``: the cPLI in % of ``base_loss``;
        - ``t_stat``, ``p_value``, ``p_bh``: the session-clustered test;
        - ``noise_floor``: the effect size a group must beat;
        - ``verdict``: SIGNAL / NOISE / HARMFUL. Probe rows show their raw
          test result, so the false-positive rate can be read off them.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = default_feature_groups(runs[0].X.columns)
    metas, bases, deltas = [], {n: [] for n in LOSSES}, {}
    for run in runs:
        meta, base, d = _row_deltas(run, groups, n_repeats, rng)
        metas.append(meta)
        for name in LOSSES:
            bases[name].append(base[name])
        for group, by_loss in d.items():
            for name, arr in by_loss.items():
                deltas.setdefault(group, {}).setdefault(name, []).append(arr)
    meta = pd.concat(metas, ignore_index=True)
    base = {n: np.concatenate(v) for n, v in bases.items()}
    deltas = {g: {n: np.concatenate(v) for n, v in d.items()} for g, d in deltas.items()}
    return _summarize(meta, base, deltas, groups, by, alpha, min_effect_pct)


def permutation_ablation(predict: Predict, X: pd.DataFrame, y, meta: pd.DataFrame,
                         groups: dict[str, list[str]] | None = None, n_repeats: int = 3,
                         by: Sequence[str] | None = None, alpha: float = 0.05,
                         seed: int = 0, clip: tuple[float, float] | None = None,
                         min_effect_pct: float = 0.0) -> pd.DataFrame:
    """Single-fold version of ``cross_fold_permutation_ablation``."""
    return cross_fold_permutation_ablation([FoldRun(predict, X, np.asarray(y, float), meta, clip)],
                                           groups, n_repeats, by, alpha, seed, min_effect_pct)


def refit_ablation(fit_predict: Callable[[pd.DataFrame, np.ndarray, pd.DataFrame], np.ndarray],
                   X_train: pd.DataFrame, y_train, X_val: pd.DataFrame, y_val, meta_val: pd.DataFrame,
                   groups: dict[str, list[str]] | None = None, alpha: float = 0.05) -> pd.DataFrame:
    """Leave-one-group-out refit: is each group's information *unique*?

    ``fit_predict(X_train, y_train, X_val)`` must fit a fresh model, with
    hyperparameters tuned on training data only, and return validation
    predictions.

    Here ``delta`` is loss(model without G) - loss(full model) on the
    validation rows, and the test is the same session-clustered DM test. This
    costs one fit per group, so use it for the final decision, not every run.
    """
    y_train = np.asarray(y_train, float)
    y_val = np.asarray(y_val, float)
    if groups is None:
        groups = default_feature_groups(X_train.columns)
    fit_rows = np.isfinite(y_train)
    keep = np.isfinite(y_val)
    meta = meta_val.loc[keep].reset_index(drop=True)
    Xv, yv = X_val.loc[keep], y_val[keep]
    full = np.asarray(fit_predict(X_train.loc[fit_rows], y_train[fit_rows], Xv), float)
    base = {n: fn(yv, full) for n, fn in LOSSES.items()}
    deltas = {}
    for group, columns in groups.items():
        kept = [c for c in X_train.columns if c not in set(columns)]
        pred = np.asarray(fit_predict(X_train.loc[fit_rows, kept], y_train[fit_rows], Xv[kept]), float)
        deltas[group] = {n: fn(yv, pred) - base[n] for n, fn in LOSSES.items()}
    return _summarize(meta, base, deltas, groups, None, alpha)


def selection_stability(coefficients: pd.DataFrame, tol: float = 0.0) -> pd.DataFrame:
    """Share of folds in which each coefficient is non-zero (e.g. lasso).

    ``coefficients``: one row per fold, one column per feature.

    Suggested rule: call a feature *stably selected* when it is non-zero in
    at least 80% of folds. Report it alongside its group's cPLI verdict:
    stable and SIGNAL is the strongest evidence.
    """
    nonzero = coefficients.abs() > tol
    sign = np.sign(coefficients.where(nonzero))
    return pd.DataFrame({
        "selected_share": nonzero.mean(),
        "sign_consistency": sign.apply(lambda s: s.dropna().value_counts(normalize=True).max()
                                       if s.notna().any() else np.nan),
        "mean_coef": coefficients.mean(),
    }).sort_values("selected_share", ascending=False)


def probe_false_positive_rate(report: pd.DataFrame, loss: str = PRIMARY_LOSS) -> float:
    """Share of probes whose *raw* test (BH-adjusted p, no floor) says SIGNAL.

    This calibrates the significance test alone. The floor then stops probe-
    sized effects from being called SIGNAL for real groups.
    """
    rows = report[(report["loss"] == loss) & report["group"].str.startswith("probe")]
    return float((rows["verdict"] == "SIGNAL").mean()) if len(rows) else np.nan
