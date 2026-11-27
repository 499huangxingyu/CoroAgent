"""Survival analysis utilities for the MACE prognosis task.

Uses ``sksurv``/``lifelines`` when available; both are optional dependencies.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def c_index(durations: Sequence[float], events: Sequence[int], scores: Sequence[float]) -> float:
    """Harrell's concordance index (higher score -> higher risk)."""
    from lifelines.utils import concordance_index

    return float(concordance_index(durations, [-s for s in scores], events))


def logrank_pvalue(durations: Sequence[float], events: Sequence[int], groups: Sequence[int]) -> float:
    """Two-group log-rank test p-value."""
    from lifelines.statistics import logrank_test

    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)
    groups = np.asarray(groups, dtype=int)
    mask = groups == 1
    result = logrank_test(durations[mask], durations[~mask], event_observed_A=events[mask], event_observed_B=events[~mask])
    return float(result.p_value)


def km_curve(durations: Sequence[float], events: Sequence[int], groups: Optional[Sequence[int]] = None):
    """Kaplan-Meier survival function(s)."""
    from lifelines import KaplanMeierFitter

    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)
    fitter = KaplanMeierFitter()
    if groups is None:
        fitter.fit(durations, event_observed=events)
        return [(None, fitter.survival_function_)]
    groups = np.asarray(groups, dtype=int)
    curves = []
    for value in np.unique(groups):
        mask = groups == value
        fitter.fit(durations[mask], event_observed=events[mask])
        curves.append((int(value), fitter.survival_function_))
    return curves


def fit_lasso_cox(
    features: np.ndarray,
    durations: Sequence[float],
    events: Sequence[int],
    alphas: Sequence[float] = (0.01, 0.05, 0.1, 0.5, 1.0),
    l1_ratio: float = 1.0,
):
    """Elastic-net penalised Cox model (LASSO when ``l1_ratio=1``).

    Uses ``sksurv`` if available, otherwise falls back to lifelines CoxPHFitter
    with an L1 penalty.
    """
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=bool)
    features = np.asarray(features, dtype=float)

    try:
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        from sksurv.util import Surv

        y = Surv.from_arrays(event=events, time=durations)
        model = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, alphas=list(alphas), fit_baseline_model=False)
        model.fit(features, y)
        return model
    except ImportError:
        from lifelines import CoxPHFitter
        import pandas as pd

        frame = pd.DataFrame(features, columns=[f"f{i}" for i in range(features.shape[1])])
        frame["duration"] = durations
        frame["event"] = events.astype(int)
        model = CoxPHFitter(penalizer=float(alphas[0]), l1_ratio=l1_ratio)
        model.fit(frame, duration_col="duration", event_col="event")
        return model


def predict_cox(model, features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=float)
    try:
        risk = model.predict(features)
    except Exception:
        import pandas as pd

        frame = pd.DataFrame(features, columns=[f"f{i}" for i in range(features.shape[1])])
        risk = model.predict_partial_hazard(frame).values
    return np.asarray(risk, dtype=float).ravel()
