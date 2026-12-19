"""Synthetic data with many records per event, for the tests of large fits.

A fit of millions of records failed where a fit of thousands did not (see
test_large_data.py). The causes depend on the shape of the data, not on its values, so
data made here with the same shape reproduces them: many records per event, each event
recorded at the sites nearest to it.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mera import _lmm


def scattered_design(
    n_events: int, n_sites: int, n_records: int
) -> tuple[np.ndarray, np.ndarray]:
    """The event and site of every record, for events of very different sizes that are
    each recorded at the sites nearest to them.

    Events and sites are scattered over a rectangle. The number of records of an event
    is drawn from a log-normal distribution (most events are small and a few are
    recorded nearly everywhere), and the counts are then adjusted to add up to
    ``n_records``. Sites that no event reaches are left out, so there can be fewer than
    ``n_sites``.
    """
    rng = np.random.default_rng(0)
    raw = rng.lognormal(0.0, 0.9, n_events)
    sizes = np.clip(np.round(raw / raw.sum() * n_records), 2, n_sites).astype(np.int64)
    # Rounding and the limits leave the total a little off: spread the difference over
    # the events that still have room for it.
    while (left := n_records - sizes.sum()) != 0:
        room = np.flatnonzero(sizes < n_sites if left > 0 else sizes > 2)
        step = np.sign(left) * max(1, abs(left) // room.size)
        changed = room[: max(1, min(room.size, abs(left) // abs(step)))]
        sizes[changed] = np.clip(sizes[changed] + step, 2, n_sites)
    site_position = rng.random((n_sites, 2)) * [3.0, 1.0]
    event_position = rng.random((n_events, 2)) * [3.0, 1.0]
    events = np.repeat(np.arange(n_events), sizes)
    sites = np.empty(n_records, dtype=np.int64)
    filled = 0
    for position, size in zip(event_position, sizes):
        distance = ((site_position - position) ** 2).sum(axis=1)
        # the `size` nearest sites, in no particular order
        sites[filled : filled + size] = np.argpartition(distance, size - 1)[:size]
        filled += size
    # number the sites that are left from 0, with no gaps
    sites = np.unique(sites, return_inverse=True)[1]
    return events, sites


def crossed_design(
    n_events: int, records_per_event: int, n_sites: int
) -> tuple[np.ndarray, np.ndarray]:
    """The event and site of every record when each event has ``records_per_event``
    records, shared out evenly over the sites."""
    events = np.repeat(np.arange(n_events), records_per_event)
    sites = np.tile(np.arange(n_sites), events.size // n_sites)
    return events, sites


def balanced_design(
    n_events: int, n_sites: int, sd_event: float, sd_site: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A response with residual SD 1 where every site records every event exactly once,
    with the event and site label of each observation."""
    events, sites = crossed_design(n_events, n_sites, n_sites)
    y = response(events, sites, sd_event, sd_site, 1.0, bias=0.2, seed=3)
    return y, events, sites


def anova_estimates(
    y: np.ndarray, n_events: int, n_sites: int
) -> tuple[np.ndarray, float]:
    """REML's (theta_event, theta_site) and sigma for :func:`balanced_design`, in closed
    form.

    For a balanced design, the REML estimates are the textbook two-way analysis of
    variance (ANOVA) ones, as long as those are positive (Searle, Casella & McCulloch
    1992, *Variance Components*, section 4.7): the residual variance is the residual mean
    square, and each factor's variance is its mean square less the residual one, over the
    number of observations per level.
    """
    table = y.reshape(n_events, n_sites)
    event_means = table.mean(axis=1, keepdims=True)
    site_means = table.mean(axis=0, keepdims=True)
    mean = table.mean()
    ms_event = n_sites * ((event_means - mean) ** 2).sum() / (n_events - 1)
    ms_site = n_events * ((site_means - mean) ** 2).sum() / (n_sites - 1)
    ms_residual = ((table - event_means - site_means + mean) ** 2).sum() / (
        (n_events - 1) * (n_sites - 1)
    )
    variance_ratios = np.array(
        [
            (ms_event / ms_residual - 1) / n_sites,
            (ms_site / ms_residual - 1) / n_events,
        ]
    )
    return np.sqrt(variance_ratios), float(np.sqrt(ms_residual))


def response(
    events: np.ndarray,
    sites: np.ndarray,
    sd_event: float,
    sd_site: float,
    sd_residual: float,
    bias: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """A response for the records: the bias, a term per event, a term per site and
    noise, with these standard deviations."""
    rng = np.random.default_rng(seed)
    event_terms = rng.normal(0.0, 1.0, events.max() + 1) * sd_event
    site_terms = rng.normal(0.0, 1.0, sites.max() + 1) * sd_site
    noise = rng.normal(0.0, sd_residual, events.size)
    return bias + event_terms[events] + site_terms[sites] + noise


def engine_model(
    y: np.ndarray, events: np.ndarray, sites: np.ndarray
) -> _lmm.CrossedModel:
    """The engine's model for a fit with an intercept, given what fit_lmm gives it: the
    intercept as a column of length 1, and ``y`` less its mean."""
    intercept = np.full((y.size, 1), 1.0 / np.sqrt(y.size))
    codes = [events.astype(np.int64), sites.astype(np.int64)]
    n_levels = [int(events.max()) + 1, int(sites.max()) + 1]
    return _lmm.CrossedModel(codes, n_levels, y - y.mean(), intercept, reml=True)


def engine_xvx(
    y: np.ndarray, events: np.ndarray, sites: np.ndarray, theta_event: float
) -> float:
    """X'V^-1X as the engine finds it for :func:`engine_model`, with a site theta of
    zero."""
    out = engine_model(y, events, sites).fit_at([theta_event, 0.0])
    # vcov(beta) = sigma^2 (X'V^-1X)^-1, with one fixed effect
    return float(out["sigma"] ** 2 / out["beta_cov"][0, 0])


def xvx_without_site_effect(events: np.ndarray, theta_event: float) -> float:
    """X'V^-1X for the intercept column of :func:`engine_model`, when the site theta is
    zero.

    With only the events in the model, a record's part of X'V^-1X is 1/n shrunk by its
    event's ``1 + theta^2 * records``, so the total is a sum over the events with no
    subtraction in it: exact to rounding at any theta.
    """
    records = np.bincount(events).astype(float)
    return float(np.sum(records / events.size / (1.0 + theta_event**2 * records)))


class Recorder:
    """Stands in for ``mera._lmm`` inside ``mera.lmm``, and notes every theta at which a
    fit asks for the criterion.

    With ``refuse_above``, it also refuses any theta above that, with the error that the
    engine raises where its arithmetic fails. That happens for real only on very large
    data, so the tests of how the search copes with it bring it about this way.
    """

    def __init__(self, refuse_above: float = np.inf) -> None:
        self.refuse_above = refuse_above
        self.tried: list[list[float]] = []
        # the name by which mera.lmm asks for a model
        self.CrossedModel = self._model

    def _model(self, *args: Any, **kwargs: Any) -> "Recorder":
        self._engine = _lmm.CrossedModel(*args, **kwargs)
        return self

    def _note(self, theta: Sequence[float]) -> None:
        self.tried.append(list(theta))
        if max(theta) > self.refuse_above:
            raise RuntimeError("Cholesky factorisation failed: refused for the test")

    def deviance_and_gradient(self, theta: Sequence[float]) -> tuple[float, np.ndarray]:
        """As the engine's, noting ``theta``."""
        self._note(theta)
        return self._engine.deviance_and_gradient(theta)

    def deviance(self, theta: Sequence[float]) -> float:
        """As the engine's, noting ``theta``."""
        self._note(theta)
        return self._engine.deviance(theta)

    def fit_at(self, theta: Sequence[float]) -> Mapping[str, Any]:
        """As the engine's. The estimates are not part of the search, so not noted."""
        return self._engine.fit_at(theta)
