"""Fits of data with many records per event, where a fit of 6.8 million records failed.

The failure had two parts, and each has its tests here on data that is small enough to
fit in a moment:

- The engine's sums over all records lost digits, which left X'V^-1X negative at a very
  large theta.
- The search tried such thetas although the answer was nowhere near them.
"""

import numpy as np
import pytest
from large_data import (
    Recorder,
    anova_estimates,
    balanced_design,
    crossed_design,
    engine_model,
    response,
    scattered_design,
    xvx_without_site_effect,
)

from mera.lmm import fit_lmm


@pytest.mark.parametrize(
    ("theta_event", "tolerance"), [(100.0, 1e-6), (1e3, 1e-4), (1e4, 1e-2)]
)
def test_the_engine_keeps_its_digits_at_a_large_theta(
    theta_event: float, tolerance: float
) -> None:
    """The engine finds X'V^-1X by subtracting from X'X a number that is nearly as large
    when theta is large: the difference is 1e-12 of either at theta = 1e4 here. Sums
    over the 100,000 records that were plain running sums left X'X short by 2e-12, which
    made the difference negative, and the evaluation failed."""
    events, sites = crossed_design(n_events=10, records_per_event=10_000, n_sites=2_000)
    y = response(events, sites, sd_event=0.3, sd_site=0.0, sd_residual=0.5)
    out = engine_model(y, events, sites).fit_at([theta_event, 0.0])
    # vcov(beta) = sigma^2 (X'V^-1X)^-1, with one fixed effect
    xvx = out["sigma"] ** 2 / out["beta_cov"][0, 0]
    assert xvx == pytest.approx(
        xvx_without_site_effect(events, theta_event), rel=tolerance
    )
    assert np.isfinite(out["deviance"])


# Designs with many records per event, as (events and sites, standard deviations of the
# event terms, the site terms and the residuals).
MANY_RECORDS_PER_EVENT = {
    "typical": (crossed_design(10, 10_000, 2_000), (0.3, 0.2, 0.5)),
    "no site effect": (crossed_design(4, 50_000, 2_000), (0.3, 0.0, 0.5)),
    "strong effects": (crossed_design(10, 10_000, 2_000), (30.0, 10.0, 0.5)),
    "events of all sizes": (scattered_design(40, 2_000, 60_000), (0.14, 0.04, 0.23)),
}


@pytest.mark.parametrize("case", MANY_RECORDS_PER_EVENT)
def test_the_search_stays_near_the_answer(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The search starts at theta = 1 and must go to the answer without trying thetas
    far beyond either. With many records per event its first step used to be far too
    long: it tried theta = 0, and from there theta = 10,000, where the arithmetic
    fails on large data ("no site effect" here raised an error). A fit that got through
    took 14 to 180 evaluations for these."""
    (events, sites), sds = MANY_RECORDS_PER_EVENT[case]
    y = response(events, sites, *sds, seed=1)
    recorder = Recorder()
    monkeypatch.setattr("mera.lmm._lmm", recorder)
    fit = fit_lmm(y, [events, sites])
    assert fit.converged
    assert fit.n_evals == len(recorder.tried) <= 20
    tried = np.array(recorder.tried)
    # each factor's thetas lie between its start (1) and its answer, or within a factor
    # of 3 of that range
    assert np.all(tried <= 3.0 * np.maximum(1.0, fit.theta))
    well_above_zero = fit.theta > 0.1
    lowest = np.minimum(1.0, fit.theta) / 3.0
    assert np.all(tried[:, well_above_zero] >= lowest[well_above_zero])


def test_no_residual_variation_is_one_clear_error_where_the_arithmetic_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Data that the events and sites explain exactly sends theta up without end (see
    test_no_residual_variation_is_one_clear_error). On large data the engine can no
    longer evaluate the criterion long before theta reaches the limit of the search.
    The search must not take the last theta that could be evaluated for the answer: the
    error is the same one."""
    events, sites = crossed_design(10, 600, 200)
    y = response(events, sites, sd_event=0.5, sd_site=0.4, sd_residual=0.0)
    recorder = Recorder(refuse_above=500.0)
    monkeypatch.setattr("mera.lmm._lmm", recorder)
    with pytest.raises(
        ValueError, match="explain the response almost exactly"
    ) as raised:
        fit_lmm(y, [events, sites])
    assert np.max(recorder.tried) > 500.0
    # the error says which thetas the search tried
    assert any("theta = [1, 1]" in note for note in raised.value.__notes__)


def test_a_start_that_cannot_be_evaluated_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An evaluation that fails on the way is something for the search to back away
    from, but if the first one fails there is nothing to back away to."""
    events, sites = crossed_design(10, 600, 200)
    y = response(events, sites, sd_event=0.3, sd_site=0.2, sd_residual=0.5)
    monkeypatch.setattr("mera.lmm._lmm", Recorder(refuse_above=0.5))
    with pytest.raises(RuntimeError, match="Cholesky factorisation failed"):
        fit_lmm(y, [events, sites])


# ---- Fits of the size that failed: run with `uv run pytest -m large` ----
# 550 events, 104,258 sites and 6,807,846 records, the shape of the set whose fit
# failed. The standard deviations of the first two cases are those fitted to it for
# pSA(0.5 s), whose fit failed, and pSA(5 s), whose fit took 23 evaluations.
FULL_SIZE = (550, 104_258, 6_807_846)
FULL_SIZE_SDS = {
    "as pSA_0.5": (0.138, 0.043, 0.226),
    "as pSA_5.0": (0.245, 0.114, 0.394),
    "no site effect": (0.3, 0.0, 0.5),
    "strong effects": (10.0, 5.0, 0.2),
}


@pytest.fixture(scope="module")
def full_size_design() -> tuple[np.ndarray, np.ndarray]:
    """The event and site of every record of a set of the size that failed."""
    return scattered_design(*FULL_SIZE)


@pytest.mark.large
@pytest.mark.parametrize("case", FULL_SIZE_SDS)
def test_a_fit_of_millions_of_records_stays_near_the_answer(
    case: str,
    full_size_design: tuple[np.ndarray, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As test_the_search_stays_near_the_answer, at full size. Before, the first, third
    and fourth of these fits failed, and the second took 23 evaluations."""
    events, sites = full_size_design
    sds = FULL_SIZE_SDS[case]
    y = response(events, sites, *sds, bias=0.01)
    recorder = Recorder()
    monkeypatch.setattr("mera.lmm._lmm", recorder)
    fit = fit_lmm(y, [events, sites])
    assert fit.converged
    assert fit.n_evals <= 15
    tried = np.array(recorder.tried)
    assert np.all(tried <= 3.0 * np.maximum(1.0, fit.theta))
    # The estimates are those that the data were made with, to within what 550 events
    # and 104,258 sites can tell: a few percent for the events, less for the rest.
    sd_event, sd_site, sd_residual = sds
    assert fit.sigma == pytest.approx(sd_residual, rel=0.005)
    assert fit.sd[0] == pytest.approx(sd_event, rel=0.15)
    assert fit.sd[1] == pytest.approx(sd_site, rel=0.05, abs=0.01)
    assert fit.beta[0] == pytest.approx(0.01, abs=5 * fit.beta_se[0])


@pytest.mark.large
@pytest.mark.parametrize(
    ("theta_event", "tolerance"), [(100.0, 1e-6), (1e3, 1e-4), (1e4, 1e-2)]
)
def test_the_engine_keeps_its_digits_with_millions_of_records(
    theta_event: float,
    tolerance: float,
    full_size_design: tuple[np.ndarray, np.ndarray],
) -> None:
    """As test_the_engine_keeps_its_digits_at_a_large_theta, at full size, where plain
    sums left X'X short by 8e-11: a hundred times X'V^-1X itself at theta = 1e4."""
    events, sites = full_size_design
    y = response(events, sites, 0.138, 0.043, 0.226)
    out = engine_model(y, events, sites).fit_at([theta_event, 0.0])
    xvx = out["sigma"] ** 2 / out["beta_cov"][0, 0]
    assert xvx == pytest.approx(
        xvx_without_site_effect(events, theta_event), rel=tolerance
    )


@pytest.mark.large
def test_a_balanced_fit_of_millions_of_records_matches_anova() -> None:
    """Where every site records every event, the answer has a formula (see
    test_matches_anova_on_a_balanced_design), which checks a fit of this size against
    something other than another program: 550 events at 12,378 sites, 6.8 million
    records."""
    n_events, n_sites = 550, 12_378
    y, events, sites = balanced_design(n_events, n_sites, sd_event=0.6, sd_site=0.2)
    theta, sigma = anova_estimates(y, n_events, n_sites)
    fit = fit_lmm(y, [events, sites])
    assert fit.converged
    np.testing.assert_allclose(fit.theta, theta, rtol=1e-6)
    assert fit.sigma == pytest.approx(sigma, rel=1e-7)
