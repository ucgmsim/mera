from typing import Any

import numpy as np
import pandas as pd
import pytest
from example_data import (
    COVARIATE_FITS,
    LME4_FITS,
    Lme4Fit,
    add_covariate_trend,
    assert_matches_lme4,
    covariate_inputs,
    fit_inputs,
    groups_of,
    synthetic,
)
from large_data import anova_estimates, balanced_design

from mera.example import maths_walkthrough as walkthrough
from mera.lmm import NEWTON_DIFFERENCE, _encode_labels, _note_of, _search, fit_lmm


@pytest.mark.parametrize("data, intercept, site_term", LME4_FITS)
def test_matches_lme4(
    example_residuals: pd.DataFrame,
    lme4_fits: dict[tuple[str, bool, bool], Lme4Fit],
    data: str,
    intercept: bool,
    site_term: bool,
) -> None:
    y, groups = fit_inputs(example_residuals, data, site_term)
    fit = fit_lmm(y, groups, intercept=intercept)
    expected = lme4_fits[data, intercept, site_term]
    assert fit.converged
    assert_matches_lme4(fit, expected, groups)
    np.testing.assert_allclose(fit.resid, y - fit.fitted)
    # where lme4 ends exactly on the boundary (a singular fit), so must fit_lmm
    assert np.all(fit.theta[expected.theta == 0.0] == 0.0)
    for k in np.flatnonzero(fit.theta == 0.0):
        assert np.all(fit.ranef[k] == 0.0) and np.all(fit.condsd[k] == 0.0)


@pytest.mark.parametrize("seed", [45, 48])
def test_singular_fit_reports_exact_zero(
    example_residuals: pd.DataFrame, seed: int
) -> None:
    """With no event effect, lme4 returns theta_event == 0 exactly (isSingular) here."""
    y = synthetic(example_residuals, "no_event_effect", seed=seed)
    fit = fit_lmm(y, groups_of(example_residuals, True))
    assert fit.theta[0] == 0.0
    assert np.all(fit.ranef[0] == 0.0) and np.all(fit.condsd[0] == 0.0)


def test_doubly_singular_fit_reports_exact_zeros(
    example_residuals: pd.DataFrame,
) -> None:
    """Both variances are zero here, as lme4 also finds. A search can stop ~1e-16
    (rounding) above the bound in theta^2, which must not come out as theta ~ 1e-8."""
    y = synthetic(example_residuals, "weak_effects", seed=138)
    fit = fit_lmm(y, groups_of(example_residuals, True))
    np.testing.assert_array_equal(fit.theta, 0.0)


def test_weak_effect_is_not_fitted_as_zero(example_residuals: pd.DataFrame) -> None:
    """theta_event = 0 is a stationary point of the criterion in theta, but here the
    criterion falls as theta_event grows (lme4 finds theta_event = 0.021), so the event
    term must stay in the fit."""
    df = example_residuals
    y = synthetic(df, "weak_effects", seed=133)
    fit = fit_lmm(y, groups_of(df, True), intercept=False)
    # theta_event = 0 is the site-only model
    site_only = fit_lmm(y, [df["stat_id"].to_numpy()], intercept=False)
    assert fit.theta[0] > 0.0
    assert fit.deviance < site_only.deviance - 1e-3


@pytest.mark.parametrize("sd_event", [1.0, 30.0, 300.0])
@pytest.mark.parametrize("sd_site", [0.5, 200.0])
def test_matches_anova_on_a_balanced_design(sd_event: float, sd_site: float) -> None:
    """The optimiser must reach the optimum when a random effect is far larger than the
    residual. Optimising theta^2, it stopped 1.5% short at a ratio of 300, and still
    reported convergence.

    The fits are within 1e-9 of the ANOVA estimates here. A search that only compared
    values of the criterion came within 5e-5: the rounding error of the criterion, which
    grows with the ratio, hid the rest from it.
    """
    n_events, n_sites = 30, 12
    y, events, sites = balanced_design(n_events, n_sites, sd_event, sd_site)
    theta, sigma = anova_estimates(y, n_events, n_sites)
    fit = fit_lmm(y, [events, sites])
    assert fit.converged
    np.testing.assert_allclose(fit.theta, theta, rtol=1e-7)
    assert fit.sigma == pytest.approx(sigma, rel=1e-7)


@pytest.mark.parametrize("offset", [1e4, 1e6])
def test_a_large_mean_costs_no_precision(
    example_residuals: pd.DataFrame,
    lme4_fits: dict[tuple[str, bool, bool], Lme4Fit],
    offset: float,
) -> None:
    """Adding a constant to the response must move the intercept and nothing else.

    The engine finds the residual sum of squares by subtraction, which loses digits when
    the mean of the response is far larger than its spread: fitted as given, a response
    with a mean of 1e4 had theta out by 1e-4, and with 1e6 by 0.3, both reported as
    converged.
    """
    y, groups = fit_inputs(example_residuals, "PGA", True)
    expected = lme4_fits["PGA", True, True]
    fit = fit_lmm(y + offset, groups)
    assert fit.converged
    np.testing.assert_allclose(fit.theta, expected.theta, atol=1e-5)
    assert fit.sigma == pytest.approx(expected.sigma, abs=1e-6)
    assert fit.beta[0] - offset == pytest.approx(expected.beta[0], abs=1e-6)
    np.testing.assert_allclose(fit.beta_se, expected.beta_se, atol=1e-6)
    for got, want in zip(fit.ranef, expected.ranef):
        np.testing.assert_allclose(got, want, atol=1e-5)
    np.testing.assert_allclose(fit.fitted - offset, expected.fitted(groups), atol=1e-5)
    np.testing.assert_allclose(fit.resid, y - expected.fitted(groups), atol=1e-5)


def test_rejects_designs_lme4_rejects() -> None:
    """lme4 stops on these: a single level, or as many levels as observations."""
    y = np.array([0.3, -0.2, 0.5, 0.1, -0.4, 0.2])
    one_event = np.array(["e1"] * 6)
    three_events = np.array(["e1", "e1", "e2", "e2", "e3", "e3"])
    with pytest.raises(ValueError, match="more than one level"):
        fit_lmm(y, [one_event])
    with pytest.raises(ValueError, match="more than one level"):
        fit_lmm(y, [one_event, np.array(["s1", "s2"] * 3)])
    with pytest.raises(ValueError, match="fewer levels than observations"):
        fit_lmm(y, [three_events, np.arange(6)])


def test_rejects_missing_group_labels() -> None:
    """A missing event or site id must not become a level called "nan" or "None"."""
    y = np.array([0.3, -0.2, 0.5, 0.1])
    with pytest.raises(ValueError, match="missing"):
        fit_lmm(y, [np.array(["a", None, "b", "b"], dtype=object)])
    with pytest.raises(ValueError, match="missing"):
        fit_lmm(y, [np.array([1.0, np.nan, 2.0, 2.0])])


def test_rejects_invalid_input() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    g = np.array(["a", "a", "b", "b"])
    with pytest.raises(ValueError, match="NaN"):
        fit_lmm(np.array([1.0, np.nan, 3.0, 4.0]), [g])
    with pytest.raises(ValueError, match="one label per observation"):
        fit_lmm(y, [g[:3]])
    with pytest.raises(ValueError, match="grouping factor"):
        fit_lmm(y, [])
    with pytest.raises(ValueError, match="one-dimensional"):
        fit_lmm(y.reshape(2, 2), [g])
    with pytest.raises(ValueError, match="constant"):
        fit_lmm(np.full(4, 2.0), [g])


def test_errors_note_what_was_being_fitted() -> None:
    g = np.array(["a", "a", "b", "b"])
    # one error from fit_lmm's own checks, one from the engine (a constant response)
    for y in [np.array([1.0, 2.0, 3.0]), np.full(4, 2.0)]:
        with pytest.raises(ValueError) as error:
            fit_lmm(y, [g], name="IM PGA")
        assert error.value.__notes__ == ["while fitting IM PGA"]


@pytest.mark.parametrize("im, reml", COVARIATE_FITS)
def test_covariates_match_lme4(
    example_residuals: pd.DataFrame,
    lme4_covariate_fits: dict[tuple[str, bool], Lme4Fit],
    im: str,
    reml: bool,
) -> None:
    """Fixed effects beside the bias, by REML and by maximum likelihood: lme4's
    ``y ~ 1 + magnitude + distance + (1|event) + (1|site)``."""
    y, groups, covariates = covariate_inputs(example_residuals, im)
    fit = fit_lmm(y, groups, reml=reml, covariates=covariates)
    assert fit.converged
    assert fit.beta.shape == (3,)
    assert_matches_lme4(fit, lme4_covariate_fits[im, reml], groups, covariates)


def covariate_data() -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """The small example of the walkthrough with a trend in two made-up covariates:
    the response, its groups (events, sites) and the covariates."""
    return add_covariate_trend(*walkthrough.make_example_data())


def test_a_trend_added_to_the_response_goes_to_its_coefficient() -> None:
    """Adding c times a covariate to the response must raise that covariate's
    coefficient by c and change nothing else."""
    y, groups, covariates = covariate_data()
    base = fit_lmm(y, groups, covariates=covariates)
    shifted = fit_lmm(y + 0.75 * covariates[:, 1], groups, covariates=covariates)
    np.testing.assert_allclose(shifted.beta - base.beta, [0.0, 0.0, 0.75], atol=1e-7)
    np.testing.assert_allclose(shifted.beta_se, base.beta_se, atol=1e-7)
    np.testing.assert_allclose(shifted.theta, base.theta, atol=1e-6)
    assert shifted.sigma == pytest.approx(base.sigma, abs=1e-7)
    for got, want in zip(shifted.ranef, base.ranef):
        np.testing.assert_allclose(got, want, atol=1e-6)
    np.testing.assert_allclose(shifted.resid, base.resid, atol=1e-6)


def test_moving_a_covariate_by_a_constant_moves_only_the_intercept() -> None:
    """With an intercept, a covariate less a typical value fits the same model: its
    coefficient stays, and the intercept becomes the mean at that typical value."""
    y, groups, covariates = covariate_data()
    base = fit_lmm(y, groups, covariates=covariates)
    moved = fit_lmm(y, groups, covariates=covariates - [6.0, 0.0])
    np.testing.assert_allclose(moved.beta[1:], base.beta[1:], atol=1e-7)
    assert moved.beta[0] == pytest.approx(base.beta[0] + 6.0 * base.beta[1], abs=1e-6)
    np.testing.assert_allclose(moved.beta_se[1:], base.beta_se[1:], atol=1e-7)
    np.testing.assert_allclose(moved.theta, base.theta, atol=1e-6)
    np.testing.assert_allclose(moved.fitted, base.fitted, atol=1e-6)


def test_one_covariate_may_be_a_vector() -> None:
    y, groups, covariates = covariate_data()
    as_vector = fit_lmm(y, groups, covariates=covariates[:, 0])
    as_column = fit_lmm(y, groups, covariates=covariates[:, :1])
    assert as_vector.beta.shape == (2,)
    np.testing.assert_array_equal(as_vector.beta, as_column.beta)
    np.testing.assert_array_equal(as_vector.fitted, as_column.fitted)


def test_no_covariates_is_the_model_without_them() -> None:
    """An empty set of covariates (n x 0) is the same as none."""
    y, groups, _ = covariate_data()
    plain = fit_lmm(y, groups)
    empty = fit_lmm(y, groups, covariates=np.empty((y.size, 0)))
    np.testing.assert_array_equal(empty.beta, plain.beta)
    np.testing.assert_array_equal(empty.theta, plain.theta)


def test_rejects_invalid_covariates() -> None:
    y, groups, covariates = covariate_data()
    with pytest.raises(ValueError, match="one row per observation"):
        fit_lmm(y, groups, covariates=covariates[:-1])
    with pytest.raises(ValueError, match="one row per observation"):
        fit_lmm(y, groups, covariates=covariates.T)
    with pytest.raises(ValueError, match="at most two-dimensional"):
        fit_lmm(y, groups, covariates=covariates[:, :, None])
    with_nan = covariates.copy()
    with_nan[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        fit_lmm(y, groups, covariates=with_nan)
    # magnitude and magnitude + 1, with an intercept, cannot be told apart
    collinear = np.column_stack([covariates[:, 0], covariates[:, 0] + 1.0])
    with pytest.raises(ValueError, match="collinear"):
        fit_lmm(y, groups, covariates=collinear)
    # an indicator for every class, with an intercept: they add up to the intercept
    classes = np.arange(y.size) % 3
    indicators = np.column_stack([classes == k for k in range(3)])
    with pytest.raises(ValueError, match="collinear"):
        fit_lmm(y, groups, covariates=indicators)
    # a covariate that is zero for every record
    with pytest.raises(ValueError, match="collinear"):
        fit_lmm(y, groups, covariates=np.zeros(y.size))
    # without the intercept, the same indicators are a valid model
    assert fit_lmm(y, groups, covariates=indicators, intercept=False).beta.shape == (3,)


def test_a_start_at_the_optimum_saves_evaluations(
    example_residuals: pd.DataFrame,
) -> None:
    """A search that starts from the theta of an earlier fit of the same data ends at
    the same optimum, in fewer evaluations (3 against 10 here). A start that is only
    near the optimum, as for refits of similar data, saves one: see fit_lmm's notes."""
    y, groups = fit_inputs(example_residuals, "PGA", True)
    cold = fit_lmm(y, groups)
    warm = fit_lmm(y, groups, start=cold.theta)
    assert warm.converged
    np.testing.assert_allclose(warm.theta, cold.theta, atol=1e-6)
    assert warm.deviance == pytest.approx(cold.deviance, abs=1e-8)
    assert warm.n_evals < 0.8 * cold.n_evals


@pytest.mark.parametrize("start", [(0.0, 0.0), (0.0, 0.2), (50.0, 50.0)])
def test_the_optimum_does_not_depend_on_the_start(
    example_residuals: pd.DataFrame, start: tuple[float, float]
) -> None:
    """Not even from a start on the boundary (theta = 0) when the optimum is inside it:
    here lme4 finds theta_event = 0.021."""
    df = example_residuals
    y = synthetic(df, "weak_effects", seed=133)
    groups = groups_of(df, True)
    expected = fit_lmm(y, groups, intercept=False)
    fit = fit_lmm(y, groups, intercept=False, start=start)
    assert fit.converged
    assert fit.theta[0] > 0.0
    np.testing.assert_allclose(fit.theta, expected.theta, atol=1e-6)


def test_rejects_invalid_start() -> None:
    y, groups, _ = covariate_data()
    with pytest.raises(ValueError, match="one value of theta per grouping factor"):
        fit_lmm(y, groups, start=[1.0])
    with pytest.raises(ValueError, match="one value of theta per grouping factor"):
        fit_lmm(y, groups, start=1.0)
    # negative, not a number, or beyond the limit of the search (MAX_THETA)
    for bad in [-0.5, np.nan, np.inf, 1e9]:
        with pytest.raises(ValueError, match="start must be"):
            fit_lmm(y, groups, start=[1.0, bad])


def test_the_units_of_a_covariate_do_not_matter() -> None:
    """Measuring a covariate in other units, however small or large, must rescale its
    coefficient and change nothing else: it must not make the model look collinear."""
    y, groups, covariates = covariate_data()
    base = fit_lmm(y, groups, covariates=covariates)
    for scale in [1e-15, 1e15]:
        scaled = fit_lmm(y, groups, covariates=covariates * [scale, 1.0])
        np.testing.assert_allclose(
            scaled.beta * [1.0, scale, 1.0], base.beta, rtol=1e-6
        )
        np.testing.assert_allclose(
            scaled.beta_se * [1.0, scale, 1.0], base.beta_se, rtol=1e-6
        )
        np.testing.assert_allclose(scaled.theta, base.theta, atol=1e-6)


@pytest.mark.parametrize("offset", [1e4, 1e6])
def test_a_large_mean_costs_no_precision_without_an_intercept(offset: float) -> None:
    """An indicator for every class and no intercept is the same model as an intercept
    with all classes but one. Adding a constant to the response must then move every
    class coefficient by that constant and nothing else. Fitted as given, a response
    with a mean of 1e4 had theta out by 2e-4, and with 1e6 by 0.6, both reported as
    converged."""
    y, groups, _ = covariate_data()
    classes = np.arange(y.size) % 3
    indicators = np.column_stack([classes == k for k in range(3)]).astype(float)
    base = fit_lmm(y, groups, covariates=indicators, intercept=False)
    shifted = fit_lmm(y + offset, groups, covariates=indicators, intercept=False)
    assert shifted.converged
    np.testing.assert_allclose(shifted.theta, base.theta, atol=1e-6)
    assert shifted.sigma == pytest.approx(base.sigma, abs=1e-7)
    np.testing.assert_allclose(shifted.beta - offset, base.beta, atol=1e-6)
    np.testing.assert_allclose(shifted.beta_se, base.beta_se, atol=1e-7)
    for got, want in zip(shifted.ranef, base.ranef):
        np.testing.assert_allclose(got, want, atol=1e-6)
    np.testing.assert_allclose(shifted.resid, base.resid, atol=1e-6)


@pytest.mark.parametrize("noise", [0.0, 1e-9, 1e-6])
@pytest.mark.parametrize("seed", [0, 1, 2, 5])
def test_no_residual_variation_is_one_clear_error(noise: float, seed: int) -> None:
    """Data that the events and sites explain exactly, or almost, cannot be fitted:
    nothing is left to estimate sigma from, and theta grows without end. The search
    now stops at a limit on theta and says so. Without the limit it ran until the
    arithmetic failed, with one of three unrelated errors depending on rounding, and
    with a little noise it sometimes returned a fit with theta in the hundreds of
    thousands."""
    _, events, sites = walkthrough.make_example_data()
    rng = np.random.default_rng(seed)
    event_levels, event_codes = np.unique(events, return_inverse=True)
    site_levels, site_codes = np.unique(sites, return_inverse=True)
    y = (
        0.2
        + 0.5 * rng.normal(size=event_levels.size)[event_codes]
        + 0.4 * rng.normal(size=site_levels.size)[site_codes]
        + noise * rng.normal(size=events.size)
    )
    with pytest.raises(ValueError, match="explain the response almost exactly"):
        fit_lmm(y, [events, sites])


@pytest.mark.parametrize(
    "labels",
    [
        np.array([3, 10, 2, 10, 3, 3]),
        np.array(["s3", "s10", "s2", "s10", "s3", "s3"]),
        np.array(["s3", "s10", "s2", "s10", "s3", "s3"], dtype=object),
        pd.Series(["s3", "s10", "s2", "s10", "s3", "s3"]).to_numpy(),
        np.array([True, False, True, True, False, True]),
        np.array([1.5, 2.0, 1.5, 10.0, 2.0, 1.5]),
        # 1 and 1.0 are equal numbers with different strings: two levels, "1" and "1.0"
        np.array([1, 1.0, "1", 2, 1.0, 1], dtype=object),
        np.array(["2026-01-02", "2025-12-31", "2026-01-02"], dtype="datetime64[D]"),
    ],
    ids=["int", "str", "object str", "pandas str", "bool", "float", "mixed", "date"],
)
def test_labels_are_encoded_as_their_sorted_strings(labels: np.ndarray) -> None:
    """The levels are the distinct labels as strings, sorted, and the codes their
    positions: what np.unique gives for the labels as strings, however it is found."""
    expected_levels, expected_codes = np.unique(labels.astype(str), return_inverse=True)
    levels, codes = _encode_labels(labels)
    np.testing.assert_array_equal(levels, expected_levels)
    np.testing.assert_array_equal(codes, expected_codes)
    assert codes.dtype == np.int64


@pytest.mark.parametrize(
    "labels",
    [
        np.array(["a", None, "b", "a"], dtype=object),
        np.array([1.0, np.nan, 2.0, 1.0]),
        np.array(["a", np.nan, 3, "a"], dtype=object),
    ],
    ids=["str", "float", "mixed"],
)
def test_a_missing_label_has_no_code(labels: np.ndarray) -> None:
    levels, codes = _encode_labels(labels)
    assert codes[1] == -1 and np.all(np.delete(codes, 1) >= 0)
    assert levels.size == 2


@pytest.mark.parametrize("offset", [1e4, 1e6])
def test_a_covariate_with_a_large_mean_costs_no_precision(offset: float) -> None:
    """A covariate that is far from zero compared with its spread, such as a year or a
    coordinate in metres, must fit as well as the same covariate less a constant.
    Fitted as given, covariates with a mean of 1e4 had theta out by 1e-4, and with 1e6
    by 6e-3, reported as converged."""
    y, groups, covariates = covariate_data()
    base = fit_lmm(y, groups, covariates=covariates)
    moved = fit_lmm(y, groups, covariates=covariates + offset)
    assert moved.converged
    np.testing.assert_allclose(moved.theta, base.theta, atol=1e-6)
    assert moved.sigma == pytest.approx(base.sigma, abs=1e-7)
    np.testing.assert_allclose(moved.beta[1:], base.beta[1:], atol=1e-7)
    np.testing.assert_allclose(moved.beta_se[1:], base.beta_se[1:], atol=1e-7)
    # The intercept is now the mean where both covariates are zero, far from the data:
    # that of `base`, less `offset` times the slopes. Taking the slopes from the same
    # fit as the intercept compares what the two fits say about the data. (With the
    # slopes of `base`, their last digits, multiplied by a million, decided the
    # comparison, and it failed on one platform for rounding alone.)
    assert moved.beta[0] + offset * moved.beta[1:].sum() == pytest.approx(
        base.beta[0], abs=1e-6
    )
    np.testing.assert_allclose(moved.fitted, base.fitted, atol=1e-6)


def test_nearly_collinear_covariates_cost_no_precision() -> None:
    """Two covariates that are almost the same describe the same model as one of them
    and their difference. Their coefficients are large and poorly determined, but
    theta and the fitted values must not suffer: fitted as given, theta was out by
    up to 1e-2."""
    y, groups, covariates = covariate_data()
    first, second = covariates.T
    base = fit_lmm(y, groups, covariates=covariates)
    close = fit_lmm(
        y, groups, covariates=np.column_stack([first, first + 1e-6 * second])
    )
    assert close.converged
    np.testing.assert_allclose(close.theta, base.theta, atol=1e-6)
    np.testing.assert_allclose(close.fitted, base.fitted, atol=1e-6)
    # b1 * first + b2 * second = (b1 - b2 / 1e-6) * first + (b2 / 1e-6) * (first + 1e-6 * second)
    assert close.beta[2] == pytest.approx(base.beta[2] / 1e-6, rel=1e-6)


def test_beta_cov_is_the_covariance_of_the_fixed_effects() -> None:
    y, groups, covariates = covariate_data()
    fit = fit_lmm(y, groups, covariates=covariates)
    assert fit.beta_cov.shape == (3, 3)
    np.testing.assert_allclose(fit.beta_cov, fit.beta_cov.T, rtol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.diag(fit.beta_cov)), fit.beta_se, rtol=1e-12)
    # sigma^2 (X'V^-1X)^-1 from the dense implementation, at the same theta
    x = np.column_stack([np.ones(y.size), covariates])
    z, level_factor, _ = walkthrough.indicator_matrix(groups)
    at = walkthrough.evaluate(fit.theta, walkthrough.Model(y, x, z, level_factor))
    expected = at.r2 / at.dof * np.linalg.inv(at.xvx)
    np.testing.assert_allclose(fit.beta_cov, expected, rtol=1e-7)
    # The standard error of the difference of two coefficients needs the covariance.
    difference = np.array([0.0, 1.0, -1.0])
    assert np.sqrt(difference @ fit.beta_cov @ difference) == pytest.approx(
        np.sqrt(difference @ expected @ difference), rel=1e-7
    )
    assert fit_lmm(y, groups, intercept=False).beta_cov.shape == (0, 0)


def test_the_search_uses_the_gradient_and_needs_few_evaluations(
    example_residuals: pd.DataFrame,
) -> None:
    """The search takes its steps from the slope of the criterion, which takes far
    fewer evaluations than a search that only compares values of it (10 against about
    50 here). test_matches_lme4 checks where this fit ends."""
    y, groups = fit_inputs(example_residuals, "PGA", True)
    fit = fit_lmm(y, groups)
    assert fit.converged
    assert fit.n_evals <= 15


@pytest.mark.parametrize(
    ("data", "setting", "value"),
    [
        ("PGA", "NEWTON_MAX_STEPS", 0),
        ("no_event_effect", "NEWTON_MAX_STEPS", 0),
        ("PGA", "NEWTON_MAX_JUMP", 0.0),
    ],
)
def test_the_search_without_derivatives_finishes_what_the_gradient_search_cannot(
    example_residuals: pd.DataFrame,
    lme4_fits: dict[tuple[str, bool, bool], Lme4Fit],
    monkeypatch: pytest.MonkeyPatch,
    data: str,
    setting: str,
    value: float,
) -> None:
    """If the gradient search cannot confirm that it has arrived, the search that only
    compares values of the criterion takes over from where it stopped. Here that is
    forced, by allowing the confirmation no steps, or no jump of any length."""
    y, groups = fit_inputs(example_residuals, data, True)
    usual = fit_lmm(y, groups)
    monkeypatch.setattr(f"mera.lmm.{setting}", value)
    fallback = fit_lmm(y, groups)
    assert fallback.converged
    assert fallback.n_evals > usual.n_evals
    assert_matches_lme4(fallback, lme4_fits[data, True, True], groups)
    # where the fit is singular, both report exactly zero
    np.testing.assert_array_equal(fallback.theta == 0.0, usual.theta == 0.0)


class Bowl:
    """Stands in for the engine's model, with a criterion that is a smooth bowl in omega:
    ``lowest`` plus the sum of ``steepness * (cosh(omega - best) - 1)``, which is lowest
    at ``best``.

    The tests give every level one record, for which omega is ``log(1 + theta^2)``.
    A theta above ``refuse_above`` is refused with the error that the engine raises
    where its arithmetic fails.
    """

    def __init__(
        self,
        best: np.ndarray,
        steepness: np.ndarray,
        refuse_above: float = np.inf,
        lowest: float = 0.0,
    ) -> None:
        self.best = best
        self.steepness = steepness
        self.refuse_above = refuse_above
        self.lowest = lowest
        self.refused = 0
        self.tried: list[list[float]] = []
        self.calls_without_slope = 0

    def deviance_and_gradient(self, theta: list[float]) -> tuple[float, np.ndarray]:
        self.tried.append(theta)
        if max(theta) > self.refuse_above:
            self.refused += 1
            raise RuntimeError("Cholesky factorisation failed: refused for the test")
        omega = np.log1p(np.square(theta))
        bowl = np.sum(self.steepness * (np.cosh(omega - self.best) - 1.0))
        slope_in_omega = self.steepness * np.sinh(omega - self.best)
        # the engine's gradient is with respect to theta squared
        return float(self.lowest + bowl), slope_in_omega / np.exp(omega)

    def deviance(self, theta: list[float]) -> float:
        self.calls_without_slope += 1
        return self.deviance_and_gradient(theta)[0]


def search(model: Any, start: np.ndarray) -> tuple[np.ndarray, int, str | None]:
    """The search on a stand-in for the engine's model, from the omega ``start`` to the
    omega where it ends: for two factors of 30 and 12 levels with one record each, for
    which omega is ``log(1 + theta^2)``."""
    one_record_per_level = [np.ones(30), np.ones(12)]
    theta, n_evals, failure = _search(
        model, np.sqrt(np.expm1(start)), one_record_per_level
    )
    return np.log1p(np.square(theta)), n_evals, failure


def test_confirming_a_short_jump_takes_one_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a short Newton jump the Hessian is not measured again, because it cannot
    have changed: one evaluation of the slope at the new point confirms the optimum.

    The search starts a ten-thousandth away from the minimum of a bowl, and the first
    stage is given no steps, so that the evaluations of the second can be counted: one
    at the start, two for the Hessian, and one after the jump.
    """
    best = np.array([0.6, 1.1])
    monkeypatch.setattr("mera.lmm.SCORING_MAX_STEPS", 0)
    model = Bowl(best, steepness=np.array([3.0, 5.0]))
    omega, n_evals, failure = search(model, best + 1e-4)
    assert failure is None
    np.testing.assert_allclose(omega, best, atol=1e-9)
    assert n_evals == 4


def test_the_search_backs_away_from_a_theta_that_cannot_be_evaluated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where the engine's arithmetic fails, it raises an error. For a theta that the
    search only tried on its way, that is no reason to give up the fit: such a theta is
    treated as worse than any other, and the search goes on from the others.

    Here the downhill search of the third stage is made to step that far. The stages
    before it are given no steps, so it starts 2 from the minimum with no measured
    curvature to go by, and its first step is allowed to be long: it lands at an omega
    of about 8, where theta is 60 and refused.
    """
    best = np.array([3.0, 3.0])
    monkeypatch.setattr("mera.lmm.SCORING_MAX_STEPS", 0)
    monkeypatch.setattr("mera.lmm.NEWTON_MAX_STEPS", 0)
    monkeypatch.setattr("mera.lmm.DOWNHILL_FIRST_STEP", 8.0)
    model = Bowl(best, steepness=np.array([60.0, 24.0]), refuse_above=10.0)
    omega, _, failure = search(model, best - 2.0)
    assert model.refused > 0
    assert failure is None
    np.testing.assert_allclose(omega, best, atol=1e-4)


def test_the_downhill_search_takes_no_long_first_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same search as in the test above, with the first step of the downhill search
    as it is set: it changes no omega by more than DOWNHILL_FIRST_STEP, so it stays far
    from the thetas that are refused there."""
    best = np.array([3.0, 3.0])
    monkeypatch.setattr("mera.lmm.SCORING_MAX_STEPS", 0)
    monkeypatch.setattr("mera.lmm.NEWTON_MAX_STEPS", 0)
    model = Bowl(best, steepness=np.array([60.0, 24.0]), refuse_above=10.0)
    omega, _, failure = search(model, best - 2.0)
    assert model.refused == 0
    assert failure is None
    np.testing.assert_allclose(omega, best, atol=1e-4)


def test_newtons_method_gives_way_where_it_cannot_measure_the_curvature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Newton's method measures how the criterion curves by evaluating it a little
    further on in each omega. If that cannot be evaluated, the search goes on by the
    downhill search, which here leads away from where theta is refused."""
    best = np.array([1.0, 1.0])
    start = np.array([2.0, 1.0])
    monkeypatch.setattr("mera.lmm.SCORING_MAX_STEPS", 0)
    # refused from just above the start: halfway to where Newton's method evaluates
    just_above = float(np.sqrt(np.expm1(start[0] + NEWTON_DIFFERENCE / 2)))
    model = Bowl(best, steepness=np.array([60.0, 24.0]), refuse_above=just_above)
    omega, _, failure = search(model, start)
    assert model.refused > 0
    assert failure is None
    np.testing.assert_allclose(omega, best, atol=1e-6)


def test_a_search_that_ends_against_refused_thetas_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the criterion is still falling where it can no longer be evaluated, the last
    theta that could be is not the answer. Here the minimum of the bowl is at a theta
    of 4.4, and every theta above 4 is refused."""
    best = np.array([3.0, 3.0])
    monkeypatch.setattr("mera.lmm.SCORING_MAX_STEPS", 0)
    model = Bowl(best, steepness=np.array([60.0, 24.0]), refuse_above=4.0)
    with pytest.raises(ValueError, match="can no longer be evaluated") as raised:
        search(model, best - 0.4)
    assert model.refused > 0
    assert "could not be evaluated, the last at [" in raised.value.__notes__[0]
    # the engine's own message is kept, as the cause of this error
    assert "Cholesky factorisation failed" in str(raised.value.__cause__)


def test_the_downhill_search_crosses_a_nearly_flat_valley(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where the criterion hardly changes with a theta (as it does for a factor of a few
    levels whose levels each hold a whole group of another factor's), its slope is tiny
    far from the minimum too. The downhill search took a first step in proportion to
    the slope, which lowered the criterion by so little that it stopped at once, and the
    slow search without the slope had to walk the whole way (150 evaluations for one
    such fit). It now stretches each omega by the curvature that Newton's method has
    just measured there, which makes its first step about as long as the way to the
    minimum.

    The bowl here is that shallow in its first omega, and the search starts 4 away from
    the minimum in it, too far for Newton's method.
    """
    best = np.array([5.0, 3.0])
    monkeypatch.setattr("mera.lmm.SCORING_MAX_STEPS", 0)
    model = Bowl(best, steepness=np.array([1e-4, 50.0]), lowest=1000.0)
    omega, n_evals, failure = search(model, best - [4.0, 0.0])
    assert failure is None
    assert model.calls_without_slope == 0
    np.testing.assert_allclose(omega, best, atol=1e-5)
    assert n_evals <= 40


# Settings that end the search in each of its stages, for a start too far from the
# minimum for Newton's method: as they are (stage 2 confirms after stage 3), with no
# Newton jumps allowed (stage 4 finishes), and with none of any length (the same, after
# Newton's method has measured the curvature each time).
ENDS_IN_EACH_STAGE = [
    {"SCORING_MAX_STEPS": 0},
    {"SCORING_MAX_STEPS": 0, "NEWTON_MAX_STEPS": 0},
    {"SCORING_MAX_STEPS": 0, "NEWTON_MAX_JUMP": 0.0},
]


@pytest.mark.parametrize("settings", ENDS_IN_EACH_STAGE)
def test_the_search_evaluates_no_theta_twice(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, float]
) -> None:
    """A stage starts where the one before it stopped, and the criterion there is
    known. On large data an evaluation takes seconds, so it is not repeated, whichever
    stages the search goes through."""
    for setting, value in settings.items():
        monkeypatch.setattr(f"mera.lmm.{setting}", value)
    best = np.array([3.0, 3.0])
    model = Bowl(best, steepness=np.array([60.0, 24.0]))
    _, n_evals, _ = search(model, best - 2.0)
    assert n_evals == len(model.tried)
    assert len({tuple(theta) for theta in model.tried}) == len(model.tried)


def test_the_note_of_a_search_says_which_thetas_were_not_evaluated() -> None:
    """The note on an error lists the first and the last thetas of a long search. A
    theta that could not be evaluated is what the reader most needs, wherever it came:
    the note counts them and gives the last."""
    tried: list[tuple[np.ndarray, float | None]] = [
        (np.array([1.0 + i, 2.0]), 100.0 - i) for i in range(30)
    ]
    tried[10] = (np.array([123.0, 0.5]), None)
    note = _note_of(tried)
    assert note.startswith("the search tried theta = [1, 2] (criterion 100.000000)")
    assert "[30, 2] (criterion 71.000000)" in note
    assert "1 of the 30 could not be evaluated, the last at [123, 0.5]" in note
    # and nothing is said of it when every theta was evaluated
    assert "could not be evaluated" not in _note_of(tried[:10])


@pytest.mark.parametrize("limit", [1, 2, 5, 9])
def test_the_search_stops_at_the_limit_on_evaluations(
    monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    """Whichever stage the search is in when it has used its evaluations, it stops there,
    says so, and returns the best omega it has seen."""
    best = np.array([3.0, 3.0])
    monkeypatch.setattr("mera.lmm.SCORING_MAX_STEPS", 0)
    monkeypatch.setattr("mera.lmm.MAX_EVALUATIONS", limit)
    model = Bowl(best, steepness=np.array([60.0, 24.0]))
    start = best - 2.0
    omega, n_evals, failure = search(model, start)
    assert n_evals == limit
    assert failure == "the maximum number of evaluations was reached"
    # no further from the minimum than the start
    assert np.all(np.abs(omega - best) <= np.abs(start - best))


def test_the_search_does_not_jump_where_the_criterion_does_not_curve_upwards() -> None:
    """Newton's method finds where the slope is zero, which is a minimum only if the
    criterion curves upwards there. A criterion that is the same everywhere does not:
    the jump is not calculated, and the search without the slope takes over."""
    start = np.full(2, np.log(2.0))
    model = Bowl(start, steepness=np.zeros(2), lowest=1.0)
    omega, n_evals, failure = search(model, start)
    assert failure is None
    assert model.calls_without_slope > 0
    assert n_evals > model.calls_without_slope
    np.testing.assert_allclose(omega, start, atol=0.2)
