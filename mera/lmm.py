"""Fits one linear mixed model: the statistics behind :func:`mera.run_mera`.

A linear mixed model with *crossed random intercepts* describes each observation as::

    y = fixed effects + (term of its level in factor 1) + ... + residual

For ground-motion residuals this is ``residual = bias + event term + site term +
remaining residual``. The *grouping factors* are the events and the sites, each event and
each site is a *level*, and *crossed* means that any event may be recorded at any site.
In the notation of the R package lme4, the model is ``y ~ 1 + (1|event) + (1|site)``,
where ``1`` stands for the bias and ``(1|event)`` for "a term for each event".

A word of warning about "residual". In this module, as in lme4, the *residual* is what
the model leaves over: mera's remaining residual. The response ``y`` that mera fits
happens to be a ground-motion residual itself, but here it is just called the response.

:func:`fit_lmm` estimates the bias, the standard deviation of each factor's terms, the
standard deviation of the residual and the terms themselves, by restricted maximum
likelihood (REML). The method is lme4's (Bates et al. 2015, *Journal of Statistical
Software* 67(1)), and has four steps:

1. Turn the labels of each grouping factor into integer codes.
2. Hand the data to the Rust engine (:mod:`mera._lmm`), which can then compute the REML
   criterion for any ``theta``. ``theta`` has one value per grouping factor: the standard
   deviation of that factor's terms divided by the standard deviation of the residual.
   The criterion measures how well a ``theta`` fits the data, smaller being better.
3. Search for the ``theta`` with the smallest criterion. The engine also returns the
   slope of the criterion (its gradient), which tells the search which way to go and
   how far, so that it needs about eight evaluations. (lme4 searches without the
   slope, with the optimiser BOBYQA, and takes 30 to 40 on the example data.)
4. Ask the engine for all the estimates at that ``theta``.

Where to read more:

- ``docs/mixed_effects_maths.md`` derives the mathematics step by step.
- ``mera/example/maths_walkthrough.py`` repeats the calculation in plain numpy.
- ``docs/adding_models.md`` describes how to fit other models.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.optimize import Bounds, minimize

from mera import _lmm

# The settings of the search for theta, which _search carries out in up to four stages.
# The lengths are in the optimiser's variable: omega = log(1 + m theta^2) for each
# grouping factor, where m is the mean number of records of its levels (see section 3
# of fit_lmm). A small step in omega is the same relative change of 1 + m theta^2
# anywhere.
#
# Stage 1 takes scoring steps. Each goes to where the slope of the criterion would be
# zero if every grouping factor were the only one in the model. That gets close to the
# optimum from far away without going past it, but the last part of the way the steps
# shorten only slowly. So there are at most SCORING_MAX_STEPS of them, and they stop
# earlier once the next would change no omega by more than SCORING_DONE.
SCORING_MAX_STEPS = 6
SCORING_DONE = 0.01
# Stage 2 finishes the search with Newton's method, which jumps to where the slope would
# be zero if it kept changing at its present rate. It measures that rate by shifting
# each omega by NEWTON_DIFFERENCE. The search has arrived when the jump is shorter than
# NEWTON_DONE. A jump up to NEWTON_TRUSTED_JUMP long is taken as it is. A longer one is
# kept only if the criterion is lower where it lands. A jump longer than
# NEWTON_MAX_JUMP, or no arrival within NEWTON_MAX_STEPS jumps, means that the search is
# still too far from the optimum for this to work. After a jump shorter than
# NEWTON_SAME_HESSIAN the rate is not measured again, because over so short a distance
# it cannot have changed by more than about a part in a hundred. The next jump then
# falls short by about a hundredth of its own length, and the one after it makes that
# up. Measuring the rate again would take an evaluation for each factor, where another
# jump takes one. (Stage 1 stops within SCORING_DONE of where its next step would go,
# so the first jump of stage 2 is usually shorter than this.)
NEWTON_DIFFERENCE = 1e-5
NEWTON_DONE = 1e-6
NEWTON_TRUSTED_JUMP = 0.1
NEWTON_MAX_JUMP = 0.5
NEWTON_MAX_STEPS = 6
NEWTON_SAME_HESSIAN = 0.01
# Stage 3 is used only if stage 2 cannot confirm the optimum. It follows the slope of
# the criterion downhill (scipy's L-BFGS-B) from where the search stands, and stage 2
# is then tried again. Its first step changes no omega by more than
# DOWNHILL_FIRST_STEP, and the later ones are as long as what it has learnt about the
# criterion by then suggests. It stops when a step lowers the criterion by less than
# the fraction DOWNHILL_FTOL of its value. A much smaller fraction would keep it going
# until its steps changed the criterion by less than the rounding of the arithmetic,
# where it cannot tell downhill from uphill and wastes evaluations finding that out.
# Where the criterion is nearly flat, one step can lower it by that little while the
# optimum is still far off. So stages 3 and 2 are repeated, up to DOWNHILL_MAX_ROUNDS
# times, for as long as a round of the two still moves the search by more than
# NEWTON_TRUSTED_JUMP.
DOWNHILL_FIRST_STEP = 0.5
DOWNHILL_MAX_ROUNDS = 5
DOWNHILL_FTOL = 1e-9
# Stage 4 is the last resort, if stage 2 cannot confirm the optimum then either: a
# search that compares values of the criterion and needs no slope (scipy's COBYQA). It
# starts with steps of FALLBACK_TR_RADIUS, shortens them as it closes in, and stops
# once they are shorter than FINAL_TR_RADIUS.
FALLBACK_TR_RADIUS = 0.1
FINAL_TR_RADIUS = 1e-8
# A theta below this is reported as exactly zero, a singular fit: it is where lme4
# draws the same line. (In omega that is 1e-8 or more, and FINAL_TR_RADIUS must not be
# larger, or stage 4 could not tell such a theta from zero.)
SINGULAR_THETA = 1e-4
# The search gives up, and fit_lmm warns, after this many evaluations of the criterion.
# A fit normally takes about 8.
MAX_EVALUATIONS = 1000
# The largest theta that the search considers: a random-effect standard deviation ten
# thousand times that of the residuals. A search that ends there is refused, because it
# was still going up: the model explains the response almost exactly, as it does for
# synthetic data made without noise. Nothing is then left to estimate the residual
# standard deviation from, and theta would grow until the arithmetic failed.
MAX_THETA = 1e4
# The largest omega that the search considers, which is a lower limit on theta than
# MAX_THETA for a factor whose levels have more than ten records. The engine finds some
# of its numbers as the difference of two that agree in their first log10(1 + m theta^2)
# digits, and exp(omega) is 1 + m theta^2: at this omega, nine of the sixteen digits of
# its arithmetic are gone. Against the exact answers for balanced designs, theta was
# then still good to five digits with 30 events and to six or more with 100. Ten times
# further on it was wrong in its second digit for some designs, in fits reported as
# converged. With 10,000 records per level the limit is a theta of 316, a hundred times
# anything in ground-motion residuals.
MAX_OMEGA = float(np.log(1e9))
# The end of the message of a fit that is refused for that reason.
NO_RESIDUAL_LEFT = (
    "the grouping factors and fixed effects explain the response almost exactly, which "
    "leaves too little residual variation to fit the model (synthetic data made without "
    "noise does this, and so does a response far from zero in a model with no "
    "intercept)"
)


@dataclass(frozen=True)
class LmmFit:
    """Results of :func:`fit_lmm`.

    The names are lme4's. Where :func:`mera.run_mera` reports a quantity under a
    ground-motion name, that name is given in square brackets, for
    ``groups = [event ids, site ids]``.

    Attributes
    ----------
    levels : list of np.ndarray
        Sorted string labels of each grouping factor: ``levels[0]`` holds the distinct
        event ids and ``levels[1]`` the distinct site ids. They are the labels of the
        observations that are in the factor.
    theta : np.ndarray
        Random-effect standard deviations relative to ``sigma``, one per factor. A value
        of exactly 0 is a *singular fit*: the data show no variation between the levels
        of that factor beyond what the residual explains, so all its terms are 0.
    sigma : float
        Residual standard deviation [``phi_w``]. This is not the total standard
        deviation, which mera's outputs also call sigma.
    beta : np.ndarray
        Fixed effects: the intercept [``bias``] if one was fitted, then the coefficient
        of each covariate, in the order of their columns. Empty if there are neither.
    beta_se : np.ndarray
        Standard errors of ``beta`` [``bias_std_err``].
    beta_cov : np.ndarray
        Covariance matrix of ``beta`` (lme4's ``vcov``), with a row and a column per
        fixed effect. Its diagonal holds the squares of ``beta_se``. The other entries
        are needed for the standard error of a combination of coefficients: that of
        the difference of the first two covariates' is
        ``sqrt(c @ beta_cov @ c)`` with ``c = [0, 1, -1, 0, ...]``.
    ranef : list of np.ndarray
        Conditional modes (BLUPs) of each factor's random effects, aligned with
        ``levels``: ``ranef[0][i]`` is the term of event ``levels[0][i]`` [the event
        terms, then the site terms].
    condsd : list of np.ndarray
        Conditional standard deviations of the random effects (conditional on ``beta``):
        how uncertain each term in ``ranef`` is, given the data.
    fitted : np.ndarray
        Fitted values, fixed plus random effects, one per observation. The fixed part
        includes the covariates' trends.
    resid : np.ndarray
        ``y - fitted`` [the remaining residuals].
    deviance : float
        REML criterion (or -2 log-likelihood for ML) at the optimum, as lme4 defines it.
    converged : bool
        Whether the optimiser reported convergence.
    n_evals : int
        Number of criterion evaluations by the optimiser.
    """

    levels: list[np.ndarray]
    theta: np.ndarray
    sigma: float
    beta: np.ndarray
    beta_se: np.ndarray
    beta_cov: np.ndarray
    ranef: list[np.ndarray]
    condsd: list[np.ndarray]
    fitted: np.ndarray
    resid: np.ndarray
    deviance: float
    converged: bool
    n_evals: int

    @property
    def sd(self) -> np.ndarray:
        """Random-effect standard deviations, one per factor [``tau``, ``phi_S2S``].

        Returns
        -------
        np.ndarray
            ``theta * sigma``.
        """
        return self.theta * self.sigma


def fit_lmm(
    y: npt.ArrayLike,
    groups: Sequence[npt.ArrayLike],
    intercept: bool = True,
    reml: bool = True,
    name: str | None = None,
    covariates: npt.ArrayLike | None = None,
    start: npt.ArrayLike | None = None,
) -> LmmFit:
    """Fits a linear mixed model with crossed random intercepts.

    Parameters
    ----------
    y : array-like
        Response, one value per observation.
    groups : sequence of array-like
        One array of labels per grouping factor (e.g. event ids, site ids), each with one
        label per observation. Labels are compared as strings. In a numpy masked array,
        the masked observations have no level in that factor and get no term from it:
        see :func:`split_by_class`.
    intercept : bool, default True
        Whether to fit a fixed intercept (mera's bias).
    reml : bool, default True
        Restricted maximum likelihood (as lme4's default) or maximum likelihood.
    name : str, optional
        What is being fitted (e.g. "IM PGA"), named in the warning if the optimiser does
        not converge and in a note on any error. (An error raised during the search has
        a second note, of the thetas that the search tried.)
    covariates : array-like, optional
        More fixed effects: a column per covariate (such as magnitude, or the logarithm
        of Vs30) and a row per observation, or a single covariate as a vector. Each gets
        a coefficient in ``beta``, after the intercept.
    start : array-like, optional
        Where the search for ``theta`` starts: one value per grouping factor. The
        default is 1 for every factor, as in lme4. See the notes for what it is good
        for. (A value beyond the limit of the search for its factor is taken as that
        limit: see the notes on precision.)

    Returns
    -------
    LmmFit
        The fitted model.

    Raises
    ------
    ValueError
        If the inputs are invalid (NaN or infinite values, missing group labels,
        mismatched lengths, no grouping factor, a constant response), if a grouping
        factor has a single level or as many levels as observations (designs lme4 also
        refuses), if the fixed effects are collinear (one is an exact combination of
        the others, as a covariate and the same covariate plus a constant are when there
        is an intercept), or if ``start`` is not one finite, non-negative value per
        grouping factor, none above ten thousand.

        Also if the model explains the response exactly, or almost, as it does for
        synthetic data made without noise. No residual is then left to estimate
        ``sigma`` from, and ``theta`` grows until it meets the limit of the search (see
        the notes on precision), or until the engine can no longer evaluate the
        criterion. The message says so, and names the limit.
    RuntimeError
        If a matrix factorisation fails in the engine at the ``theta`` where the search
        starts. This is not expected for inputs that pass the checks above. (At a very
        large ``theta``, on data with many records per level, the engine's arithmetic
        runs out of digits and a factorisation fails. A search that only tried such a
        ``theta`` on its way goes on without it.)

    Warns
    -----
    RuntimeWarning
        If the optimiser stops without converging. The fit is still returned, with
        ``converged`` False.

    Notes
    -----
    Any number of grouping factors can be given, not only events and sites, and a
    grouping factor can be given a separate standard deviation for each class of its
    levels (:func:`split_by_class`): see ``docs/adding_models.md``.

    Labels are compared as strings, so ``1`` and ``"1"`` are the same level, while ``1``
    and ``1.0`` are different ones (``"1"`` and ``"1.0"``).

    The fit is done on an equivalent, better-conditioned form of the fixed effects
    (orthonormal combinations of their columns) and on ``y`` less its least-squares fit
    on them, and the estimates are turned back afterwards. This changes no result, and
    keeps the fit accurate however large the mean of ``y`` or of a covariate is compared
    with its spread, and however alike two covariates are.

    The search steps towards the optimum by the slope of the criterion, then jumps to
    it by Newton's method, which also confirms that it has arrived (see ``_search``). It
    needs about eight evaluations of the criterion, each with its slope, which costs two
    to three times as much as the criterion alone. That holds from 5,000 records to
    millions.

    The result does not depend on ``start``, to the precision of the search, and the
    number of evaluations depends on it only a little. From the ``theta`` of a fit of
    similar data, as in a bootstrap, the search saves an evaluation (seven against
    eight on the example data, from a ``theta`` 10% off), because most of them go on
    confirming the optimum, wherever the search starts. Only a start at the optimum
    itself saves more (it takes three). A second fit from a different ``start`` is a
    way of checking the first: both should end at the same ``theta``.

    Fits can run in several threads at once (with
    ``concurrent.futures.ThreadPoolExecutor``, for example), because the engine releases
    Python's global interpreter lock while it calculates. With four threads, four fits
    of 150,000 records took about a third of the time they take one after another, and
    so did 200 fits of 5,000 records. ``docs/adding_models.md`` has an example.

    Subtracting a typical value from a covariate (magnitude less 6, say) makes the
    intercept the mean at that value rather than at zero, and changes nothing else.
    ``docs/adding_models.md`` has more advice on covariates, and on comparing models
    with and without one.

    The arithmetic loses precision when a random-effect standard deviation is far
    larger than the residual standard deviation, and the more so the more records each
    level has: what counts is the number of records per level times ``theta`` squared.
    The search therefore goes no further than a thousand million for that product
    (``MAX_OMEGA``), or than a ``theta`` of ten thousand (``MAX_THETA``) if that comes
    first, and a fit that ends there is refused (see Raises). With 100 records per level
    the limit is a ``theta`` of 3,162, and with 10,000 records per level it is 316.
    Ground-motion residuals are nowhere near it: their ``theta`` is seldom above 2.

    Up to the limit the fit is still accurate. Against the exact answers for balanced
    designs, ``theta`` at the limit was good to five digits with 30 events and to six or
    more with 100 or more, and at a tenth of that product to six digits and to seven or
    more. A fit takes more evaluations there, up to about 40.

    ``theta`` is also large when the mean of ``y`` is far from zero and no fixed effect
    can absorb it (with neither an intercept nor covariates, say), because the random
    effects then have to account for it. Such a fit loses precision in the same way,
    and is refused in the same way if it meets the limit.

    Examples
    --------
    Three events, each recorded at the same three sites:

    >>> import numpy as np
    >>> from mera.lmm import fit_lmm
    >>> events = np.repeat(["e1", "e2", "e3"], 3)
    >>> sites = np.tile(["s1", "s2", "s3"], 3)
    >>> y = np.array([0.5, 0.9, 0.1, -0.2, 0.4, -0.5, 0.3, 0.6, -0.1])
    >>> fit = fit_lmm(y, [events, sites])
    >>> bias = fit.beta[0]
    >>> tau, phi_s2s = fit.sd
    >>> phi_w = fit.sigma
    >>> event_terms = dict(zip(fit.levels[0], fit.ranef[0]))
    >>> site_terms = dict(zip(fit.levels[1], fit.ranef[1]))
    """
    with _noted(name):
        # ---- 1. Check the inputs and turn the labels into codes ----
        y = np.asarray(y, dtype=float)
        if y.ndim != 1:
            raise ValueError(f"y must be one-dimensional, got shape {y.shape}")
        # For each grouping factor: its distinct labels (the levels), the code of each
        # observation, which is the position of its label among the levels, and the
        # number of observations of each level.
        levels, codes, level_sizes = [], [], []
        for k, group in enumerate(groups):
            # A numpy masked array marks the observations that have no level in this
            # factor, as split_by_class makes them. in_factor is True for the others:
            # for every observation, if the labels are an ordinary array.
            in_factor = ~np.ma.getmaskarray(group)
            labels = np.ma.getdata(group)
            if labels.shape != y.shape:
                raise ValueError(
                    f"each grouping factor needs one label per observation ({y.size}), "
                    f"got shape {labels.shape}"
                )
            # level holds the distinct labels as strings, sorted, and code_in_factor
            # the position of each observation's label in that list. For the labels
            # ["b", "a", "b"], level is ["a", "b"] and code_in_factor is [1, 0, 1].
            level, code_in_factor = _encode_labels(labels[in_factor])
            # Otherwise every missing id would become one shared level called "nan"/"None".
            if np.any(code_in_factor < 0):
                raise ValueError(
                    f"grouping factor {k} has missing labels (NaN or None); "
                    "drop or label those observations first"
                )
            # An observation that is not in the factor keeps the code -1, "no level".
            code = np.full(y.size, -1, dtype=np.int64)
            code[in_factor] = code_in_factor
            # As lme4: a single level cannot be separated from the intercept / residual,
            # and as many levels as observations cannot be separated from the residual.
            if level.size < 2:
                found = "only one level" if level.size == 1 else "no levels"
                raise ValueError(
                    f"grouping factor {k} has {found}; each grouping factor needs "
                    "more than one level"
                )
            if level.size >= y.size:
                raise ValueError(
                    f"grouping factor {k} has {level.size} levels for {y.size} "
                    "observations; each grouping factor needs fewer levels than "
                    "observations"
                )
            levels.append(level)
            codes.append(code)
            # (bincount counts how often each code occurs: [1, 0, 1] gives [1, 2])
            sizes = np.bincount(code_in_factor, minlength=level.size)
            level_sizes.append(sizes.astype(float))

        # ---- 2. The fixed effects, and the engine ----
        # x is the fixed-effects matrix X: a row per observation and a column per fixed
        # effect. A column of ones is the intercept, because it adds the same constant
        # (beta[0], the bias) to every observation. Without an intercept x has no
        # columns. Each covariate is one more column, with its own coefficient in beta.
        x = np.ones((y.size, int(intercept)))
        if covariates is not None:
            extra = np.asarray(covariates, dtype=float)
            if extra.ndim == 1:
                extra = extra[:, np.newaxis]  # a single covariate, given as a vector
            if extra.ndim != 2:
                raise ValueError(
                    f"covariates must be at most two-dimensional, got shape {extra.shape}"
                )
            if extra.shape[0] != y.size:
                raise ValueError(
                    f"covariates need one row per observation ({y.size}), "
                    f"got shape {extra.shape}"
                )
            x = np.column_stack([x, extra])
        if not (np.all(np.isfinite(y)) and np.all(np.isfinite(x))):
            raise ValueError("y or the covariates contain NaN or infinite values")

        # The engine is not given x and y themselves, but a tidier pair that describes
        # the same model, so that its arithmetic stays accurate whatever the scales of
        # the covariates and of y.
        #
        # In place of x it gets q, whose columns are combinations of the columns of x
        # that have length 1 and are at right angles to each other ("orthonormal"). Any
        # trend that the columns of x can describe, the columns of q can describe as
        # well, so the fitted values are the same. But the columns of q cannot be nearly
        # alike, as a covariate with a large mean and the column of ones are, which is
        # what costs digits. numpy's QR decomposition finds q, and the triangular matrix
        # r that turns q back into x: x / lengths = q @ r.
        #
        # In place of y it gets what an ordinary regression of y on the fixed effects,
        # ignoring the groups, leaves over (y less its mean, with only an intercept).
        # The engine finds a sum of squares by subtraction, which loses digits when the
        # mean of y, or its trend with a covariate, is far larger than its spread.
        #
        # gamma denotes the coefficients of the columns of q, and beta those of x. They
        # describe the same trend, q @ gamma = x @ beta, so beta = from_gamma @ gamma
        # with the matrix from_gamma below.
        n_fixed = x.shape[1]
        gamma_start = np.zeros(n_fixed)  # the regression's part of gamma
        from_gamma = np.zeros((n_fixed, n_fixed))
        log_det_change = 0.0
        q = x
        if n_fixed > 0:
            # Each column is scaled to length 1 first, so that nothing below depends on
            # the units of the covariates.
            lengths = np.linalg.norm(x, axis=0)
            if np.all(lengths > 0.0):
                q, r = np.linalg.qr(x / lengths)
                # An entry on the diagonal of r is how much of a column of x is not a
                # combination of the columns before it.
                independent = np.abs(np.diag(r))
            else:
                independent = lengths
            # If a column is a combination of the others, to within rounding, their
            # coefficients cannot be told apart.
            if independent.min() <= max(x.shape) * np.finfo(float).eps:
                raise ValueError(
                    "the fixed effects are collinear: one column (the intercept or a "
                    "covariate) is a combination of the others"
                )
            from_gamma = np.linalg.inv(r) / lengths[:, np.newaxis]
            gamma_start = q.T @ y
            # log|X'V^-1X|, a term of the REML criterion, is larger for x than for q by
            # this constant. It does not depend on theta, so the search is unaffected.
            log_det_change = 2.0 * np.log(independent * lengths).sum()
        # Creating the model reduces the data to sums per level, once. After that,
        # model.deviance(theta) is the criterion at any theta.
        n_levels = [level.size for level in levels]
        model = _lmm.CrossedModel(codes, n_levels, y - q @ gamma_start, q, reml=reml)
        n_factors = len(codes)

        # ---- 3. Search for the theta with the smallest criterion ----
        # The search is not over theta itself, but over
        #
        #     omega = log(1 + m theta^2)
        #
        # for each factor, where m is the mean number of records of the factor's levels
        # (section 7 of docs/mixed_effects_maths.md). The mean of a level's m records
        # has m times less noise than one record, so m theta^2 is how much larger the
        # variance of the factor's terms is than the noise in what the data say about
        # one of them. There are three reasons for searching over omega.
        #
        # Near zero, omega is m theta^2. The criterion depends on theta only through
        # theta^2, so plotted against theta it is always flat (its slope is zero) at
        # theta_k = 0, and a search can stop on that flat spot even when the criterion
        # is lower at a small positive theta_k. Plotted against theta^2 there is no flat
        # spot: if the best value is zero, the criterion rises from there, and the
        # search, which never steps outside its bounds, stops on the bound (a singular
        # fit, theta_k = 0, as in lme4).
        #
        # For large theta, omega is 2 log(theta) plus a constant. A search works best
        # if a step of one length changes the criterion by a similar amount wherever it
        # is taken. That holds for log(theta). Against theta^2 the criterion becomes so
        # flat that, from theta of about 50, a search stopped short of the optimum.
        #
        # The m puts the change from the one behaviour to the other where the criterion
        # has it: at m theta^2 of about 1. With thousands of records per level that is
        # at a theta of a few hundredths. Without the m (omega = log(1 + theta^2), which
        # is right for one record per level), a step that suited theta = 1 was hundreds
        # of times too long at theta = 0.2, and a search of millions of records leapt
        # to theta = 0 and to the limit, where its arithmetic failed.
        #
        # Only _search deals in omega: it is given the theta to start from and returns
        # the best one. For m it needs the number of records of each level
        # (level_sizes, from section 1).
        if start is None:
            theta_start = np.ones(n_factors)  # as lme4 starts
        else:
            theta_start = np.asarray(start, dtype=float)
        if theta_start.shape != (n_factors,):
            raise ValueError(
                f"start needs one value of theta per grouping factor ({n_factors}), "
                f"got shape {theta_start.shape}"
            )
        in_range = (theta_start >= 0.0) & (theta_start <= MAX_THETA)
        if not np.all(np.isfinite(theta_start) & in_range):
            raise ValueError(
                f"start must be finite, not negative and at most {MAX_THETA:g}, "
                f"got {theta_start}"
            )
        theta, n_evals, failure = _search(model, theta_start, level_sizes)
        # A theta below SINGULAR_THETA is not told apart from none (lme4 draws the same
        # line for a singular fit).
        theta[theta < SINGULAR_THETA] = 0.0
        if failure is not None:
            subject = f" for {name}" if name is not None else ""
            warnings.warn(
                f"The mixed-effects optimiser did not converge{subject}: {failure}",
                RuntimeWarning,
                stacklevel=2,
            )

        # ---- 4. The estimates at that theta ----
        out = model.fit_at(theta.tolist())
        # The engine's fixed effects are the coefficients of q, less the regression's
        # part. Turn them, and their covariance matrix, into those of x.
        gamma = out["beta"] + gamma_start
        beta = from_gamma @ gamma
        beta_cov = from_gamma @ out["beta_cov"] @ from_gamma.T
        # The engine returns the random effects of all factors in one array: those of
        # the first factor's levels, then the second's. Cut it back into one array per
        # factor, each aligned with that factor's levels.
        splits = np.cumsum([level.size for level in levels])[:-1]
        ranef = np.split(out["ranef"], splits)
        condsd = np.split(out["condsd"], splits)
        # Fitted values: the fixed effects plus, for each factor, the term of the
        # observation's level. b[code[has_level]] looks up that term for every
        # observation that has a level in the factor.
        fitted = q @ gamma  # the same as x @ beta, computed more accurately
        for b, code in zip(ranef, codes):
            has_level = code >= 0
            fitted[has_level] += b[code[has_level]]
        return LmmFit(
            levels=levels,
            theta=theta,
            sigma=float(out["sigma"]),
            beta=beta,
            beta_se=np.sqrt(np.diag(beta_cov)),
            beta_cov=beta_cov,
            ranef=ranef,
            condsd=condsd,
            fitted=fitted,
            resid=y - fitted,
            deviance=float(out["deviance"]) + (log_det_change if reml else 0.0),
            converged=failure is None,
            n_evals=n_evals,
        )


def split_by_class(
    labels: npt.ArrayLike, classes: npt.ArrayLike
) -> list[np.ma.MaskedArray]:
    """Splits a grouping factor into one factor per class of its levels.

    Fitted with one grouping factor for the sites, a model gives the site terms one
    standard deviation. Fitted with the factors that this function returns, it gives
    the site terms of each class (of site conditions, say) a standard deviation of
    their own::

        fit = fit_lmm(y, [events, *split_by_class(sites, site_class)])
        tau, *phi_s2s_of_each_class = fit.sd

    Each of the returned factors holds the labels of one class. The observations of the
    other classes are masked in it: they have no level in that factor, and get no term
    from it.

    Parameters
    ----------
    labels : array-like
        The labels of the grouping factor (e.g. the site ids), one per observation.
    classes : array-like
        The class of each observation's label (e.g. the class of its site), one per
        observation. Classes are compared as strings.

    Returns
    -------
    list of np.ma.MaskedArray
        One array of labels per class, in the sorted order of the classes, which is
        that of ``np.unique(np.asarray(classes).astype(str))``.

    Raises
    ------
    ValueError
        If ``classes`` does not have one class per label, or has missing values.

    Notes
    -----
    The classes usually also differ in their mean, which the model has to be told about
    separately, with an indicator covariate for every class but one: see
    ``docs/adding_models.md``.

    A class needs at least two levels, as every grouping factor does.

    Examples
    --------
    >>> import numpy as np
    >>> from mera.lmm import split_by_class
    >>> sites = np.array(["s1", "s2", "s3", "s1"])
    >>> site_class = np.array(["rock", "soil", "rock", "rock"])
    >>> rock, soil = split_by_class(sites, site_class)
    >>> rock.tolist()
    ['s1', None, 's3', 's1']
    >>> soil.tolist()
    [None, 's2', None, None]
    """
    labels = np.asarray(labels)
    classes = np.asarray(classes)
    if classes.shape != labels.shape:
        raise ValueError(
            f"classes needs one class per label ({labels.shape}), got shape "
            f"{classes.shape}"
        )
    if np.any(pd.isna(classes)):
        raise ValueError("classes has missing values (NaN or None)")
    classes = classes.astype(str)
    # In a masked array, True in the mask marks an entry as absent: here, the labels of
    # the observations that are not of this class.
    return [
        np.ma.masked_array(labels, mask=classes != name) for name in np.unique(classes)
    ]


def _encode_labels(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Finds the levels of a grouping factor and the code of each label.

    The result is that of ``np.unique(labels.astype(str), return_inverse=True)``, found
    faster where possible, and with missing labels set apart.

    Parameters
    ----------
    labels : np.ndarray
        The labels, one per observation.

    Returns
    -------
    levels : np.ndarray
        The distinct labels as strings, sorted.
    codes : np.ndarray
        For each label, the position of its string in ``levels``, as int64. A missing
        label (NaN or None) has the code -1.
    """
    # Turning every label into a string and sorting them all is the slow way: for a
    # million records it takes about a second. If equal labels always have equal
    # strings, it is enough to find the distinct labels (pd.factorize does this with a
    # hash table, without sorting) and to turn only those into strings and sort them.
    # That holds for whole numbers, booleans, dates and strings. It does not hold for
    # an array of mixed objects, where 1 and 1.0 are equal but "1" and "1.0" are not,
    # nor for floating-point numbers, where 0.0 and -0.0 are equal.
    is_strings = labels.dtype == object and pd.api.types.infer_dtype(labels) == "string"
    if is_strings or labels.dtype.kind in "iubUM":
        # first_codes numbers the distinct labels in the order they first appear (-1
        # for a missing label), and position[j] is where the j-th of them is in levels.
        first_codes, distinct = pd.factorize(labels)
        levels, position = np.unique(
            np.asarray(distinct).astype(str), return_inverse=True
        )
        codes = np.full(labels.size, -1, dtype=np.int64)
        present = first_codes >= 0
        codes[present] = position[first_codes[present]]
        return levels, codes
    present = ~pd.isna(labels)
    levels, codes_present = np.unique(labels[present].astype(str), return_inverse=True)
    codes = np.full(labels.size, -1, dtype=np.int64)
    codes[present] = codes_present
    return levels, codes


class _OutOfEvaluationsError(Exception):
    """Raised inside the search when it has used MAX_EVALUATIONS evaluations."""


# What the stages of the search are given to evaluate the criterion with. Both take
# omega. _Slope returns the criterion and its slope in each omega, or None where the
# engine cannot evaluate the criterion. _Value returns the criterion alone, or a value
# worse than any found so far where it cannot be evaluated.
_Slope = Callable[[np.ndarray], tuple[float, np.ndarray] | None]
_Value = Callable[[np.ndarray], float]


def _search(
    model: _lmm.CrossedModel,
    theta_start: np.ndarray,
    level_sizes: Sequence[np.ndarray],
) -> tuple[np.ndarray, int, str | None]:
    """Searches for the theta with the smallest criterion.

    The search is over omega = log(1 + m theta^2) for each grouping factor, where m is
    the mean number of records of its levels (see section 3 of fit_lmm). Everything
    inside this function and the stages is in terms of omega.

    The search has up to four stages, whose settings are at the top of this file. The
    first steps towards the optimum from wherever it starts, and the second jumps to it
    by Newton's method, which also tells whether the search had arrived. Where it
    cannot confirm that, a search that follows the slope downhill takes over, and
    Newton's method is tried again. If that fails too, which is rare, a slower search
    that needs no slope finishes the work.

    Where the engine's arithmetic fails, it raises a RuntimeError. That happens only
    at a theta far from any sensible answer, on large data. For a theta that the search
    merely tried on its way, it is no reason to give up: the stages treat such a theta
    as worse than any other, and go on.

    Parameters
    ----------
    model : _lmm.CrossedModel
        The engine's model, which evaluates the criterion and its gradient.
    theta_start : np.ndarray
        Where to start: a theta for each grouping factor, from 0 to MAX_THETA. One
        beyond the limit of the search for its factor is taken as that limit.
    level_sizes : sequence of np.ndarray
        For each grouping factor, the number of records of each of its levels.

    Returns
    -------
    theta : np.ndarray
        The best theta found.
    n_evals : int
        The number of evaluations of the criterion, with or without its gradient.
    failure : str or None
        Why the search stopped without converging, None if it converged.

    Raises
    ------
    ValueError
        If the search ends at the limit on theta, or where the criterion can no longer
        be evaluated: the model explains the response almost exactly.
    RuntimeError
        If the engine cannot evaluate the criterion where the search starts.
    """
    records = np.array([sizes.mean() for sizes in level_sizes])  # m of each factor
    # The upper limit of each omega: that of theta, as an omega, or MAX_OMEGA if that
    # is lower. The lower limit is 0, where theta is 0.
    omega_max = np.minimum(_omega_from(MAX_THETA, records), MAX_OMEGA)
    # (a start beyond the limit of its factor begins at the limit)
    omega_start = np.minimum(_omega_from(theta_start, records), omega_max)
    # Every theta at which the criterion was asked for, and the criterion there (None
    # where the engine refused). Its length is the number of evaluations.
    tried: list[tuple[np.ndarray, float | None]] = []
    # the lowest criterion found so far, and where
    best: tuple[float, np.ndarray] = (np.inf, omega_start)
    # The criterion at every omega where it was found, with its slope (empty if only
    # the criterion was asked for). A stage starts where the one before it stopped, and
    # must not pay for that evaluation again.
    known: dict[bytes, tuple[float, np.ndarray]] = {}
    # the engine's error at the last theta that it could not evaluate
    refusal: RuntimeError | None = None

    def evaluate(
        omega: np.ndarray, with_slope: bool
    ) -> tuple[float, np.ndarray] | None:
        """The criterion at omega, with its slope in each omega if asked for.

        Parameters
        ----------
        omega : np.ndarray
            ``log(1 + m theta^2)`` for each grouping factor.
        with_slope : bool
            Whether to compute the slope as well, which takes two to three times as
            long.

        Returns
        -------
        tuple of float and np.ndarray, or None
            The criterion and its derivative with respect to each omega (empty if not
            asked for). None if the engine cannot evaluate the criterion at this omega.

        Raises
        ------
        _OutOfEvaluationsError
            If the search has used its evaluations.
        RuntimeError
            If the engine cannot evaluate the criterion at the first omega of the search.
        """
        nonlocal best, refusal
        key = omega.tobytes()
        if key in known and (known[key][1].size > 0 or not with_slope):
            return known[key]
        if len(tried) >= MAX_EVALUATIONS:
            raise _OutOfEvaluationsError
        theta = _theta_from(omega, records)
        gradient = np.empty(0)
        try:
            if with_slope:
                value, slope_in_theta2 = model.deviance_and_gradient(theta.tolist())
                # The engine's slope is with respect to theta^2 = (exp(omega) - 1) / m,
                # which changes exp(omega) / m times as fast as omega.
                gradient = np.exp(omega) / records * np.asarray(slope_in_theta2)
            else:
                value = model.deviance(theta.tolist())
        except RuntimeError as error:
            tried.append((theta, None))
            if len(tried) == 1:
                # where the search starts: there is nowhere to back away to
                raise
            refusal = error
            return None
        tried.append((theta, value))
        if value < best[0]:
            best = (value, omega.copy())
        known[key] = (value, gradient)
        return value, gradient

    def worse_than_any() -> float:
        """A value for an omega at which the criterion cannot be evaluated.

        Returns
        -------
        float
            The largest criterion found so far, plus the spread of those found (or 1,
            if that is larger): enough for any search to turn away from it.
        """
        found = [criterion for _, criterion in tried if criterion is not None]
        return max(found) + max(max(found) - min(found), 1.0)

    # (partial fixes an argument of a function: slope(omega) is evaluate(omega, True))
    slope = partial(evaluate, with_slope=True)

    def value(omega: np.ndarray) -> float:
        """The criterion alone at omega, for stage 4: see ``evaluate``.

        Parameters
        ----------
        omega : np.ndarray
            ``log(1 + m theta^2)`` for each grouping factor.

        Returns
        -------
        float
            The criterion, or a value worse than any found so far where it cannot be
            evaluated.
        """
        result = evaluate(omega, with_slope=False)
        return worse_than_any() if result is None else result[0]

    try:
        # ---- Stage 1: scoring steps ----
        omega = _scoring_steps(slope, omega_start, omega_max, records, level_sizes)
        # ---- Stage 2: Newton's method ----
        omega, confirmed, curvatures = _newton(slope, omega, omega_max)
        # ---- Stage 3: downhill along the slope, then Newton's method again ----
        for _ in range(DOWNHILL_MAX_ROUNDS):
            if confirmed:
                break
            before = omega
            omega = _downhill(
                slope, worse_than_any, omega, omega_max, level_sizes, curvatures
            )
            omega, confirmed, curvatures = _newton(slope, omega, omega_max)
            # A round that hardly moved the search will not be improved on by another.
            if np.abs(omega - before).max() <= NEWTON_TRUSTED_JUMP:
                break
        failure = None
        if not confirmed:
            # ---- Stage 4: without the slope ----
            n_before = len(tried)
            omega, failure = _without_slope(value, omega, omega_max)
            # If this last search met a theta that cannot be evaluated, it ended among
            # thetas where the arithmetic has run out of digits, and the criterion
            # there is not to be relied on: nothing confirms the theta that it returns.
            if any(criterion is None for _, criterion in tried[n_before:]):
                raise ValueError(
                    "the search for theta ended where the criterion can no longer be "
                    f"evaluated: {NO_RESIDUAL_LEFT}"
                ) from refusal
        # A search that ends at the upper limit was stopped on its way up: see
        # MAX_THETA. (It ends within rounding of the limit, hence the small allowance.)
        at_limit = omega >= omega_max - 1e-4
        if np.any(at_limit):
            # each such factor, with the theta that is its limit
            limits = _theta_from(omega_max, records)
            factors = [f"{k} ({limits[k]:.4g})" for k in np.flatnonzero(at_limit)]
            raise ValueError(
                "theta reached the limit of the search for grouping factor "
                f"{', '.join(factors)}: {NO_RESIDUAL_LEFT}"
            )
    except _OutOfEvaluationsError:
        failure = "the maximum number of evaluations was reached"
        return _theta_from(best[1], records), len(tried), failure
    except (ValueError, RuntimeError) as error:
        # The thetas that the search tried say how it came to fail, which matters most
        # for data that only the person reporting the error can see.
        if tried:
            error.add_note(_note_of(tried))
        raise
    return _theta_from(omega, records), len(tried), failure


def _scoring_steps(
    slope: _Slope,
    omega: np.ndarray,
    omega_max: np.ndarray,
    records: np.ndarray,
    level_sizes: Sequence[np.ndarray],
) -> np.ndarray:
    """Stage 1 of the search: steps towards the optimum from wherever the search starts.

    If a grouping factor were the only one in the model, and all its levels had ``m``
    records, the slope of the criterion in its ``theta^2`` would be

        levels * (1 / v - v_best / v^2),    with v = theta^2 + 1 / m,

    which is zero at ``v = v_best``. Given the slope at any ``v``, that equation gives
    ``v_best`` at once: ``v - slope * v^2 / levels``. With levels of different sizes,
    ``levels / v^2`` becomes a sum over the levels, one term for each with its own
    ``m`` (statisticians call this sum the information about ``theta^2``, and the step a
    Fisher scoring step). A step of this kind is taken for every factor at once.

    The factors of a real model are not alone: what one explains, another cannot. So a
    step does not land on the optimum, but it gets most of the way there from any
    distance, and it cannot overshoot wildly, because it is the exact answer to a
    question close to the real one. The next step corrects it. The steps stop when the
    next would be short (Newton's method is then within reach), when a step does not
    lower the criterion, or after SCORING_MAX_STEPS of them.

    Parameters
    ----------
    slope : callable
        Returns the criterion at an omega and its slope in each omega, or None.
    omega : np.ndarray
        Where to start.
    omega_max : np.ndarray
        The upper limit of each omega.
    records : np.ndarray
        ``m`` for each grouping factor: the mean number of records of its levels.
    level_sizes : sequence of np.ndarray
        For each grouping factor, the number of records of each of its levels.

    Returns
    -------
    np.ndarray
        The omega where the steps stopped.
    """
    # (the search starts here, where a failure of the engine is raised, so not None)
    value, gradient = cast("tuple[float, np.ndarray]", slope(omega))
    for _ in range(SCORING_MAX_STEPS):
        theta2 = np.expm1(omega) / records
        # back to the slope in theta^2: d theta^2 / d omega = exp(omega) / m
        slope_in_theta2 = gradient * records / np.exp(omega)
        # the sum over the levels of 1 / (theta^2 + 1 / m)^2, with each level's own m
        information = np.array(
            [
                np.sum(1.0 / np.square(t2 + 1.0 / sizes))
                for t2, sizes in zip(theta2, level_sizes)
            ]
        )
        # (a step below theta = 0 stops there)
        stepped = np.maximum(theta2 - slope_in_theta2 / information, 0.0)
        proposal = np.minimum(np.log1p(records * stepped), omega_max)
        if np.abs(proposal - omega).max() <= SCORING_DONE:
            break
        result = slope(proposal)
        # A step to where the criterion cannot be evaluated, or is no lower, is not
        # taken: the later stages go on from here.
        if result is None or not result[0] < value:
            break
        omega = proposal
        value, gradient = result
    return omega


def _newton(
    slope: _Slope, omega: np.ndarray, omega_max: np.ndarray
) -> tuple[np.ndarray, bool, np.ndarray]:
    """Stage 2 of the search: jumps to the optimum by Newton's method, if it is near.

    Each jump goes to where the slope would be zero if it kept changing at the rate
    measured where the search stands. Close to the optimum a jump lands almost exactly
    on it, and the next jump is then too short to matter: that is how the stage knows
    that the search has arrived. From further away the jumps cannot be trusted, and the
    stage gives up, leaving the search to another one.

    Parameters
    ----------
    slope : callable
        Returns the criterion at an omega and its slope in each omega, or None.
    omega : np.ndarray
        Where the search stands.
    omega_max : np.ndarray
        The upper limit of each omega.

    Returns
    -------
    omega : np.ndarray
        Where the search stands now.
    confirmed : bool
        Whether that is the optimum.
    curvatures : np.ndarray
        How sharply the criterion curves in each omega, as last measured: the diagonal
        of the Hessian. Not a number for an omega in which it was not measured.
    """
    # (the criterion is known where the search stands, so this is not None)
    value, gradient = cast("tuple[float, np.ndarray]", slope(omega))
    # The Hessian (see below), the omegas that were free when it was measured, and the
    # length of the jump made since then. Nothing has been measured yet.
    hessian = np.empty((0, 0))
    measured_free = np.empty(0, dtype=np.intp)
    length = np.inf
    curvatures = np.full(omega.size, np.nan)
    for _ in range(NEWTON_MAX_STEPS):
        # An omega on a bound stays there if the criterion rises away from the bound.
        # That is the case of a singular fit: omega = 0 with a positive slope.
        held = ((omega <= 0.0) & (gradient > 0.0)) | (
            (omega >= omega_max) & (gradient < 0.0)
        )
        free = np.flatnonzero(~held)
        if free.size == 0:
            # every omega is held on a bound, so there is nowhere better to go
            return omega, True, curvatures
        # The Hessian: how fast each slope changes with each of the free omegas, from
        # the change of the gradient when one omega is shifted a little. That takes an
        # evaluation per free omega, so the one measured before the last jump is kept
        # if that jump was short and the same omegas are free.
        same_free = np.array_equal(free, measured_free)
        if length > NEWTON_SAME_HESSIAN or not same_free:
            hessian = np.empty((free.size, free.size))
            for column, j in enumerate(free):
                shifted = omega.copy()
                shifted[j] += NEWTON_DIFFERENCE
                result = slope(shifted)
                if result is None:
                    return omega, False, curvatures
                hessian[:, column] = (result[1][free] - gradient[free]) / (
                    NEWTON_DIFFERENCE
                )
            hessian = (hessian + hessian.T) / 2  # it is symmetric, but for rounding
            measured_free = free
            curvatures[free] = np.diag(hessian)
        # At a minimum the criterion curves upwards in every direction, which makes the
        # Hessian positive definite: the Cholesky factorisation fails if it is not.
        try:
            np.linalg.cholesky(hessian)
        except np.linalg.LinAlgError:
            return omega, False, curvatures
        # The jump that would bring every free slope to zero.
        landing = omega.copy()
        landing[free] -= np.linalg.solve(hessian, gradient[free])
        length = np.abs(landing - omega).max()  # the largest change of any omega
        # A long jump, or one that would leave the bounds, is not made: the Hessian
        # only describes the criterion close to where it was measured.
        if length > NEWTON_MAX_JUMP or np.any((landing < 0.0) | (landing > omega_max)):
            return omega, False, curvatures
        # A jump this short means that the search had already arrived.
        if length <= NEWTON_DONE:
            return landing, True, curvatures
        # The slope where the jump lands, for the next one. A jump of middling length
        # is kept only if the criterion is lower there. (A short one is not asked
        # that, because so near the optimum the criterion differs by less than its
        # rounding.) Nor is a jump to where the criterion cannot be evaluated.
        result = slope(landing)
        if result is None or (length > NEWTON_TRUSTED_JUMP and not result[0] < value):
            return omega, False, curvatures
        omega = landing
        value, gradient = result
    return omega, False, curvatures


def _downhill(
    slope: _Slope,
    worse_than_any: Callable[[], float],
    omega: np.ndarray,
    omega_max: np.ndarray,
    level_sizes: Sequence[np.ndarray],
    curvatures: np.ndarray,
) -> np.ndarray:
    """Stage 3 of the search: follows the slope of the criterion downhill (L-BFGS-B).

    L-BFGS-B starts by assuming that the criterion curves equally in every variable,
    and learns the real curvatures as it goes. Its first step is minus the gradient,
    which is the right length only if every curvature is 1. So each omega is stretched
    by the square root of its curvature, which makes them all 1 to begin with.

    The curvatures are those that stage 2 has just measured, where it did. Elsewhere
    the number of levels of the factor stands in: the criterion curves in the omega of a
    factor roughly in proportion to it (each level adds its own bit of information
    about the factor's standard deviation). That is a good guess for most data, but it
    can be far too large where a factor has little to say (a factor of a few levels
    whose levels each hold a whole group of another factor's, for one). The first step
    is then far too short and lowers the criterion by so little that L-BFGS-B takes it
    for having arrived.

    A first step that would change an omega by more than DOWNHILL_FIRST_STEP is
    shortened to that, by handing L-BFGS-B the criterion multiplied by a constant. That
    changes neither where the minimum is nor when the search stops, which goes by the
    fraction by which the criterion falls.

    Parameters
    ----------
    slope : callable
        Returns the criterion at an omega and its slope in each omega, or None.
    worse_than_any : callable
        Returns the value to give an omega at which the criterion cannot be evaluated.
    omega : np.ndarray
        Where the search stands.
    omega_max : np.ndarray
        The upper limit of each omega.
    level_sizes : sequence of np.ndarray
        For each grouping factor, the number of records of each of its levels.
    curvatures : np.ndarray
        How sharply the criterion curves in each omega, where stage 2 measured it, and
        not a number elsewhere.

    Returns
    -------
    np.ndarray
        The omega where the search stands now.
    """
    n_levels = np.array([float(sizes.size) for sizes in level_sizes])
    # (a curvature that is not a number is not above zero either)
    stretch = np.sqrt(np.where(curvatures > 0.0, curvatures, n_levels))
    start = omega * stretch
    # (the criterion is known where the search stands, so this is not None)
    start_value, start_gradient = cast("tuple[float, np.ndarray]", slope(omega))
    # A step of minus the gradient of the stretched variables changes each omega by its
    # slope over stretch^2. Multiplying the criterion by `scale` shortens the largest
    # of those changes to DOWNHILL_FIRST_STEP, if it is longer.
    largest = np.abs(start_gradient / stretch**2).max()
    scale = min(1.0, DOWNHILL_FIRST_STEP / largest) if largest > 0.0 else 1.0

    def stretched(v: np.ndarray) -> tuple[float, np.ndarray]:
        """The scaled criterion and its slope, in the stretched variables.

        Parameters
        ----------
        v : np.ndarray
            ``omega * stretch`` for each grouping factor.

        Returns
        -------
        value : float
            The criterion times ``scale``.
        gradient : np.ndarray
            Its derivative with respect to each stretched variable.
        """
        if np.array_equal(v, start):
            return scale * start_value, scale * start_gradient / stretch
        # (clip: dividing by the stretch can leave an omega one rounding step past a
        # bound)
        result = slope(np.clip(v / stretch, 0.0, omega_max))
        if result is None:
            # Nothing is known about the slope here. With none, and a value worse than
            # any other, the search shortens its step and tries again nearer by.
            return scale * worse_than_any(), np.zeros(v.size)
        return scale * result[0], scale * result[1] / stretch

    result = minimize(
        stretched,
        start,
        jac=True,  # the function returns the gradient as well as the value
        method="L-BFGS-B",
        bounds=Bounds(0.0, omega_max * stretch),
        # gtol is a second stopping rule, on the size of the slope. It is switched off,
        # because the slope has no natural scale: it grows with the data.
        options={"ftol": DOWNHILL_FTOL, "gtol": 0.0},
    )
    # Where it ended, back in terms of omega. (If it did not move, that is where it
    # started, exactly. Otherwise it is an omega that `stretched` asked for, computed
    # the same way, so the criterion there is known to the next stage.)
    if np.array_equal(result.x, start):
        return omega
    return np.clip(result.x / stretch, 0.0, omega_max)


def _without_slope(
    value: _Value, omega: np.ndarray, omega_max: np.ndarray
) -> tuple[np.ndarray, str | None]:
    """Stage 4 of the search: compares values of the criterion, without its slope (COBYQA).

    Parameters
    ----------
    value : callable
        Returns the criterion at an omega, or a value worse than any found so far where
        it cannot be evaluated.
    omega : np.ndarray
        Where the search stands.
    omega_max : np.ndarray
        The upper limit of each omega.

    Returns
    -------
    omega : np.ndarray
        Where the search ended.
    failure : str or None
        Why it stopped without converging, None if it converged.
    """
    result = minimize(
        value,
        omega,
        method="COBYQA",
        bounds=Bounds(0.0, omega_max),
        options={
            "initial_tr_radius": FALLBACK_TR_RADIUS,
            "final_tr_radius": FINAL_TR_RADIUS,
        },
    )
    return result.x, None if result.success else str(result.message)


def _note_of(tried: Sequence[tuple[np.ndarray, float | None]]) -> str:
    """Describes the evaluations of a search, for a note on the error that ended it.

    Parameters
    ----------
    tried : sequence of (np.ndarray, float or None)
        Every theta at which the criterion was asked for, in order, and the criterion
        there: None where the engine could not evaluate it.

    Returns
    -------
    str
        The thetas and criteria: the first few and the last few, if there are many,
        then how many could not be evaluated and the last of those.
    """
    shown = []
    refused = []
    for theta, criterion in tried:
        at = "[" + ", ".join(f"{t:.6g}" for t in theta) + "]"
        if criterion is None:
            refused.append(at)
        found = "not evaluated" if criterion is None else f"criterion {criterion:.6f}"
        shown.append(f"{at} ({found})")
    if len(shown) > 12:
        shown = [*shown[:3], f"... {len(shown) - 10} more ...", *shown[-7:]]
    note = "the search tried theta = " + ", ".join(shown)
    if refused:
        note += (
            f"; {len(refused)} of the {len(tried)} could not be evaluated, the last "
            f"at {refused[-1]}"
        )
    return note


def _omega_from(theta: npt.ArrayLike, records: np.ndarray) -> np.ndarray:
    """Converts theta to the optimiser's variables.

    Parameters
    ----------
    theta : array-like
        ``theta`` for each grouping factor, or one value for all of them.
    records : np.ndarray
        ``m`` for each grouping factor: the mean number of records of its levels.

    Returns
    -------
    np.ndarray
        ``log(1 + m theta^2)`` for each grouping factor.
    """
    # log1p(x) is log(1 + x), computed accurately for small x.
    return np.log1p(records * np.square(theta))


def _theta_from(omega: np.ndarray, records: np.ndarray) -> np.ndarray:
    """Converts the optimiser's variables to theta.

    Parameters
    ----------
    omega : np.ndarray
        ``log(1 + m theta^2)`` for each grouping factor.
    records : np.ndarray
        ``m`` for each grouping factor: the mean number of records of its levels.

    Returns
    -------
    np.ndarray
        ``theta`` for each grouping factor.
    """
    # expm1(omega) is exp(omega) - 1, computed accurately for small omega.
    return np.sqrt(np.expm1(omega) / records)


@contextmanager
def _noted(name: str | None) -> Generator[None]:
    """Notes ``name`` on any ValueError or RuntimeError raised in the block.

    The note is shown under the error's message, so that an error in one of many fits
    says which fit it was.

    Parameters
    ----------
    name : str or None
        What is being fitted; nothing is noted if None.

    Yields
    ------
    None
        Control, for the body of the ``with`` block.
    """
    try:
        yield
    except (ValueError, RuntimeError) as error:
        if name is not None:
            error.add_note(f"while fitting {name}")
        raise
