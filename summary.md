# Rust engine failure on a large dataset: cause and fix

Branch `replace-r-with-rust` at fac3b06. All changes are working-tree changes, exported to `../fix.patch`. Nothing is committed.

## 1. Issue and fix

### Symptom

`fit_lmm` (via `run_mera`) on the full set (550 events, 104,258 sites, 6,807,846 rows) fails for `pSA_0.5` with:

`Cholesky factorisation failed: X'V^-1X is not positive definite: ...`

The unpatched fit fails after 6 criterion evaluations, at about 11 s. The full `pSA_5.0` fit works. The first 200 events fail for `pSA_5.0` (but not for `pSA_0.5`), so the failure is not limited to the full set.

### Root cause

The engine finds X'V^-1X by subtraction: `M = [y X]'[y X] - R'A^-1R` (`crates/mera_lmm/src/model.rs:421`, Cholesky of the X block at `model.rs:428`). Both terms come from sums in `crates/mera_lmm/src/design.rs:267-280` (unpatched). These are plain running sums over every row. Over 6.8M rows they lose about `n * eps` of the total.

`fit_lmm` passes the intercept as an orthonormal column (every entry 1/sqrt(n)), so X'X must be exactly 1. Key numbers on the full set, `pSA_0.5`:

- Unpatched X'X = 0.9999999999194716, which is 8.05e-11 short of 1.
- The exact X'V^-1X at large event theta is about `sum_e n_e / (1 + theta_e^2 n_e) / n`. This is exact here because theta_site is at the 1e-7 floor.
- At theta = (1e4, 0): computed X'V^-1X = -8.05e-11, exact = 8.08e-13. The Cholesky fails.
- At theta = (1e3, 0): computed = -4.6e-13, exact = 8.08e-11. The Cholesky fails.
- At theta = (100, 0): computed = 7.998e-9, exact = 8.079e-9. That is already 1% wrong.

The optimiser reaches these thetas through stage 1 (L-BFGS-B) of `_search` in `mera/lmm.py`:

1. theta = [1, 1].
2. theta = [0, 0], a step to the lower bounds. The event gradient there is -1.9e10.
3. Backtracking to [0.75, 0.75], [0.40, 0.40], [0.2266, 0.2266].
4. theta = [1e4, 0], the box corner, where the fit fails.

The curvature pair from steps 1 to 3 is not positive (the criterion curves the wrong way in the site direction along that segment). L-BFGS-B then skips the update and takes a raw gradient step. With gradients of order 1e4 to 1e5, that step runs to the bounds.

It shows up at large sizes for three reasons:

- The summation error in X'X grows with n.
- The true ratio X'V^-1X / X'X at large event theta is about `n_events / (theta^2 n)`, which gets smaller as n grows.
- The gradient scales with n, so steps to the corners become more likely.

### Fix

`crates/mera_lmm/src/design.rs`:

- The `zt_yx` and `yx_yx` sums now use Neumaier compensated summation (lines 285 and 291). Each sum carries a second array with the rounding error of its additions. The two are added together at the end.
- `compensated_add()` at line 380 does the Neumaier step.
- The Z'Z sums are integer counts and already exact, so they are unchanged.
- New test `sums_over_many_observations_keep_their_digits` at line 528. It sums 1e6 values of 1/sqrt(1e6) and checks that X'X = 1 to within 4 eps. The test fails with plain summation and passes with the fix.

With the fix, X'X = 0.9999999999999999. X'V^-1X is then:

| theta | computed | exact |
|---|---|---|
| (100, 0) | 8.07858e-9 | 8.07891e-9 |
| (1e3, 0) | 8.020e-11 | 8.079e-11 |
| (1e4, 0) | 1.68e-13 | 8.08e-13 |

At (1e4, 0) the value is positive, so the evaluation succeeds and the line search backtracks. It is still at the precision limit of the solve, though (see section 2).

### Verification

Full set, patched:

| IM | bias | tau | phi_S2S | phi_w | evaluations | time |
|---|---|---|---|---|---|---|
| pSA_0.5 | -0.00161 | 0.13773626 | 0.04279735 | 0.22618151 | 32 | 60 s |
| pSA_5.0 | 0.01072 | 0.24542516 | 0.11423173 | 0.39395007 | 23 | 44 s |

The unpatched full `pSA_5.0` fit gives the same values to all printed digits (tau 0.24542516155693808).

Subsets, patched against unpatched:

- First 200 events, `pSA_0.5`: tau 0.15400601911 against 0.15400601916, phi_S2S equal to 1e-14, phi_w equal to 1e-14, bias differs by 3e-11, deviance by 2e-7.
- First 200 events, `pSA_5.0`: unpatched fails, patched gives tau 0.27329854, phi_S2S 0.10712875, phi_w 0.41681789.
- First 450 events, both IMs: tau agrees to about 3e-10 relative, phi_S2S and phi_w to 1e-13 or better, bias to about 1e-9.

Tests:

- `cargo test`: 22 passed, including the new test.
- pytest: 194 passed, 1 failed, in both the unpatched and the patched build. The failure is `tests/test_lmm.py::test_a_covariate_with_a_large_mean_costs_no_precision[1000000.0]`. Both builds give the same `beta[0]` (-483.70118325). The expected value is `base.beta[0] - 1e6 * sum(base.beta[1:])`, which is very sensitive to round-off. The likely cause is the environment: numpy 2.5.5 and scipy 1.18.1 from `uv pip install -e .[test]`, not the `uv.lock` versions. This was not checked.

Scale:

- Peak memory is about 3.2 GB for the full set.
- One evaluation with its gradient takes about 1.5 to 2 s on the full set.
- The compensated sums add about 1 s to the design setup (450 events: 36.3 s against 35.3 s).

## 2. Proposed hardening (not implemented)

The fix removes the cause of the negative X'V^-1X. Stage 1 of `_search` in `mera/lmm.py` (L-BFGS-B, `minimize` at line 747) still visits the box corners: theta_e = 1e4 and theta_e = 0. At theta_e = 1e4, X'V^-1X is positive but only good to a factor of about 5. A larger set could still fail there. Two optional changes to stage 1 would address this.

### Option 1: treat a failed evaluation as a bad point

What it changes: `stretched()` (line 704) catches the engine's `RuntimeError` at a trial point. It returns a bad value, so the line search backtracks instead of the fit failing.

Why: a trial point that the arithmetic cannot evaluate is never the optimum, so the search should move away from it.

Caveats:

- It does not stop the corner visits. `pSA_0.5` would still take about 32 evaluations.
- Returning `inf` can make scipy's L-BFGS-B stop with `ABNORMAL_TERMINATION_IN_LNSRCH`. A large finite value with a gradient pointing back into the box is safer.
- It must not hide a genuinely exact fit (noise-free data). That case must still end in a clear error, for example through the existing `MAX_THETA` check or by re-raising if the final point fails.

### Option 2: scale the stage 1 criterion and gradient by 1/n

What it changes: `stretched()` divides the criterion and its gradient by n, the number of rows.

Why: the gradient is then of order 1 instead of up to about 1e10. The raw gradient steps that L-BFGS-B takes after a skipped curvature update then no longer run to the bounds. This addresses the cause of the corner visits.

Notes and caveats:

- It complements the existing `sqrt(n_levels)` stretch. That stretch balances the two directions against each other. The 1/n scaling sets the overall size of the gradient.
- `ftol` (`GRADIENT_SEARCH_FTOL`, line 63) is relative, so it is unchanged.
- `gtol=1e-10` (line 757) is absolute. After scaling it could start to act and stop stage 1 early. Check this.
- Stages 2 (Newton) and 3 (COBYQA) use the unscaled criterion and are unaffected. The final results should change only at the tolerance of the search.

### Recommendation

Use Option 2 as the fix for the cause. Add Option 1 only if you also want a safety net. Both change how the optimiser behaves. Before merging either, test it against the branch tests and against the subset and full-set values in section 1.

## 3. Files

All paths are relative to the workspace `/Users/claudy/.claude/jobs/696a5822/tmp/mera_rust_debug/`.

- `fix.patch`: the fix and its test (`git diff` of this clone).
- `scratch/patched.txt` and `scratch/unpatched.txt`: subset and full-set fit outputs, patched and unpatched.
- `scratch/repro.py`: full-set fit that logs every theta tried.
- `scratch/point.py`: evaluates the criterion at fixed thetas and prints the exact event-only X'V^-1X.
- `scratch/subset.py`: fits both IMs on the first N events.
- `scratch/large_mean.py`: reproduces the pre-existing pytest failure.
- `event_query.parquet`: the test data.
