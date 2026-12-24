# RV methods

`REGISTRY[name](spectrum, regions, cfg, *, executor=None, rng) -> MethodResult`. Each method returns one measurement per region, combined by random effects in `_common.finish`. The module docstrings hold the equations; this file holds the decisions.

## What each does
- `template_fit`: per window, σ-weighted least squares of polynomial × Doppler-shifted broadened template; the polynomial is solved exactly at each trial velocity. The most precise method at low R.
- `ccf`: cross-correlation with the same templates; Monte Carlo errors, scaled for template mismatch.
- `linecentre`: line profiles against NIST rest wavelengths. It uses no template, so it is the independent check. `shape_correction` (off by default) makes it model-dependent.
- `telluric_ref`: the star against the telluric lines in the same stretch of spectrum, so the wavelength-solution error and the slit offset cancel. Needs the telluric model and input that is not telluric-corrected.
- `forward_mcmc` (`forward.py`): pixel-level posterior of RV and vsini; slow, for high R and several epochs fitted together.
- `lsd`: least-squares deconvolution to a mean line profile; needs the many lines of a high-R spectrum.
- `binary.py` is a one- against two-template test (ΔBIC), not an RV method. `guidance.py` words the refit advice.

Defaults by resolving power (`config.method_advice`): below 4500 `template_fit`, `ccf`, `linecentre` with vsini held at 0, because rotation is unresolved; 4500-20 000 `template_fit` with free vsini and `ccf`; above 20 000 `template_fit` with free vsini and `telluric_ref`.

## Decisions and reasons
- **Own pixels.** Data are never resampled: resampling correlates the noise and adds smoothing which the template does not share.
- **Joint velocity first** (`joint_velocity`). A short segment of a high-R spectrum holds few lines and locks on to chance matches, so all segments first find one velocity and each is refined within ±3 resolution elements of it. The best must stand 5σ (Δχ² = 25) above the runner-up, else `NoVelocityError`. A MAD-based σ was rejected because pure noise passed it. It applies only where that range is at most a quarter of the search range (R above about 7200 for ±500 km/s).
- **The joint velocity uses the star's rotation.** An unrotated template slides inside a fast rotator's blended lines and every segment is then confined near a wrong velocity (2M1807+5015, 73.6 km/s: 10 km/s off in IGRINS H). `template_fit` repeats the search with the median vsini of its first fits when the windows agree on one between c/R and `vsini_max`; `pipeline._run_methods` runs it first and hands the vsini to `ccf` and `telluric_ref`.
- **Each candidate template is scored with its own best vsini.** Scoring without rotation makes a rotating star prefer templates of too high log g, whose broader lines mimic rotation.
- **vsini near 0** leaves χ² flat in vsini, so the joint covariance is not positive definite. The vsini error is then NaN and the RV error comes from the fixed-vsini curvature; the window is kept, not failed.
- **One template per star** (`star.fix`, called by the pipeline before any method). Teff, log g and [M/H] are fitted once, to the full non-telluric spans of all epochs, within `TEFF_WINDOW` of the prior; every method then gets a config pinned to that grid point and fits only the velocity (and vsini). A method given several templates raises. Choosing again in the RV windows sent GTC stars of 2000-2900 K to 3000-3200 K on the Na I doublet alone. `templates.teff_prior_err` marks a measured Teff: nothing is fitted. NewEra's best Teff for late M dwarfs is about 350 K above the spectral type's, so with a low-R spectrum (only the Na I window) the RV depends on how close to the prior the template is held.
- **Lines no grid models are masked** (`mask_unmodelled`) over the whole RV search range, instead of dropping the window: some grids carry no Li, Rb or Cs opacity.
- **Li I 6710 is no template window.** The grids keep full lithium, most field dwarfs have none, and the fit then locks on noise hundreds of km/s away.
- **Regions must agree** (`reject_outliers`). With three or more, a region beyond 5σ of the others is dropped (leave-one-out, since an outlier inflates the scatter it is judged by). With two that disagree nothing says which is right, so both go and the method has no RV. Fewer than three regions is not a cut-off: the RV is kept and `results.few_regions_note` tells the user.
- **Methods must agree** (`pipeline.methods_verdict`). No RV is adopted when methods differ by more than 3 resolution elements, or when one finds a velocity and another searched the same data and found none. A method which could not run says nothing. No RV is better than one forced from bad data.
- **`sys_template` is the RV change for one Teff grid step about the star's template**, or for the error of a measured Teff (`_common.teff_neighbours`), on the windows all fits share. Differences between grids are a diagnostic only: they are a choice of physics, not a measurement error. Grids are never pooled into one.
- **No BT-Settl below 4000 K** (`config.GRID_ORDER`). Its H2O lines are 2-8 km/s blue in H and K; its CO and atomic lines are not, so this is the line list and not an air/vacuum error. SAND shares the fault. PHOENIX NewEra comes first for M dwarfs and must be offered without BT-Settl, because χ² sometimes picks the biased grid. BT-Settl remains the grid when no Teff is known (`REGIME_GRID`).
- **Except L dwarfs in optical spectra below R 4500** (`config.LOW_R_OPTICAL_L`, prior 1500-2300 K): BT-Settl-CIFIST without its Na I 8185/8197 window (`templates.BLENDED_LINES`). Diamondback has no Rb or Cs, cloud-free Elf Owl fits too hot. The mask follows the Teff prior, not the candidate templates, so the pinned refits of `sys_template` use the same windows as the main fit. Tested at R 2602 only; late M stay on NewEra, which fits them better.
- **Speed.** `Template.crop` limits each trial convolution to its segment; without it a free-vsini fit of a long echelle spectrum re-convolves the whole template at every trial.
- When judging a result read the per-region RVs, not only the combined one.
