# Wavelength zero points

`wavelength_correction.measure` measures the zero points of a spectrum and `star_sky_term` gives the star's error term. Neither changes a wavelength.

## Modules
- `sky_zeropoint.py`: OH emission lines give the wavelength solution's own offset. The sky fills the slit, so it cannot see where the star sits.
- `telluric_zeropoint.py`: telluric absorption is imprinted on the starlight, so it gives the star's own offset, slit centring included. It also measures R (used by `resolution.py`).
- `slit.py`: prior on the star's position across the slit, as a velocity. `dar.py`: atmospheric refraction across the slit, which makes that offset depend on wavelength.
- `telluric.py`, `telluric_build.py`: the HITRAN transmission model, built by the user with `rvfitter templates telluric --build`.

## Decisions and reasons
- **Measured, never applied.** On the GTC sample the sky correction failed its pre-set physical test (`docs/methods.md`, "Sky correction on the GTC sample"). A reduction declares what it did with two separate settings, and may need both: `calibration.zero_point_tied` gives the error of a tie of the wavelengths to the sky and becomes `sys_wavezp` (replacing the measured sky-curve and arc terms); `calibration.star_sky_applied` says the star − sky offset was already applied, so the measured constant is only a check and `sys_star_sky` is `calibration.slit_prior`.
- **A measured shift left in the wavelengths is an error of the RV**: `sys_wavezp` holds its value and its uncertainty (the star's telluric shift; the sky's without one, or with `star_sky_applied`). On 59 X-shooter spectra the telluric shift predicts the RV miss (r 0.92, slope 1.08), so an error without it was too small. One beyond 3σ raises a WARNING. Tellurics that were tried and could not be measured give c/(R √12), a star anywhere in the slit (flag `telluric_unmeasured`).
- **Work in the observatory frame.** Sky and telluric lines are at rest there, so any velocity correction already in the wavelengths is undone first. If the input is corrected but the amount is unknown, the measurement is refused with a flag.
- **The star has one velocity relative to the tellurics (Δ) in all telluric nodes.** The wavelength distortion and the slit offset cancel in it. It is fitted from all nodes together, never taken from an RV, and its error is common to the nodes (`node_common`), so it does not average down. Δ is not an RV: the stellar models are wrong in the telluric bands (+25 km/s on GTC). Only `telluric_ref` (`own_star=True`) fits it per segment.
- **`sys_wavezp` is the larger of the arc RMS and the zero-point term.** The arc RMS stays the per-line RMS: dividing by √N gives far too small an error, because a self-consistent arc fit hides a distortion of the whole solution.
- **The curve error between nodes** is the smaller of the interpolated error and the best node's error with the drift added, so that one weak node cannot set the term at the RV lines.
- **Slit half-range is kept between 0.1 and 0.5 arcsec**: never better than acquisition, never worse than a guided star can be. Without the upper limit a 5 arcsec slit gives 40-50 km/s.
- **Seeing** is scaled to the airmass and by λ^-0.2 from the wavelength at which the header measured it.
- **Resolving power**: header R is usually the slit's. Absorption lines trace the star's profile and sky lines the slit's, so only absorption measures R, and it replaces a header R that differs by more than 30 per cent. `input.resolution` always wins.
- **Accuracies in `data/instruments.csv`** are one standard deviation. A documented upper bound counts as 2σ, so half of it is entered and the source says so. No source, no value: the total error is then undefined.
