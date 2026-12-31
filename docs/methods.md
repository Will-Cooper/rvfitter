# Methods and benchmark

This document records the radial-velocity (RV) techniques in rvfitter, the results on the primary benchmark, the wavelength zero-point analysis and the validation on published spectra.

## How an RV is made

![The steps from a spectrum to the adopted RV, and what changes with resolution](how_it_works.png)

![The atomic lines, where each is used and why it is left out elsewhere](lines_used.png)

`python tools/draw_rules.py` redraws both from the code.

### Which lines a star has

Line centring tries the same lines in every star; no list of spectral types or temperatures says which.
A line counts if its fit is 5σ above the photon noise, and if its depth is 4σ above the structure of the star's own spectrum around it: the scatter of depths measured in the same way at every place within 3000 km/s of the line, away from other catalogue lines, less the photon noise in it.
The second condition is needed because the TiO and VO bands of an M dwarf are deep, so at the wavelengths of Rb I and Cs I there is a significant dip that is not the line.

Table: line-centring RV of public spectra blurred to R 2602, minus that of the same star at full resolution (median ± robust scatter [km/s]; spectra more than 15 km/s off; in brackets, the spectra that keep a line RV with both conditions). No published RV enters.

| Stars | Spectra | With a list of types | 5σ above the noise only | and 4σ above its surroundings |
|---|---|---|---|---|
| M4–M7 | 52 (50) | +2.7 ± 2.2; 1 | −5.2 ± 5.7; 14 | +2.0 ± 2.6; 2 |
| M8–M9 | 83 (75) | −1.0 ± 5.9; 4 | −7.5 ± 6.5; 19 | +1.6 ± 3.8; 3 |
| L0–L2 | 96 (88) | −2.1 ± 3.8; 11 | −2.2 ± 3.9; 11 | −0.6 ± 3.5; 4 |
| L3–L9 | 36 (35) | +0.1 ± 2.8; 0 | +0.2 ± 3.4; 0 | −0.4 ± 3.2; 1 |

The 4σ was chosen on these spectra: at 3σ the medians of M dwarfs are −2 to −3 km/s; at 5σ a quarter of the M8–L2 dwarfs lose their line RV.
At full resolution the RVs with and without a list of types differ by at most 0.1 km/s in the median for M4 to L9.
The rule also refuses fits which the list let through: the K I lines at 1.52 µm do not stand out in any of the 15 IGRINS spectra where they were fitted.

## Benchmark: J1745−1640

DENIS J174534.6−164053 (Gaia DR3 4123874907297370240; L1.5; *G*\,=\,18.42 mag; parallax 50.9 mas).
It was chosen because it was the test object of Cooper et al. (2024), who validated their RVs against independent IRAF/IDL measurements of it.

### Published radial velocities

| Value [km/s] | Method | Instrument | Reference | Status |
|---|---|---|---|---|
| 28 ± 9 | Line centres (K I, Rb I, Na I, Cs I, Hα) | Magellan/MagE, *R*~4100, 2009 May 31 | Burgasser et al. 2015, ApJS 220, 18 (Table 6) | Same spectrum as below |
| 26.2 ± 1.1 | Cross-correlation against MagE RV standards | as above | Burgasser et al. 2015 | Same spectrum |
| **26.2 ± 2.3** | Adopted: CCF plus 2 km/s systematic in quadrature | as above | Burgasser et al. 2015 | **Independent** |
| 26 ± 2 | Rounded re-quote | SIMBAD | — | Re-quote |
| 36.2 ± 4.4 | Line centring | GTC/OSIRIS R2500I, 2015 Aug 4 | Cooper et al. 2024, MNRAS 534, 695 | Same spectrum as below |
| 28.8 ± 4.7 | By-eye template shift ("cross-correlation") | as above | Cooper et al. 2024 | Same spectrum |
| **32.7 ± 6.5** | Adopted | as above | Cooper et al. 2024 | **Independent** |
| 35.1 ± 4.3, 29.0 ± 3.8 | IDL Gaussian and IRAF Splot Voigt line centres | GTC/OSIRIS (IRAF reduction) | Cooper et al. 2024, appendix | Same data |

No RV was found in Gaia DR3, APOGEE DR17 (a weak check) or Hsu et al. (2024).
SIMBAD's attribution of 26 ± 2 to Hsu et al. (2021) appears to be a compilation re-quote; Hsu et al. (2021) is a T-dwarf study.

### Combination of independent measurements

The two independent measurements are 26.2 ± 2.3 and 32.7 ± 6.5 km/s.
Their inverse-variance weighted mean is 26.9 ± 2.2 km/s.
They differ by 6.5 ± 6.9 km/s (0.9σ; χ² = 0.88 for one degree of freedom), so there is no evidence of variability or binarity.

### Adopted benchmark and acceptance criterion

We adopt **26.2 ± 2.3 km/s** (Burgasser et al. 2015).
This is because it is the only precise measurement with a standard-calibrated error, and the combined value barely differs from it.
The science check is the re-reduced spectrum (`examples/gtc_osiris_rereduced/`): adopted 27.0 ± 5.8 km/s (total error 7.8 km/s; its Na I template window, in an over-corrected water band, is at 54 km/s and widens the error), in agreement with the benchmark 26.2 ± 2.3 km/s (Burgasser et al. 2015).
The results table below, from the original reduction (`examples/gtc_osiris/`), is a regression fingerprint of the code only: its arc solution is distorted, so it is not a measure of accuracy.
We compare each method with the benchmark through the difference divided by the two errors added in quadrature:
z = |RV − 26.2| / √(2.3² + σ_RV²).
Agreement is good for z ≤ 1 and acceptable for z ≤ 2; anything above 2 is investigated and explained individually.
Because a large quoted error would make z small trivially, error honesty is checked separately: the injection–recovery tests require calibrated uncertainties (pull distribution width 0.8–1.2).
`rvfitter inject` injects at −30, 0 and +30 km/s by default and summarises each RV on its own.
This is because unmodelled telluric lines inside a stellar window distort the line profiles by an amount that depends on where the shifted stellar lines fall on the fixed telluric lines, so the bias changes with RV, and can change sign, and a bias pooled over RVs, or measured at RV 0 alone, hides it; `inject --tellurics` warns when every injected RV is 0.
The main case is the Na I 8185/8197 doublet, which sits in the weak H2O 8200 band (catalogue depth 0.08, so left unmasked: masking it would remove the only usable feature of late-M dwarfs at R ~2600).
Noise-free injections of BT-Settl templates (R 2602, 7500–9900 Å, airmass 1.2, no telluric correction) gave biases of −1.3, −0.3 and +1.1 km/s (template fit), −2.7, −1.4 and −0.2 km/s (cross-correlation) and −3.6, −2.2 and −1.0 km/s (line centring) at −30, 0 and +30 km/s for 2800 K, all from that window; without tellurics the template methods were unbiased (≤ 0.03 km/s), and the Rb I and Cs I windows, clear of telluric lines, were unbiased with them.
The negative sign comes from the H2O line at 8181 Å (10 per cent deep), on the blue flank of Na I 8185: a blueshift moves the stellar line onto it, adding absorption on its blue side, whilst a redshift moves Na I 8197 towards the shallower 8201 Å line on its red flank.
Region selection therefore names, in the region reason and a warning, any unmasked telluric band a region overlaps; for such spectra we recommend a telluric correction (`input.telluric_corrected`).
We do not tune any method towards this number: the criterion is checked, not fitted.

On this criterion, the original Cooper et al. (2024) values sit at:
- line centring 36.2 ± 4.4: +10.0 / √(2.3² + 4.4²) = 10.0 / 5.0, z = 2.0;
- by-eye cross-correlation 28.8 ± 4.7: +2.6 / 5.2, z = 0.5;
- adopted 32.7 ± 6.5: +6.5 / 6.9, z = 0.9, i.e. good agreement.

The high line-centring value matches the large scatter that Burgasser et al. (2015) also found from line centres (28 ± 9 km/s).

### Results by method

| Method | Previous release | Previous release, bug-fixed | rvfitter | z (quadrature) |
|---|---|---|---|---|
| Line centring (model-free) | 36.2 ± 4.4 | | 34.99 ± 5.55 (σ_total 22.83) | 1.46 (0.38 total) |
| Cross-correlation | 28.8 ± 4.7 (by eye) | | | |
| Template fit | — | | | |
| Forward model (MCMC) | — | | 37.58 ± 4.85 (σ_total 21.04); vsini 39–88 km/s and Teff 1810–1970 K per window (not physical at R 2600) | 2.12 (0.54 total) |
| LSD | — | | 33.57 ± 10.94 (σ_total 22.40); template mask (BT-Settl 2000/5.0, ~2720 lines), χ²/ν ≈ 94 inflates the error; vsini unresolved (< 126 km/s) | 0.66 (0.33 total) |
| Telluric-referenced | — | | | |
| Adopted | 32.7 ± 6.5 | | | |

The single- versus two-template binary test (`methods.binary`, template-fit windows, `none`) gives ΔBIC = 6.7 for J1745−1640, below the threshold of 10, so it is not flagged. The two-component solution (64 and −15 km/s, flux ratio 0.53) absorbs template mismatch (χ²/ν = 16 for the single fit), not a second star.

## Barycentric correction of the GTC spectra

The GTC/OSIRIS spectra used by Cooper et al. (2024) were corrected to the heliocentric frame by `PypeIt` 1.7.0 during reduction.
rvfitter recomputes that correction for J1745−1640 from the header coordinates and mid-exposure time, at the Roque de los Muchachos site.
It finds −20.851 km/s heliocentric (−20.858 km/s barycentric).
`PypeIt` applied −21.006 km/s (`VEL_CORR` = 0.9999299356).

The 0.155 km/s difference traces to the GTC headers: they record `LON-OBS` = +17.877°, but GTC lies at 17.89° **west**.
Every GTC/OSIRIS spectrum reduced by `PypeIt` with these headers therefore probably carries a sub-0.2 km/s offset from this.
That is well below the quoted uncertainties, but it is systematic, so it is recorded here.
The helio–barycentric difference for this spectrum is only 0.007 km/s.

## Wavelength zero point of the GTC spectra (sky lines)

The arc-lamp solution of the J1745−1640 R2500I spectrum has an RMS of only 0.055 pixel, but that measures internal consistency, not the absolute zero point.
We measured the zero point independently from the OH sky emission in the `PypeIt` spec1d sky spectrum (`OPT_COUNTS_SKY`/`BOX_COUNTS_SKY`, observatory frame).
We cross-correlated it per segment with a vacuum model sky and checked it against Gaussian fits to individual lines, using vacuum wavelengths from Rousselot et al. (2000).

- Over 7700–8960 Å, where all the alkali lines lie, the observed wavelengths are too red by **+19 ± 5 km/s (+0.54 ± 0.14 Å at 8500 Å)**. The result is consistent across apertures and extraction types.
- The offset depends on wavelength: from +5 km/s near 7950 Å to +25–33 km/s near 8400–8450 Å, and back to +3 km/s at 8946 Å. This is a distortion of the wavelength solution, not a flexure shift, which is why `PypeIt`'s global flexure correlation found ≈0.
- Correcting each line by its local sky offset reduces the line-to-line scatter from 11.3 to 3.2 km/s. This test does not use the benchmark. Most of the apparent line-to-line scatter in this spectrum is therefore wavelength calibration, not template physics.
- The sky fills the slit uniformly, whereas the star may be off-centre, so the sky cannot measure the star's own constant offset. That requires the telluric absorption lines, which share the star's light path.

The same distortion probably affects other GTC/OSIRIS R2500I spectra reduced this way, and its size varies by line, so uncorrected line-centre RVs from such spectra may carry offsets of up to a few tens of km/s per line.

### The star's own zero point from the telluric lines

We also measured the star's zero point from the telluric absorption in the non-telluric-corrected spec1d of J1745−1640 (the target trace, SPAT0240).
We fitted each telluric segment with a HITRAN transmission model (built locally; vacuum) multiplied by a BT-Settl 2100/5.0 template, with the stellar and telluric velocities both free.
Each node's error includes the spread over the neighbouring templates (±100 K).

- The 9000–9900 Å H2O nodes give −22 to −55 km/s, and the weak H2O 8200 band gives −6 km/s.
- We did not use the O2 A band. In L dwarfs it is filled by the pressure-broadened K I wings, and an injection test showed template-dependent biases of +5 to +31 km/s there. The catalogue therefore marks O2 A as a zero-point reference only above 2800 K.
- After 2.3.0 the catalogue also marks the 9300 Å H2O band as a zero-point reference only above 2300 K, so the star − sky constant of J1745−1640 is no longer measured (the 8200 Å band alone is one node). This is because, over 59 GTC R2500I exposures, the 9300 Å nodes gave a star − sky constant of −13.0 ± 1.1 km/s (error-weighted) at ≤ 1900 K and −6.6 ± 1.3 km/s at 1900–2300 K, whilst the 8200 Å node gave +2.0 ± 3.7 km/s at ≤ 1900 K and the flux standards +1.7 ± 5.9 km/s. The star's own H2O (with FeH, CrH and Cs I) fills the band in L dwarfs and the templates do not reproduce it: Kirkpatrick et al. (1999, ApJ 519, 802, Table 4) list a broad H2O trough around 9300 Å as an L-dwarf feature contaminated by telluric absorption, and Reiners et al. (2007, A&A 473, 245, Section 4.1.3) found strong steam bands redward of 9200 Å at low temperatures that the model spectra fit poorly. A telluric wavelength reference must contain only telluric lines, with the object's intrinsic features masked out (Smette et al. 2015, A&A 576, A77, Section 4.1); in our data, the offset also tracked the star's velocity relative to the tellurics, and nine of the 59 exposures, all at ≤ 2133 K, did not reproduce their constant on remeasurement. The 2300 K limit (about L0, between M9V at 2380 K and L0V at 2270 K in the Pecaut & Mamajek 2013 sequence, updated with Filippazzo et al. 2015) is where stellar H2O takes over from TiO and VO; our data alone do not show where the bias ends, since the six exposures above 2300 K still gave about −6 ± 3 km/s. The rule applies wherever the band is a velocity reference (the star − sky constant, the telluric zero point and `telluric_ref`) and uses the Teff prior (no prior, no cut). The J1745−1640 values below predate this rule.
- The sky curve itself has no segment inside the H2O bands, because the absorption there eats the OH emission, so four of the five nodes lie in the curve's unmeasured gap. We therefore measure the sky directly in each node's own window instead (`sky_zeropoint.measure_windows`; the absorption weakens the OH lines there but does not move them). These values are used only for this comparison, never in the curve.
- Four nodes have a usable sky in the same window (the 9416–9656 Å sky correlates at only 0.56). They give a star − sky offset of **−23.8 ± 3.6 km/s** (H2O 8200: −17.3 ± 10.6; H2O 9300: −24.9 ± 4.9, −23.1 ± 13.8 and −24.5 ± 7.1 km/s; χ² = 0.4 for 3 degrees of freedom, p = 0.93). The star therefore sees the sky's distortion plus a constant, as the audit found for both stars of that night. This is probably slit centring: the star sits bluer than the uniformly illuminated sky.
- The telluric curve alone cannot correct the alkali lines: Rb I 7802, Rb I 7949 and Cs I 8523 lie 290–430 Å from the nearest telluric node.

### What rvfitter does

We fixed the following error budget before running the benchmark, and did not change it afterwards.
An offset is either applied, with its error carried as a systematic, or unknown, with a physically motivated prior width; a measured offset's value is never added to the error budget.

Besides the barycentric or heliocentric correction, rvfitter makes one wavelength correction: the shift of the star's own telluric lines ([below](#the-shift-of-the-stars-own-telluric-lines)).
It measures the sky zero point whenever a sky spectrum is present, and the star's telluric zero point whenever `calibration.telluric_source` is given or, with no sky spectrum, whenever `input.telluric_corrected` is set to false or the reader says the input is not telluric-corrected (`meta['telluric_corrected']`, set only from evidence: a PypeIt spec1d is written before any telluric step; an IGRINS `SPEC_DIVIDE_A0V` product is corrected). The setting wins over the reader, with a WARNING if they disagree; the star − sky constant needs both curves. All of these are reported (`zp_sky_kms`, `zp_tell_kms`, `zp_star_sky` and their errors); a shift from a sky spectrum or another file is never applied.
When the input has no sky spectrum, no `calibration.telluric_source` and no evidence that it is uncorrected, nothing checks the tellurics: a WARNING says `sys_wavezp` is then the arc RMS, a lower bound, and the `zp_flags` bit `wavezp_arc_only` (524288) is set.
This is because on the GTC sample the sky correction did not improve the agreement with the literature ([Sky correction on the GTC sample](#sky-correction-on-the-gtc-sample)), and because the sky lines do not trace where the star sat in the slit.
A reduction that applied the star − sky offset itself declares it with `calibration.star_sky_applied`, so that the measured constant is only a check.
Earlier versions offered opt-in corrections (`wavelength_correction = "sky-if-needed"`, `"auto"`, `"sky"` and `"telluric"`); we removed them, and the studies below that used them are kept as the evidence for that decision.
O2 A is not a node below 2800 K (its `teff_min` in the feature catalogue), because the pressure-broadened K I 7667/7701 wings fill it, so for L dwarfs the constant rests on the H2O nodes alone.
The star model of the telluric fit is the template nearest the priors from the first configured grid; the fit is repeated with the prior template of every other configured grid (`templates.grid`) and with a smooth star, and the spread is added to the constant's error.
Until 2.2.0 every grid in the template cache joined this spread, whether configured or not, so the error of the constant depended on what happened to be downloaded (e.g. on GTC54-15A0/OB0019, 6.9, 6.3 and 4.2 km/s with BT-Settl alone against 9.2, 12.2 and 7.4 km/s with Sonora Bobcat also cached); it now uses the configured grids only.
When the nodes disagree (χ² p ≤ 0.01), the constant's error is inflated by the Birge factor and flagged (`star_sky_inconsistent`).
The error budget then has three zero-point terms:
- `sys_wavezp`, the measured shift of the wavelengths at the measurements' wavelengths with its uncertainty in quadrature, because rvfitter leaves the shift in the wavelengths and the RV is wrong by it (a WARNING is logged when it is significant). The shift is the star's own, from its telluric lines; the sky's when only the sky is measured or when the reduction applied the star − sky offset. When the tellurics are tried but cannot be measured, the term is c/(R √12), a star anywhere in a slit one resolution element wide (`zp_flags` bit `telluric_unmeasured`, 16777216). On 59 X-shooter spectra with a precise literature RV, the telluric shift predicts the difference from the literature (correlation 0.92, slope 1.08). Or, for wavelengths already tied to the sky in the reduction, the error of that tie (`calibration.zero_point_tied`, a number or a header card), which replaces both the measured-curve and the arc terms because the zero point in use is the tie's; the curve is then still measured and reported as a check, and `wavezp_term` says which term was used. On 75 tied GTC/OSIRIS R2500I exposures (tie error 3.0 km/s at 8200 Å), the uncertainty of the re-measured curve alone was 15.4 km/s (median), the largest in `rv_total_err`;
- `sys_star_sky`, the error of the applied star − sky constant;
- otherwise, `sys_star_sky` is a slit-centring prior. The star's profile (a Gaussian of FWHM F) is taken to sit anywhere within ±δ of the slit centre, with δ = (W − F)/2 kept between 0.1 and 0.5 arcsec, clipped by the slit edges, and σ is the RMS centroid of the transmitted light. The lower limit is the accuracy of target acquisition (< 0.1 arcsec for X-shooter; ESO user manual), and the upper limit allows for guiding drift and flexure: a wide slit does not make the centring worse, and without the limit a 5 arcsec slit would give 40 to 50 km/s. σ is δ/√3 for F ≪ W, and it stays finite and small when the seeing overfills the slit. It is converted to a velocity through the plate scale along the dispersion and the dispersion of the wavelength solution. An ESO Phase 3 spectrum is resampled, so its wavelength step is not the detector's: there the conversion is c/(R W), with R the header's `SPEC_RES` for the slit (`calibration.slit_prior = "auto"`; a number in km/s, `"header:KEY"` for a per-spectrum value such as the error of an offset applied in the reduction, or `"none"`). When the reduction already applied the star − sky offset (`calibration.star_sky_applied`, true or a header card), `auto` does not apply its measured constant a second time and the term is `slit_prior` as given. W comes from the header (`SLITW`, else 'N.NNarcsec' in `MASKNAME` or `DECKER`), F from `PypeIt`'s trace FWHM, and the plate scale from the header or `data/instruments.csv`, matched on `PYP_SPEC`, then `INSTRUME` and `INSTR` (OSIRIS 0.127 arcsec per unbinned pixel, GTC OSIRIS manual and `PypeIt`; uSpeX 0.10, IRTF SpeX page; ARCoIRIS 0.417, CTIO overview; the NIR arrays are unbinned). A file with no arc RMS (every Spextool file) gets `calibration.wave_rms_kms` if set, else the instrument's typical value from the same table, with a WARNING and the `wave_rms_assumed` flag; no instrument has a documented typical value yet, so without the option that term, and `rv_total_err`, stay NaN. W, the plate scale and the binning may also come from the raw frames' headers (`input.raw_header_dir`; a coadd without its spec1d files is matched to its raw spectrum frames by `OBJECT`). Without a trace FWHM, F is the typical seeing `calibration.seeing_fwhm` (0.8 arcsec by default), with a WARNING and the `seeing_assumed` flag. Without W, a WARNING says that the absolute zero point is unconstrained, the term is NaN and `zp_flags` has `zp_unconstrained`. `calibration.zero_point_known = true` (fibre, IFU or absolute calibration) sets the term to 0. A spectrum extracted from an IFU cube has no slit: the term is 0, and the slit inputs, the DAR across the slit and the star − sky offset are not computed (both logged). An unknown (NaN) term makes `rv_total_err` NaN, with a WARNING and the `total_err_undefined` flag; it is never counted as 0.

The star's Teff, log g and [M/H] are fitted once, to all of the spectrum between the telluric bands and to every epoch together, and that template is held for every velocity.
The Teff may lie at most 300 K from that of the spectral type.
This limit is physical, not tuned, and it has a cost at low resolution: NewEra fits late M dwarfs best with models about 350 K too hot, and at the true Teff its Na I 8190 doublet, the only template window below R 4500, is displaced.
On 65 SDSS and BOSS spectra (R about 2000) the adopted RVs are −2.5 km/s (median) from the literature with the limit, against −0.3 km/s with a free Teff; on MagE, X-shooter and DESI spectra (R above 4500) the limit makes no such difference.
The template term, `sys_template`, is the standard deviation of the `template_fit` RVs of that template and of the two at the Teff grid steps either side of it.
For a Teff given with its error (`templates.teff_prior_err`) the neighbours are the grid points nearest Teff ± error, and their RV changes are scaled to that error.
It measures the change of template alone: the three RVs are combined (as for the `template_fit` RV) over the windows usable at all three templates, and a window whose RV at a neighbour differs from that at the best template by more than one resolution element (c/R) is dropped from all three as a failed fit (a jump to another minimum, which one Teff step cannot cause); the dropped windows are logged at INFO and counted in the column `template_windows_dropped`.
With no window left, `sys_template` is NaN (WARNING, `zp_flags` bit `template_windows_none`), so `rv_total_err` is NaN.
The same holds when a Teff neighbour that the grid has (not a grid edge) cannot be fitted (WARNING naming it, `zp_flags` bit `template_neighbour_failed`): the three templates are not all compared.
With several grids, the standard deviation of their RVs (each fitted on the windows every grid models) is reported as `sd_grids` (results column `template_grid_sd_kms`), a diagnostic that is not in the error.
The grids differ in their physics (opacities, dust, abundances), so their offsets are a choice of model, not a measurement error of the spectrum; a grid that models the spectrum poorly shows up in its χ², not in the error bar.
The offsets can be large: templates injected from BT-Settl-AGSS2009, Sonora Elf Owl and SAND at 2000–2800 K and fitted with BT-Settl-CIFIST gave adopted RVs off by +2.5 to +8.4, +6.6 to +8.5 and −2.3 to −11.2 km/s respectively, whilst one Teff step gave a median of 2.0 km/s on the GTC sample.
We therefore report them through `sd_grids` so that the choice of grid can be judged, rather than folding them into the error, which would describe the models rather than the spectrum.
We note, as a caveat to quote with any RVs, that `sys_template` therefore excludes this model-mismatch systematic: it is 2–11 km/s between grids at 2000–2800 K (sign depending on the grid), against a median of 2.0 km/s for the one-Teff-step term, and it is not in `rv_total_err`.
For the Teff, we pinned every grid candidate (within ±300 K of the Teff prior, or the whole grid without one), took the best fit (least χ²), and measured the templates one Teff grid step below and above it at its other parameters (only one at a grid edge; a step outside the candidates is measured as well).
Only these three RVs (and the grids' RVs) enter `sys_template`, and the Teff part alone (`sd_templates`) is the RMS of their differences from the best fit, i.e.\ the RV sensitivity to one grid step.
This is because only templates next to the best fit are physically consistent with the spectrum, whilst a template far from it can return a catastrophic RV; the rule is therefore the same with or without a prior, and never uses the whole grid.
In 2.2.0 and earlier every candidate entered: on the re-reduced 2MUCD11694 without a prior (best fit at the 4500 K edge) the term was 48.2 km/s from 111 templates between 1500 and 4500 K, dominated by one (2250 K, log g = 5.0) at +437 km/s; it is now 0.18 km/s.
The template-window modes do not enter `sys_template`.
Below R 4500 rvfitter fits feature windows precisely because the synthetic grids reproduce the molecular bands poorly ([settings.md](settings.md#regions-template_windows)), so the full-span fit is a known-unreliable model, and its disagreement is a model failure, not an uncertainty of the features fit; from R 4500 up the full spans are always used, so there is no variant.
For example, on 2MUCD11694 with a 1822 K prior the full-span fit was 317 km/s from the features fit, which in 2.2.0 gave `sys_template` = 68.3 km/s; it is now 30.2 km/s, from the one-step Teff term alone.
The comparison is kept as a diagnostic: the `template_window_delta_kms` column (the full − features RV), with a WARNING naming both RVs when it exceeds 3 × `rv_total_err`.

The sky segments now carry a synthetic bias test: noise-free model skies with the line width off by −20 or +25 per cent, or the line amplitudes perturbed by ±30 per cent, are measured like the data, and the largest |Δv| is added in quadrature to the segment's error (a segment biased by more than 0.1 resolution elements is excluded).
On J1745−1640 the short blue-edge segment next to O2 A has the largest bias (12 km/s against a statistical error of 5 km/s) and is down-weighted; none is excluded.
`io` sets non-finite sky pixels and those above 10³ times the median |sky| to NaN.

For J1745−1640, all three sky tests pass: 6 segments with every region 100 per cent measured, a mean offset of +14.9 ± 3.6 km/s (4.1σ), a segment variation with χ² = 53 for 5 degrees of freedom (p = 3 × 10⁻¹⁰), and a largest correction of 33.5 km/s at the regions against a floor of 5.8 km/s.
The sky is therefore applied; the star − sky constant (−23.7 ± 4.3 km/s from four nodes, its error including the 2.3 km/s spread over the telluric-fit star models) is applied with it only in `auto`.
The slit prior, reported in every mode, is 18.0 km/s: W = 1.23 arcsec (`DECKER` = 'LongSlits1.23Arcsec'), F = 3.06 binned pixels × 0.254 arcsec = 0.78 arcsec (target trace, HDU 2), σ = 0.092 arcsec = 0.36 pixel at 1.39 Å per pixel. This is close to the ≈20 km/s per-object scatter of the previous release's RVs about the literature.

### Differential atmospheric refraction across the slit

The sky fills the slit, whilst the star's image is displaced towards the zenith by the atmospheric refraction R(λ), which is larger in the blue.
The component of that displacement across the slit moves the star's light along the dispersion, so the star − sky zero point is not a constant but a + s·D(λ).
Here, D(λ) = c g [R(λ) − R(λ_ref)] d(λ)/(s_spec λ) is the across-slit differential refraction as a velocity (d the dispersion, s_spec the plate scale along it, g the gain of the slit-clipped centroid, 0.72 for J1745−1640, and λ_ref the mean node wavelength), and s = sin(PA_slit − q) is the signed sine of the angle between the slit and the parallactic angle q (`calibration/dar.py`).
R(λ) comes from ERFA's refraction model with the pressure, temperature and humidity of the raw header (otherwise a standard atmosphere, noted in the log), and q and the zenith distance come from astropy, sampled over the exposure.
The reduced spec1d keeps none of the slit-angle keywords, so the raw-frame headers are read through `input.raw_header` (a path or glob) or `input.raw_header_dir` (matched by the frame number in `PypeIt`'s FILENAME).

For GTC/OSIRIS, the raw header's PA is the sky position angle (east of north) of the detector +Y axis, which is the dispersion direction with the wavelength increasing along +Y, and the long slit lies along X, at PA + 90°.
We took this from the raw header's own WCS (its CD matrix puts +Y at PA, and IPA = IPA0 + PA), from the OSIRIS User Manual v3.0 (§1.1.6, §6 and §9.2) and from `PypeIt`'s `gtc_osiris` spectrograph (no spectral flip).
We note that the manual's sentence "IPA = 150.54 − P.A." has the opposite sign; we followed the header, with which the slit (PA + 90°) lies close to the parallactic angle at acquisition for the targets and standards in the test data, as observers request (within 0.3–5° for J1745−1640, 2MUCD20444, GD 153 and G 191-B2B, and up to ≈20° near the zenith, where q changes quickly).
The convention was never inferred from an RV.

When the PA is known, s is fixed at its exposure mean and its error is the drift over the exposure, and only a is fitted from the telluric nodes.
When it is unknown, s is fitted with a uniform prior in [−1, 1] (WARNING, `zp_flags` bit `dar_pa_unknown`), and its posterior width enters `sys_star_sky` through σ²(a + s·D) = σ_a² + D²σ_s² + 2D cov(a, s) at the measurements' wavelengths.
In every mode the slit prior gains a DAR term in quadrature, the RMS of s·(D − mean D) over the measurements' wavelengths: (s² + σ_s²)^½ times that RMS of D for a known PA, and 1/√3 of it otherwise.
The results report `zp_dar_s` and `zp_dar_s_err` next to `zp_star_sky` (the fitted a).

For J1745−1640 (frame 0000809229), the slit was at PA 36.1° against a parallactic angle of 37.9–40.2° during the exposure at a zenith distance of 58°, so s = −0.052 ± 0.016.
D(λ) spans +27 to −9 km/s per unit s between 7700 and 9800 Å, so the DAR moves the star by less than 1.5 km/s here, but it would reach 25 km/s for a slit perpendicular to the parallactic angle.
Without the raw header, the four nodes give s = +0.20 ± 0.44, consistent with the known value but far less precise.

### The shift of the star's own telluric lines

A star that is off-centre in the slit has all its wavelengths shifted, and the telluric lines in its spectrum shift with it.
We measured that shift in 93 UVES and 61 X-shooter spectra of ultracool dwarfs which still have their tellurics.

- UVES: −0.5 km/s for M dwarfs and −0.2 km/s for L dwarfs (medians), up to several km/s in single spectra. X-shooter: +2.1 and +1.3 km/s, with a scatter of 3 to 6 km/s.
- A separate measurement on the oxygen A and B bands and water alone, without rvfitter's code, agrees with it: the median difference is 0.0 km/s, with a scatter of 0.2 km/s, for UVES.
- The correction is made for 86 of the 93 UVES and 58 of the 61 X-shooter spectra. The others have bands that disagree with each other, a shift that is not measured well enough, or R below 4500, so there the shift stays in the error.
- The same UVES spectra blurred to R 2602 give the shift 3 to 4 km/s too red and only to ±10 km/s per band, because the star's blended lines lie among the water lines. Below R 4500 the shift is therefore measured and counted in the error, but not removed.

The depths of the water lines matter as well.
At R 2602 the water lines beside the Na I doublet moved the line centring of an M8 model star from −2 to +13 km/s between −60 and +60 km/s, partly because the line windows stayed at rest.
With the windows moving with the star and the measured absorption divided out, it stays within 2 km/s.

At high resolution the line windows had the opposite fault: they were widened to as much as 200 km/s and took in the blends beside the Na I doublet.
On noise-free NewEra and Diamondback stars of 1800 to 2600 K this moved Na I 8185 by about −5 and Na I 8197 by about +3 km/s.
The windows now keep to the line's core (60 km/s at most), which leaves 1 to 2 km/s for stars that rotate at up to 40 km/s.
In UVES spectra of L dwarfs the two lines then agree with each other (+1.5 km/s each against the literature, before +0.4 and +2.9).

### J1745−1640 line centring

Line centring is model-free by default: its RVs come from the NIST rest wavelengths alone, with no template, so it is the template-independent cross-check of CCF and the template fit, whose agreement would otherwise rest on the same models.
The opt-in `shape_correction` subtracts, line by line, the RV that the same profile fit measures on the noise-free template nearest the priors (same R, pixels and windows), and adds the spread over the ±1 Teff-step neighbours to the error; the method is then template-dependent (INFO, and `linecentre_shape_correction` in the results).
At R ≈ 2600 a single Voigt profile is biased on lines blended with neighbouring atomic and molecular features: on noise-free BT-Settl templates it returns −7.1 km/s for Rb I 7802, −5.1 km/s for Na I 8197, −0.4 km/s for Na I 8185 and +7.7 km/s for Rb I 7949.
These per-line offsets partly cancel in the combined RV but inflate the line-to-line scatter (τ_line), and they do not average out when only some lines survive the selection.
`shape_correction` calibrates these offsets on the template, but it makes the method depend on the model, so we keep it off: the adopted RV needs line centring free of the bias of a grid.
Cs I 8946 is used from R 4000: below, it blends with a feature of the star itself at 8942 Å, and its centre depends on the window (−15 to +21 km/s from the star's own RV in public L-dwarf spectra blurred to R 2602).
Above, it agrees with the star's other lines (34 public L dwarfs: +0.4 ± 1.7 km/s below 2000 K, −1.8 ± 1.2 km/s above).

Table: J1745−1640 line centring (Voigt; R 2602; `sky_source` and `telluric_source` = the Science spec1d; `input.raw_header_dir` = the raw headers), with the default (model-free) and with `shape_correction`.

| shape_correction | RV [km/s] | σ_stat (z) | σ_total (z) | τ_line | sys_wavezp | sys_star_sky |
|---|---|---|---|---|---|---|
| off (default) | 34.99 | 5.55 (1.46) | 22.83 (0.38) | 11.0 | 12.7 | 18.1 |
| on | 36.63 | 6.30 (1.56) | 23.02 (0.45) | 12.9 | 12.7 | 18.1 |

The shape correction moves the method by +1.6 to +2.0 km/s and increases τ_line, so on this spectrum the profile bias is not what separates line centring from the template methods.

In conclusion, on this spectrum the wavelength calibration, not the RV method, limits the absolute RV, and the budget says so without ever counting a measured offset as an error.

### The star − sky constant on sky-tied spectra

Here, we discuss the validation of the constant on a larger sample, from an independent re-reduction of the GTC/OSIRIS R2500I sample of Cooper et al. (2024) with `PypeIt` 2.0.1, in which each exposure's wavelength scale was tied to its own OH sky lines before rvfitter was run.
The constant was measured for 73 of the 75 exposures: median −8.5 km/s, 16th–84th percentiles −24.0 to +9.3 km/s, and a median error of 7.4 km/s.
It is consistent between exposures of the same object (e.g. J1745−1640: −15.4 ± 4.3 and −11.1 ± 4.4 km/s).
Against literature RVs (N = 18), not applying it gave a median offset of −15.9 km/s and a robust scatter of 31.7 km/s; applying it (with the removed `auto` mode) gave about −2.5 and 14.3 km/s.
As a result, we recommend that the reduction applies the measured constant and declares it with `calibration.star_sky_applied`; rvfitter no longer applies it.
We note that on the original reductions, which were not tied to the sky, `auto` was not better than `none` ([Sky correction on the GTC sample](#sky-correction-on-the-gtc-sample): median +1.7 km/s and robust scatter 32.7 km/s, against −5.4 and 29.8 km/s), probably because there the arc distortion, not the slit centring, dominates.

#### One stellar velocity for all telluric nodes

The star's lines and the tellurics in a node pass through the same part of the slit and the same wavelength solution, so the star's velocity relative to the tellurics, Δ, is the same in every node.
We therefore fit one Δ to all nodes together, and each node then fits only its own telluric velocity and depths at that Δ.
Δ is a free parameter of the zero point: it never comes from a measured or literature RV.
Each node counts with −(n/2) ln χ² (n pixels), because the mismatch of the stellar model, not the noise, sets its χ².
The error of Δ moves all nodes together, so it enters the star − sky error once, as a common term, and does not average down with the number of nodes.

Before this, each node fitted its own stellar velocity, and at R 2602 it could take a chance match: the nodes of 2MASS J1412+1633 put the star at +10 to +91 km/s relative to the tellurics.
We injected 320 spectra at R 2602 (BT-Settl-CIFIST and SAND templates of 1600–2800 K, S/N 20 and 50, offsets of ±20 km/s, an exact sky) and fitted them with BT-Settl-CIFIST:

| Star's velocity | Offset: bias | Offset: scatter | Offset: pull width | Node: scatter | Largest error of Δ |
|---|---|---|---|---|---|
| per node (before) | +0.52 km/s | 1.61 km/s | 1.18 | 6.8 km/s | 251 km/s |
| shared | +0.52 km/s | 1.51 km/s | 1.20 | 4.7 km/s | 19 km/s |

On the 58 GTC spectra whose star − sky offset had been applied, 14 offsets change by more than 3 km/s and one (2MASS J1532+2611) by more than its error.
Against the offsets measured on the acquisition images (N = 42) the agreement does not change significantly: the median difference is −2.5 km/s (−3.9 before), the robust scatter 9.8 km/s (9.6) and the Spearman coefficient +0.66 (+0.62).
2MASS J1412+1633 stays an outlier (−31 ± 15 km/s, −2 km/s on the image), and its nodes now disagree openly (p = 0.004) instead of hiding the disagreement in their stellar velocities.
We note that the shared velocity is 25 km/s (median, robust scatter 18 km/s) above the RV of the same stars' own lines, as the per-node velocities were (24 and 32 km/s), so the stellar models are systematically wrong in the telluric bands and Δ is not an RV.

A segment that measures nothing has no say in Δ or in the zero point, and the others are fitted again without it: one whose fitted tellurics are shallower than 5 per cent, whose telluric velocity is beyond the slit (one resolution element, or the Earth's 30 km/s where that is larger, for a wrongly stated frame), or whose own best stellar velocity is at the edge of the search range.
Without this, the 42 Å of the 7250 Å band left in the X-shooter spectra of the validation (cut at 7300 Å) gave zero points of up to ± 140 km/s, and total errors of up to 82 km/s.

`telluric_ref` measures exactly this Δ in each segment and compares the segments, so there each segment keeps its own, within the range that they support together.
The search now scans the star's velocity relative to the tellurics and the telluric velocity together, and no longer lets a segment's telluric velocity run away at a bounded stellar one.
On the 69 UVES spectra whose cluster RV we could reproduce without the full pipeline, the `telluric_ref` RV changes by 0.06 km/s (median), and by more than its error in 14; its difference from `template_fit` stays the same (median +0.7 km/s, robust scatter 0.7 km/s).

## Sky and star zero points across the slit

We audited the GTC/OSIRIS R2500I spectra of J1745−1640 and Ross 640 (night of 2015 August 3) to set the zero-point error budget.
Four independent measurements of the J1745−1640 sky agree: cross-correlation with the `PypeIt` OH model, cross-correlation with its Paranal sky, Gaussian centroids of 23 vetted lines, and `PypeIt`'s `spec_flex_shift` run in 250 Å windows.
The sky is +5 to +38 km/s too red over 7700–8950 Å and −17 to −46 km/s too blue over 9000–9450 Å.
`PypeIt`'s single global flexure shift (≈0 km/s) is the average of this two-signed distortion, so it cannot reveal it.
Both stars follow the sky's shape plus a constant that depends on where the star sits in the slit, and the constant varies by over 100 km/s between traces in the same slit (the other J1745−1640 trace gives +59 km/s and Ross 640 +140 km/s).
Consequently, an offset is either applied, with its error carried as a systematic, or unknown, with a prior width; a measured offset's value is never added to the error budget.

## Resolving power: slit-limited or seeing-limited

A header R (e.g. an ESO Phase 3 `SPEC_RES`) is usually the slit's. When the star's image is narrower than the slit the line-spread function is seeing-limited and R is higher (the X-shooter VIS file observed through a 5.0x11 slit has `SPEC_RES` 1512, but its telluric absorption lines give R of about 5000). Telluric absorption is imprinted on the star's light and so traces the star's own line-spread function; sky emission lines fill the slit and give the slit-limited R, so they are never used here.

Before any template is broadened or any region selected, `resolution.settle` fits R by minimising the χ² of the telluric-band segments (`telluric_zeropoint._estimate_resolution`; the star a smooth continuum with its catalogue lines masked) unless `input.resolution` is set or the input is telluric-corrected. The error is the χ² curvature in ln R. The measured R replaces the header's only if the two differ by more than that error and by more than 30 per cent (the formal error ignores the Gaussian-LSF assumption and residual stellar lines, each worth about 10 per cent); a WARNING gives both values and the slit and header seeing, `meta['resolution_source']` becomes `telluric` and every measurement carries the flag `resolution_measured`. A measured R that cannot be the star's is rejected instead, the header R kept and every measurement flagged `resolution_unphysical`: the star's image can only narrow the line-spread function, so R must lie between the header (slit-limited) R and the header R × slit width / seeing FWHM (the header seeing, optical, scaled to the spectrum's central wavelength as λ^−0.2), each widened by the same 30 per cent (no upper limit without the slit width and seeing; no bound at all when R was estimated from the pixel spacing rather than read from the header); a value outside the instrument's documented range is rejected the same way. Otherwise the header R is kept and the measurement is recorded as `resolution_telluric`. Without a telluric R, a slit wider than the seeing FWHM (the trace's, else the header's) gives a WARNING and the flag `resolution_seeing_limited`; R is not changed.

The slit-centring prior takes its seeing FWHM from the trace FWHM, else from the header (`TEL IA FWHMLINOBS`, the image quality the active optics measured at the pointing, else `TEL IA FWHM`, the same at zenith, else the mean of `TEL AMBI FWHM START/END`, the DIMM at zenith; the zenith values are multiplied by airmass^0.6, and each is scaled by λ^-0.2 from the wavelength it was measured at, 0.65 µm for the active optics and 0.5 µm for the DIMM, to the spectrum's median wavelength; `zp_flags` bit `seeing_header`), else from `calibration.seeing_fwhm` (`seeing_assumed`).

## Validation on published spectra

We compared rvfitter with independent literature values and with the previous, script-based release (kept in the git history and the Zenodo archive of earlier versions) for two sets of published spectra.
The analysis plan and the rule for the wavelength-correction decision were fixed before any comparison, and nothing was tuned to it.
The optical set is 56 late-M and L dwarfs observed with GTC/OSIRIS R2500I (Cooper et al. 2024), as telluric-corrected `PypeIt` coadds, run with `template_fit`, `ccf` and `linecentre` and the BT-Settl-CIFIST grid (wavelength correction `none`; only J1745−1640 among them has a sky spectrum).
The near-infrared set is 44 ultracool dwarfs from IRTF/SpeX SXD and Blanco/ARCoIRIS (Cheng et al. 2025), run with `linecentre` only, because our local BT-Settl-CIFIST grid had been cut to 4000–11 000 Å (a downloaded grid covers the near infrared; [settings.md](settings.md#choosing-a-model-grid)); Spextool files have no sky, so no wavelength correction was applied in any mode; their 8 SpeX prism spectra (R ≈ 80–220) are refused, as intended.
The pull is ΔRV/√(σ₁² + σ₂²), and a robust pull width of 0.8–1.2 (1.4826 × MAD) counts as honest errors.

| Comparison | N | Weighted mean Δ [km/s] | Robust scatter [km/s] | Robust pull width | \|pull\| < 2 |
|---|---|---|---|---|---|
| Optical: rvfitter − literature | 19 | −1.7 ± 6.5 | – | 1.21 ± 0.20 | 89% |
| Optical: previous release − literature | 17 | −2.7 ± 1.8 | 15.7 | 1.33 | 76% |
| Optical: rvfitter − previous release, adopted | 47 | +3.5 ± 3.8 | 9.6 | – | – |
| Optical: rvfitter `ccf` − previous by-eye cross-correlation | 48 | +7.3 ± 1.8 | 21.8 | 1.24 | 79% |
| Optical: rvfitter `linecentre` − previous line centring | 48 | −0.6 ± 1.9 | 13.5 | 0.98 | 92% |
| Near-infrared: rvfitter − literature (σ_stat) | 5 | −4.4 ± 2.5 | 12.1 | 0.84 | 80% |
| Near-infrared: rvfitter − previous release, adopted (σ_stat) | 35 | −3.2 ± 2.9 | 7.2 | – | 100% |
| Near-infrared: rvfitter `linecentre` − previous line centring (σ_stat) | 35 | −1.0 ± 3.9 | 9.6 | – | 100% |

- The errors are close to honest against the literature (pull width 1.21 ± 0.20); they include a slit-centring term that the previous release lacked.
- `rv_total_err` is undefined for the near-infrared spectra, because no wavelength-calibration accuracy could be sourced for SpeX or ARCoIRIS; setting `calibration.wave_rms_kms` gives one.
- The largest outliers are 2MASS J1331+3407 (−97 km/s; the Rb I 7802 line lies where that wavelength solution is distorted) and 2MASS J0940+2946 (+55 km/s; the previous release was also high, so the cause is probably the zero point or the low-resolution literature value).
- Several optical coadds have solutions distorted blueward of about 7950 Å; a leave-one-out line-outlier test removes the affected lines.
- Only J1745−1640 has a sky spectrum among these coadds, so this set alone cannot decide on a wavelength correction; the GTC sample below does.

We also calibrated the statistical errors on injections of model templates (1600–2800 K) into pure noise, with and without tellurics, at S/N 10, 20, 50 and 100.
The pull width of the adopted RV's statistical error was ≈0.85–1.1 at every S/N, so the adopted error is close to honest.
The per-method errors are conservative (pull widths ≈0.55–0.9, lowest for `linecentre` at high S/N), because each method's combination is a random-effects model over few regions, whose between-region term is poorly constrained.
Methods that share pixels are highly correlated (median ρ ≈ 0.96 between `template_fit` and `ccf`).

### Sky correction on the GTC sample

Here, we present the test that decided that rvfitter should not correct the wavelengths.
We reran the GTC/OSIRIS sample with each spectrum's sky (its `PypeIt` spec1d) in the three modes (of an earlier version) `none`, `sky-if-needed` and `auto`, and compared each with the literature RVs, under a decision rule that we fixed before looking at the results.
The table gives the comparison with the literature for the 20 objects that have a literature RV.

| Mode | N | Median Δ [km/s] | Robust σ [km/s] | Pull width (total error) |
|---|---|---|---|---|
| `none` | 20 | −5.4 | 29.8 | 1.20 |
| `sky-if-needed` | 20 | −8.7 | 22.5 | 1.19 |
| `auto` | 20 | +1.7 | 32.7 | 1.31 |

The sky correction lowered the robust scatter from 29.8 to 22.5 km/s, but it did not change the pull width, and the physical test did not support it.
If the sky distortion were what moves each RV away from the literature, the uncorrected offset (`none` − literature) would follow each object's sky Δv at its RV lines.
For 19 objects, the weighted slope is 1.52 ± 0.34, but with χ²/dof = 5.3 and no significant rank correlation (Spearman p = 0.17, Pearson p = 0.27), so the apparent slope rests on a few objects.
On the nine literature objects where `sky-if-needed` applied the sky, the robust scatter fell from 19.4 to 16.6 km/s, whilst the rms rose from 29.3 to 29.7 km/s.
The sky distortion shapes agree within a night (correlation r ≥ 0.9 on 10 of 14 nights) but vary between nights, so a correction from one night's sky cannot be carried to another.
We could not test `auto`, because the sample has only H₂O telluric nodes and no O₂ A band.
On J1745−1640 the adopted RV (template fit, CCF and line centring) was 36.6 km/s with `none`, 15.2 km/s with `sky-if-needed` and 40.5 km/s with `auto`, against the benchmark 26.2 ± 2.3 km/s (Burgasser et al. 2015), so even the benchmark does not favour one mode.
As a result, rvfitter does not correct to the sky lines (the modes were later removed); the sky zero point is still measured and reported (`zp_sky_kms`), and a reduction whose wavelength scale is tied to the sky can declare its own star − sky correction ([The star − sky constant on sky-tied spectra](#the-star--sky-constant-on-sky-tied-spectra)).

## References

- Blake, Charbonneau & White 2010, ApJ 723, 684 (arXiv:1008.3874)
- Burgasser et al. 2015, ApJS 220, 18
- Cheng et al. 2025 (near-infrared test spectra)
- Cooper et al. 2024, MNRAS 534, 695 (arXiv:2409.03706)
- Hsu et al. 2021, ApJS 257, 45 (arXiv:2107.01222)
- Phan-Bao et al. 2008, MNRAS 383, 831 (discovery of J1745−1640)
- Rousselot et al. 2000, A&A 354, 1134 (OH line list)
