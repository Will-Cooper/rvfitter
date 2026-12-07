# Example spectra

Three ultracool dwarfs to try rvfitter on (one optical, two near-infrared), plus a re-reduction of the optical one. Each folder holds the spectra and a ready-made
config, `rvfitter.toml`, set to model-free line centring, so no template download is needed and each run takes a few
seconds. Results, the config actually used, a log and figures are written to `output/` in that folder.
[docs/settings.md](../docs/settings.md) explains every setting in these configs and gives [recipes per data type](../docs/settings.md#which-settings-for-my-data).

| Folder | Object | Instrument | Literature RV [km/s] | rvfitter [km/s] |
|---|---|---|---|---|
| `gtc_osiris/` | DENIS J174534.6−164053 (L1.5) | GTC/OSIRIS R2500I, optical (Cooper et al. 2024) | 26.2 ± 2.3 (Burgasser et al. 2015) | 35.0 ± 5.6 (line centring) |
| `gtc_osiris_rereduced/` | DENIS J174534.6−164053 (L1.5) | GTC/OSIRIS R2500I, re-reduced; three methods | 26.2 ± 2.3 (Burgasser et al. 2015) | 25.9 ± 2.8 (adopted from template fit, CCF and line centring; total error 5.8; line centring alone 26.2 ± 3.9) |
| `near_infrared/` | J0808+3157 | IRTF/SpeX SXD, near-infrared (Cheng et al. 2025) | 31.1 ± 0.1 (Jönsson et al. 2020) | 33.6 ± 6.7 (line centring) |
| `near_infrared/` | J1536+0646 | Blanco/ARCoIRIS, near-infrared (Cheng et al. 2025) | 41.7 ± 13.7 (Kiman et al. 2019) | 31.8 ± 5.4 (line centring) |

## Command line

```bash
rvfitter run examples/gtc_osiris/rvfitter.toml
rvfitter run examples/gtc_osiris_rereduced/rvfitter.toml
rvfitter run examples/near_infrared/rvfitter.toml
```

## Which J1745−1640 example is the check

`gtc_osiris_rereduced/` is the science value: the same observations re-reduced (PypeIt, with the sky-line wavelength tie and the star-sky offset applied in the reduction), measured with template fit, cross-correlation and line centring against BT-Settl CIFIST, Sonora Diamondback and Sonora Elf Owl, which agrees with the literature 26.2 ± 2.3 km/s (adopted 25.9 ± 2.8 km/s). It needs those three grids (`rvfitter templates download`), and the folder holds both spec1d files and the coadd because the reduction's wavelength-tie and star-sky errors are read from them. The data are copies from the GTC re-reduction (`R2500I/GTC54-15A0/OB0055/Science`, 2.3 MB).
`gtc_osiris/` runs on the original reduction, whose arc solution is distorted (35.0 ± 5.6 km/s from line centring): it is a regression fingerprint for the code, not a measure of accuracy.

## GUI (or the standalone app)

1. Open the spectra in that folder (Open spectra > Folder…). The Setup boxes fill themselves from the data.
2. Optional: File > Open settings… and choose `rvfitter.toml`, to use the example's own settings (line centring only, no template download).
3. Press Measure RVs. The adopted RV appears next to each object; the Results and Diagnostics tabs show the fits.

## JWST format tests: IFU cube and multi-object spectra

Two folders test the JWST readers; neither has a literature RV to compare with.

- `jwst_ifu/`: a 17 × 17 spaxel cut-out (wavelength planes 0–1846, SCI, ERR and DQ; WCS kept valid; gzip, 3.4 MB) of the NIRSpec IFU G395H/F290LP cube `jw01386013001_03104_00001_nrs1_s3d.fits` of the planetary-mass companion VHS 1256−1257 b, from the JWST Early Release Science programme 1386 (PI S. Hinkley; Miles et al. 2023, ApJL 946, L6). rvfitter extracts it in a circular aperture of radius 3 spaxels (29 spaxels) on the brightest spaxel of the median-collapsed cube, x = 8, y = 8 (x = 19, y = 33 in the full cube, the centre the JWST pipeline used), and gets 95 per cent of the pipeline's point-source flux. The header has no resolving power, so rvfitter estimates R ≈ 2090 from the pixel spacing (flag `resolution_estimated`) and checks it against the documented G395H range, 1320–3600 (Jakobsen et al. 2022, `data/instruments.csv`). The wavelengths are already barycentric (`SPECSYS = 'BARYCENT'`), and the cube has no slit, so no slit-centring term. VHS 1256 b has no published RV: this is a format test. The example's `ccf` and `template_fit` need a grid covering 2.9–4.1 µm, which every Sonora grid does. For VHS 1256 b, an L/T object at about 1100–1400 K, we recommend `sonora-elfowl` (`docs/settings.md`, IFU cubes); our run used `sonora-bobcat` at 1000–1400 K only because that download was already cached, and its best template sat at the 1400 K edge.
- `jwst_mos/`: the two NIRSpec MOS PRISM/CLEAR x1d files `jw01229004001_03101_00001_nrs2_x1d.fits` (four sources) and `jw01229004001_05101_00001_nrs1_x1d.fits` (three) of brown-dwarf candidates in IC 348, from the guaranteed-time programme 1229 (PI C. Alves de Oliveira; Luhman et al. 2024, AJ 167, 19). Each EXTRACT1D extension becomes its own object, named by its `SRCNAME`; 1229_13 has no valid pixel and is skipped with a WARNING. These test the reader only: at R ≈ 120 (PRISM, R 30–330) one resolution element is about 2500 km/s, so no RV can be constrained, and the run says so.

Both were downloaded from the Mikulski Archive for Space Telescopes (MAST). Please acknowledge them as requested by MAST: "This work is based on observations made with the NASA/ESA/CSA James Webb Space Telescope. The data were obtained from the Mikulski Archive for Space Telescopes at the Space Telescope Science Institute, which is operated by the Association of Universities for Research in Astronomy, Inc., under NASA contract NAS 5-03127 for JWST", and cite the programme papers above.

```bash
rvfitter run examples/jwst_ifu/rvfitter.toml
rvfitter run examples/jwst_mos/rvfitter.toml
```

In the GUI, open either folder (Open spectra > Folder…):

- `jwst_mos/`: each x1d file is listed with its sources (name, S/N) as tick boxes; 1229_13 is greyed and unticked, and hovering over it says why. Untick a source to leave it out, or right-click for Tick all usable / Target only; Measure RVs measures exactly the ticked sources. The Setup tab says in gold that R ≈ 120 is too low for an RV.
- `jwst_ifu/`: the Setup tab gains a row, IFU extraction: brightest spaxel (8, 8), radius 3 spaxels. Choose… shows the collapsed cube with the aperture: click to move its centre, set the radius, or go back to the brightest spaxel; the extracted spectrum is previewed, and OK applies the choice.

## Things to try
- **Template methods:** download a grid once, e.g. `rvfitter templates download --grid bt-settl-cifist --teff 1900 2300`, then add `"ccf"` and `"template_fit"` to `[methods] enabled`. A downloaded grid covers the optical and near-infrared examples alike (its wavelength range is in the grid table of `docs/settings.md`); choose the grid by Teff as that table advises.
- **Wavelength zero point:** the optical example measures the sky (OH) lines in its `spec1d` file and reports the offset (`zp_sky_kms`), but rvfitter never changes wavelengths (other than the barycentric correction): a zero-point correction belongs in the reduction. J1745−1640 is a known hard case: its GTC wavelength solution is distorted by tens of km/s (line centring gives 35.0 km/s against 26.2 ± 2.3 km/s in the literature, within 1.3 of its total error; see `docs/methods.md`).
- **Total error for the near-infrared spectra:** SpeX and ARCoIRIS files do not record a wavelength-calibration accuracy, so `rv_total_err` is left undefined. Add `[calibration] wave_rms_kms = 5.0` (your estimate) to get one.
