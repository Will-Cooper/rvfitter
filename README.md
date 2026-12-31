# rvfitter

Radial velocities of brown dwarfs from any reduced 1D spectrum, with several independent techniques combined into one adopted RV and an error budget that includes the systematics.

## How it works

Every RV is measured in two independent ways, and the two are combined:

- **Line centring** needs no model, no temperature and no spectral type. The same atomic lines are tried in every star, and a line counts only if the spectrum shows it: 5σ above the noise, and 4σ above the star's molecular bands around it, so that a band is not taken for a line. The RV is the shift of the line's centre from its laboratory wavelength.
- **The template fit** slides one model spectrum along in velocity. The model is chosen once per star, near a starting temperature: that of the spectral type you give, or of the type on which every published spectral index of ultracool dwarfs that the spectrum covers (optical or near infrared) agrees best. That type is only a starting point for the temperature fit.

![The steps from a spectrum to the adopted RV, and what changes with resolution](docs/how_it_works.png)

No RV is ever adjusted towards a published one, and there are no corrections for single instruments. The rules for lines and windows were set on noise-free models and on stars' own high-resolution spectra blurred down; published RVs serve to test the result. One limit was chosen with their help: when the two methods differ by more than 3 resolution elements no RV is given, because such RVs were wrong. It can withhold an RV, never move it. [Which lines are used, and why the others are not](docs/lines_used.png).

## Get started

Download the standalone app (no Python needed) from the [latest release](https://github.com/Will-Cooper/rvfitter/releases/latest), unzip it and run it:

| System | Download |
|---|---|
| Windows (64-bit) | [rvfitter-gui-windows-x86_64.zip](https://github.com/Will-Cooper/rvfitter/releases/latest/download/rvfitter-gui-windows-x86_64.zip) |
| macOS (Apple Silicon) | [rvfitter-gui-macos-arm64.zip](https://github.com/Will-Cooper/rvfitter/releases/latest/download/rvfitter-gui-macos-arm64.zip) |
| Linux (x86-64) | [rvfitter-gui-linux-x86_64.tar.gz](https://github.com/Will-Cooper/rvfitter/releases/latest/download/rvfitter-gui-linux-x86_64.tar.gz) |

1. Press **Open spectra** and choose a file, a folder or a `.zip`.
2. Look at the **Setup** tab. Give the **spectral type** if you know it (e.g. M8): it tells the template fit where to start. Without it, rvfitter estimates the type from the spectrum and tells you; line centring never needs it. The other boxes (resolving power, wavelength medium, methods, velocity frame) fill themselves from the data, each tagged with where its value came from. Check them, and change any that are wrong; **Advanced settings…** has everything else.
3. Press **Measure RVs**. The progress bar shows the object and method being run; the adopted RV appears next to each object, and the **Results** and **Diagnostics** tabs show the fits.

Results are saved as a table together with `results_config.toml`, the settings actually used, so any result can be reproduced (File > Open settings…).
[examples/](examples/README.md) has three ultracool dwarfs (optical and near-infrared) to try; [docs/install.md](docs/install.md) covers other install routes and troubleshooting; [docs/settings.md](docs/settings.md) explains every setting, why its default is what it is, and which settings suit your data; [docs/methods.md](docs/methods.md) describes the methods, the benchmark and the validation.

> **One setting that moves RVs by tens of km/s.** Check it for every new data set; the GUI's Setup tab says what it will do to the selected spectrum, and Measure RVs never runs on a guessed frame.
>
> - **Velocity frame** ([`velocity_frame.correction`](docs/settings.md#velocity_frame-correction); default `auto`). If a header keyword says the spectrum is already corrected (`VEL_TYPE`, `SPECSYS`, `VHELIO`), or it is a product documented to be (JWST, SDSS/BOSS, DESI, MagE reduced with MASE), nothing is applied; else rvfitter computes the barycentric correction from RA/Dec, mid-exposure time and site; else the frame is unknown, and the GUI asks you whether the spectrum is already corrected (the command line warns and flags `frame_unknown`). A wrong answer shifts every RV by up to ±30 km/s: the Earth's orbital speed, 29.8 km/s, times the cosine of the target's ecliptic latitude. Check: the Setup tab's status line, or `bary_source` and `bary_kms` in the results; if your reduction corrected the wavelengths without saying so in the header, set `skip`.

rvfitter makes one other wavelength correction: when the spectrum still has its telluric lines and they fix the shift of its wavelengths, that shift is removed (`zp_applied_kms`). The rest of the wavelength zero point (sky OH lines, slit centring) is measured and reported (`zp_sky_kms` and the other `zp_*` columns) and enters the error (`sys_wavezp`, `sys_star_sky`), because a correction to the sky lines belongs in the reduction ([`calibration.star_sky_applied`](docs/settings.md#calibration-star_sky_applied) declares one). On the GTC benchmark J1745−1640 the sky offset is large (about −21 km/s on the RV), so compare `zp_sky_kms` with your RV precision.

## Command line and Python

Install with [uv](https://docs.astral.sh/uv/) (or pip, e.g. in a conda environment); rvfitter is not yet on PyPI:

```bash
uv tool install "rvfitter[all] @ git+https://github.com/Will-Cooper/rvfitter@main"
```

```bash
rvfitter doctor                                   # check the installation
rvfitter templates download --teff 1500 2500      # model grids: downloaded, or --from DIR of original files (docs/install.md)
rvfitter measure my_spectra.zip --out results.csv # file, folder, .zip or tarball
rvfitter measure spectrum.fits --spt M8           # the spectral type starts the template fit; without it, it is estimated
rvfitter gui                                      # the same in a window
```

`rvfitter init spectrum.fits` writes a config (`rvfitter.toml`) to edit; `rvfitter run rvfitter.toml` runs it.
The console shows the results and the warnings worth acting on (`-v` shows every step); `rvfitter.log`, beside the table, has everything.
Exit status: 0 clean, 1 error, 2 finished with a skipped file or failed method.
In Python:

```python
from rvfitter import config, pipeline, results
cfg = config.load('results_config.toml')               # or config.default_for(spectrum)
res = pipeline.run(cfg, 'my_spectra.zip')               # list of ObjectResult
print(results.to_table(res)[['object', 'rv_adopted', 'rv_adopted_err']])
results.write(res, 'results.csv', config=cfg)
```

The methods (`template_fit`, `ccf`, `linecentre`, `telluric_ref`, and opt-in `forward_mcmc` and `lsd`) are chosen from the resolving power unless you say otherwise.

### Output columns

`results.csv` has one row per object; `results_details.csv` has one row per region and method.
The main columns are `object`, `rv_<method>` with its error and flag per method, the adopted `rv_adopted` and `rv_adopted_err`, the error budget (`sys_template`, `sys_wavezp`, `sys_star_sky`, `rv_total_err`), the best template, the epoch and velocity-frame columns, and the provenance (`config_hash`, `version`).
`resolution_source` says where the resolving power came from (`header`, `config`, `documented` for the survey, or `estimated`).
If R had to be estimated from the pixel spacing (assuming Nyquist sampling), the result is flagged `resolution_estimated`; treat it as approximate and set R yourself.
The flag bits are in `rvfitter.results.FLAGS`.

## Coming from the old scripts

The earlier script-based code (`fullrv.py`, `utils.py` and friends) is no longer in the repository; it lives in the git history and in the Zenodo archive of earlier versions.
Its methods are now `ccf` (replacing the by-eye cross-correlation), `linecentre` and `template_fit`, combined hierarchically with a systematic error budget, and the old Python variables are settings in the GUI or in `rvfitter.toml`.

## Citing
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.6624927.svg)](https://doi.org/10.5281/zenodo.6624927)

Cite the Zenodo DOI (it resolves to the latest release); `CITATION.cff` has the details.

## Third-party data
`src/rvfitter/data/oh_sky_vacuum.csv` (OH night-sky lines, vacuum) is PypeIt's `OH_MODS_lines.dat`, generated by PypeIt from the Rousselot et al. (2000, A&A 354, 1134) OH line list.
It is redistributed under PypeIt's BSD 3-Clause licence (`src/rvfitter/data/PYPEIT_LICENSE.txt`).
`src/rvfitter/data/nist_lines.csv` is derived from the NIST Atomic Spectra Database.
The telluric transmission model (optical depths, vacuum, 6000–25 000 Å) is not shipped: HITRAN states no redistribution licence. Build it once into your user cache with `rvfitter templates telluric --build`, which fetches HITRAN line-by-line data (H2O, O2, CO2, CH4; about 90 MB) and records the source, fetch dates, checksums, citation and terms in the model's metadata. The telluric zero point and `telluric_ref` need it; without it they log this instruction and are skipped. The built model is for your own use and must not be redistributed. HITRAN is free of charge and must be cited: Gordon et al. (2026, JQSRT 353, 109807; HITRAN2024) and Gordon et al. (2022, JQSRT 277, 107949; HITRAN2020).
Model grids downloaded from Zenodo (Sonora Bobcat, Diamondback, Elf Owl, Flame Skimmer; SAND) and from the Hamburg repository (PHOENIX NewEra) are CC-BY-4.0: cite the model papers listed in `rvfitter.templates.KNOWN_GRIDS`.
