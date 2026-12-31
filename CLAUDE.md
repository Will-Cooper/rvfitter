# rvfitter

Python package, command line and Qt GUI that measure radial velocities of ultracool dwarfs from reduced 1D spectra. Several independent techniques run on the same spectrum; their per-region RVs are combined hierarchically into one adopted RV with a systematic error budget.

## Map
- `src/rvfitter/`: `cli.py`, `config.py` (TOML config, defaults and per-setting advice), `io.py` (all readers, survey conventions), `regions.py` + `features.py` (window selection), `star.py` (the star's one template, fitted before any velocity), `pipeline.py` (orchestration), `combine.py`, `systematics.py`, `templates.py` + `grid_sources.py` (model grids), `results.py` (flags, tables), `plotting.py`, `types.py`.
- `src/rvfitter/methods/`: the RV techniques. Own CLAUDE.md.
- `src/rvfitter/calibration/`: wavelength zero points, slit and refraction terms, telluric model. Own CLAUDE.md.
- `src/rvfitter/gui/`: PySide6 front end. Own CLAUDE.md.
- `src/rvfitter/data/`: packaged tables: `features.ecsv` (the only place wavelength windows are written), `instruments.csv` (per-instrument scales and accuracies), `mamajek_teff.csv`, `nist_lines.csv`, `oh_sky_vacuum.csv`. Each value carries its source; an unsourced one stays empty.
- `tests/`: pytest suite and synthetic-data helpers. Own CLAUDE.md.
- `tools/`: rebuild the NIST line reference and the telluric model; `draw_rules.py` redraws `docs/how_it_works.png` and `docs/lines_used.png` from the code (run it when a rule or a line changes). `packaging/`: PyInstaller launcher and smoke test.
- `docs/`: `install.md`, `settings.md` (every setting and why its default is what it is), `methods.md` (benchmark, zero points, validation). `examples/`: runnable configs with data.

## Commands
- Environment: `conda env create -f environment.yml` (Python 3.12, installs `-e ".[all]"`); the package supports Python 3.11 and later.
- From a git worktree prefix commands with `PYTHONPATH=src`, else the editable install of another checkout is imported.
- Tests as in CI: `pytest -m "not data and not gui and not slow and not network"`, and `QT_QPA_PLATFORM=offscreen pytest -m gui`.
- Lint: `ruff check src tests` (line length 120).
- Run: `rvfitter doctor`, `rvfitter measure spectrum.fits --spt M8`, `rvfitter init spectrum.fits` then `rvfitter run rvfitter.toml`, `rvfitter gui`.
- Never start Python with `src/rvfitter/` as the working directory: `types.py` there shadows the standard library module.

## Rules
- Wavelengths are vacuum Å and velocities km/s everywhere inside the package; convert only through `medium.py`.
- Readers convert air wavelengths to vacuum through `medium.py` on input; after that, only two changes are ever made to the wavelengths: the barycentric (or heliocentric) correction, and the shift of the star's own telluric lines where they fix it. Other zero points are measured, reported and fed to the error; correcting them belongs to the reduction.
- Error terms are physical quantities (a grid step, a slit offset, an arc RMS), not statistical tuning. No method is tuned towards a literature RV.
- New physics works from the data and headers with no extra required setting; prefer a plain-words message after the run to a question before it. The user knows an instrument and a rough spectral type, nothing more.
- Fail loudly on bad input or an unknown option. A method that fails is recorded and the object carries on; an undefined error term stays NaN and is never replaced by a guess.
- Results do not depend on `n_procs` or on the other objects in the run: seeds come from the run seed and the object name.
- A changed setting or default needs `docs/settings.md` and the GUI `TIPS` changed with it; tests compare them.
- The version comes from git tags (`hatch-vcs`); never write it by hand. The HITRAN telluric model must not be committed or shipped: its licence states no right to redistribute.
