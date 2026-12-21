# Tests

## Running subsets
- Markers (`pyproject.toml`): `data` needs local test data, `gui` needs PySide6, `slow` is long injection and MCMC runs, `network` needs internet. CI runs everything unmarked, then `gui` on its own.
- One area: `pytest tests/test_ccf.py -m "not slow"`. File names follow the modules.
- `data` tests need `RVFITTER_TESTDATA` set to the test-data folder and skip without it. Some also read model grids from `RVFITTER_CACHE`.
- Headless GUI: `QT_QPA_PLATFORM=offscreen`. Run one heavy test process at a time: template fits take up to 1 GB each.

## Helpers
- `synth.py`: `make_template` and `make_spectrum(rv, resolution, snr, vsini, ...)`, a toy line forest with a known RV; returns the `Spectrum` and the truth.
- `injection.py`: `run` repeats a method over seeded noise and `check` asserts |bias| < 0.2σ and pull width 0.8-1.2. Segments are off by default, because the Birge factor over a few segments is at least 1 and makes errors conservative by design.
- `telluric_synth.py`: a tiny telluric model in the real format. `conftest.py` points every test at it; ask for the `real_telluric_model` fixture to use the HITRAN one (skips if not built).
- `plotting_synth.py`: an `ObjectResult` with everything the plots need. `gui_fakes.py`: `FakeBackend` and a toy config tree.

## The J1745-1640 benchmark
- `test_benchmark_j1745_methods.py` runs `ccf` and `template_fit` on a GTC/OSIRIS spectrum against the literature 26.2 ± 2.3 km/s. It guards against regressions (z < 4) and does not require agreement: the original reduction has a distorted arc solution, so its RVs are high for a reason outside the code. Never tune a method to lower z.
- `examples/gtc_osiris/` (original reduction) is a fingerprint of the code: line centring gives 34.99 ± 5.55 km/s, and a change in that number needs an explanation. `examples/gtc_osiris_rereduced/` is the science check. Values and tables: `docs/methods.md`.
- `test_j1745_like_injection` (slow) injects a model into the benchmark's own pixels, errors and masks.
