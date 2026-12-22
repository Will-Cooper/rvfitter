# GUI (PySide6)

`app.py` starts it, `window.py` holds the main window, `setup.py` the Setup tab, `forms.py` the Advanced settings, `regions_editor.py` the draggable regions, `cube.py` the IFU aperture, `diagnostics.py` the figures.

## Structure
- All access to the core goes through the `Backend` protocol in `backend.py`, so that tests run on a fake. A new core call needs a method in the protocol, in `LazyBackend` and in `tests/gui_fakes.py`.
- Forms are generated from the `Config` dataclasses: a new option appears without GUI code. It needs a `TIPS` entry in `forms.py` and an entry in `docs/settings.md`, to which the form links; tests fail without them.
- The Setup tab reuses the Advanced editors bound to the same config fields. Never write a second editor for a setting.
- Science defaults and advice live in `config.py` (`setting_advice`, `method_advice`, `grid_advice`), so the GUI and the command line recommend the same thing.
- Runs go through `RunWorker` and other slow work through `JobWorker` (`worker.py`); widgets are touched only in the main thread, by signals.
- `qtplatform.configure_platform` runs before the `QApplication` exists and never overrides `QT_QPA_PLATFORM`.
- `theme.py` colours carry meaning (blue primary, gold needs attention, rose failed) over the native palette, which is never replaced.

## Behaviour
- The Setup tab fills itself from the data, and each value says where it came from (`SOURCE_TEXT`). A value the user set is never overwritten by autofill.
- A spectrum in an unknown velocity frame is never measured on a guess, because a wrong answer moves the RV by up to 30 km/s: the GUI asks.
- Advice is shown only when it says something specific about this spectrum. No filler such as "the default suits this spectrum": an empty reason hides the line.
- Results state their own limits in plain words (for example, based on only one region) beside the RV.
