"""The Setup tab: the few settings most runs need, filled in from the spectra, each saying where its value came from."""
from __future__ import annotations

import copy
import dataclasses
import typing
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..config import METHOD_LABELS, for_spectral_type, method_advice, regime_for, resolution_too_low
from ..io import CUBE_RADIUS_DEFAULT
from . import theme
from .forms import METHOD_TIPS, TIPS, Editor, guide_url, make_editor

# (config path, label); the editors are the Advanced form's (`forms.make_editor`), bound to the same fields
FIELDS = (
    ('input.resolution', 'Resolving power'),
    ('input.medium', 'Wavelengths'),
    ('methods.enabled', 'Methods'),
    ('velocity_frame.correction', 'Velocity correction'),
    ('templates.grid', 'Templates'),
)
SOURCE_TEXT = {'header': 'from header', 'estimated': 'estimated: check', 'implausible': 'estimate out of range: type R',
               'default': 'default', 'user': 'set by you', 'spt': 'from the spectral type',
               'documented': 'documented for this survey'}
FRAME_PATH = 'velocity_frame.correction'
# the README / settings-guide box on the two settings that move RVs by tens of km/s
BIG_SETTINGS_LINK = f' <a href="{guide_url("two-settings")}">Why this matters</a>'
SOURCE_ROLE = {'estimated': 'flagged', 'implausible': 'failed'}  # theme colour roles of the tags that need a look
R_PATH = 'input.resolution'
GRID_PATH = 'templates.grid'
METHODS_PATH = 'methods.enabled'
BAND_TEXT = {'optical': 'optical', 'nir': 'near-infrared', 'mixed': 'optical and near-infrared'}
NO_DATA = 'Open spectra to fill these in from the data.'


def _field(cls: type, path: str) -> tuple[Any, dataclasses.Field]:
    """Type hint and dataclass field of a dotted config path"""
    *parents, leaf = path.split('.')
    for p in parents:
        cls = typing.get_type_hints(cls)[p]
    return typing.get_type_hints(cls)[leaf], next(f for f in dataclasses.fields(cls) if f.name == leaf)


def _get(cfg: Any, path: str) -> Any:
    section, leaf = path.split('.')
    return getattr(getattr(cfg, section), leaf)


def _set(cfg: Any, path: str, value: Any) -> None:
    section, leaf = path.split('.')
    setattr(getattr(cfg, section), leaf, value)


class SetupPanel(QWidget):
    """
    The common settings, bound to ``cfg`` (the one Config of the session; `get_config` returns a copy with the boxes
    applied). A box the user edits is 'set by you' and `autofill` no longer changes it.
    """

    advancedRequested = Signal()
    cubeRequested = Signal()

    def __init__(self, cfg: Any, template_status: Callable[[Any], dict], frame_status: Callable[[Any, Any], Any],
                 parent: QWidget | None = None):
        super().__init__(parent)
        self._template_status = template_status  # Backend.template_status
        self._frame_status = frame_status  # the Backend's
        # what the velocity correction will do for the detected spectrum, and how big it is
        self.status = {FRAME_PATH: QLabel()}
        for lab in self.status.values():
            lab.setWordWrap(True)
            lab.setOpenExternalLinks(True)
        self.grid_status = QLabel()
        self.spt = QLineEdit()  # fills templates.teff_prior and the Templates box; not a setting of its own
        self.spt.setPlaceholderText('optional, e.g. M8 or L2.5')
        self.spt.setToolTip('The spectral type of the star (of every object opened). It chooses the template grid and '
                            'the temperatures to search, which is faster and more reliable than searching them all.')
        self.spt.textEdited.connect(self._spt_edited)
        self.spt_status = QLabel()
        self.spt_error = ''  # why the box's text is not a usable spectral type (Measure RVs then refuses)
        self._spt_teff: float | None = None  # the Teff prior the box last set
        self._plain_grid = copy.deepcopy(cfg.templates.grid)  # the Templates box without a spectral type
        self.cfg = copy.deepcopy(cfg)
        self.editors: dict[str, Editor] = {}
        self.tags: dict[str, QLabel] = {}
        self.sources: dict[str, str] = {}
        self.details: dict[str, str] = {}  # extra tag text, e.g. the medium the header gives
        self._auto_options = copy.deepcopy(cfg.methods.options)  # the method options auto-fill last set
        self.detected = QLabel(NO_DATA)
        self.detected.setWordWrap(True)
        self.advice: dict[str, Any] = {}  # method -> config.MethodAdvice for the detected spectrum
        self._detected: tuple[Any, str] | None = None  # (spectrum, where its R came from) of the advice
        self._regime: tuple[str | None, str | None] = None, None  # `regime_for` of the advice
        self.recommended = QLabel()  # which methods suit the detected R and band
        self.method_note = QLabel()  # why a ticked method is not recommended
        self.method_note.setWordWrap(True)
        self.recommended.setWordWrap(True)
        self.cube_text = QLabel()  # the IFU extraction (input.cube), shown when a cube is loaded
        self.cube_btn = QPushButton('Choose…')
        self.cube_btn.setToolTip('Move or resize the extraction aperture on the collapsed cube.')
        self.cube_btn.clicked.connect(self.cubeRequested)
        self._brightest: tuple[int, int] | None = None  # brightest spaxel of the loaded cube; None: no cube
        form = QFormLayout()
        self.form = form
        spt_row = QHBoxLayout()
        spt_row.addWidget(self.spt)
        spt_row.addWidget(self.spt_status, 1)
        form.addRow('Spectral type', spt_row)
        for path, label in FIELDS:
            tp, f = _field(type(cfg), path)
            ed = make_editor(tp, f, path, TIPS)
            ed.widget.setToolTip(TIPS[path])
            tag = QLabel()
            row = QHBoxLayout()
            row.addWidget(ed.widget)
            row.addWidget(tag)
            if path == GRID_PATH:
                row.addWidget(self.grid_status)
            if path in self.status:
                row.addWidget(self.status[path], 1)
            if path == METHODS_PATH:
                row.addWidget(self.method_note, 1)
                for box in ed.boxes.values():
                    box.toggled.connect(self._show_method_note)
            row.addStretch(1)
            form.addRow(label, row)
            self.editors[path], self.tags[path] = ed, tag
            self._watch(ed, path)
        cube_row = QHBoxLayout()
        cube_row.addWidget(self.cube_text)
        cube_row.addWidget(self.cube_btn)
        cube_row.addStretch(1)
        form.addRow('IFU extraction', cube_row)
        form.setRowVisible(cube_row, False)
        self._cube_row = cube_row
        self.advanced_btn = QPushButton('Advanced settings…')
        self.advanced_btn.setToolTip('Every setting, including those not shown here.')
        self.advanced_btn.clicked.connect(self.advancedRequested)
        lay = QVBoxLayout(self)
        lay.addWidget(self.detected)
        lay.addWidget(self.recommended)
        lay.addLayout(form)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_row.addWidget(self.advanced_btn)
        lay.addLayout(btn_row)
        lay.addStretch(1)
        self._load(self.cfg, {path: 'default' for path, _ in FIELDS})

    def _watch(self, ed: Editor, path: str) -> None:
        """Mark ``path`` 'set by you' on any user edit (signals that programmatic changes do not emit)"""
        w = ed.widget
        for edit in [w] * isinstance(w, QLineEdit) + w.findChildren(QLineEdit):
            edit.textEdited.connect(lambda _t, p=path: self._mark_user(p))
        for combo in [w] * isinstance(w, QComboBox) + w.findChildren(QComboBox):
            combo.activated.connect(lambda _i, p=path: self._mark_user(p))
        for btn in w.findChildren(QAbstractButton):
            btn.clicked.connect(lambda _c=False, p=path: self._mark_user(p))

    def _mark_user(self, path: str) -> None:
        self.sources[path] = 'user'
        self._show_tag(path)
        if path == GRID_PATH:
            self.show_grid_status()
        if path in self.status:
            self._show_status()
        if path == R_PATH and self._detected:
            try:
                self._show_advice(*self._detected)
            except ValueError:  # not (yet) a number: keep the advice for the last one
                pass

    def _spt_edited(self, text: str) -> None:
        """Set the Teff prior and, unless the user chose the grid, the grid from the spectral type (empty or not yet
        a spectral type: neither)"""
        teff, grid = None, self._plain_grid
        error = ''
        if text.strip():
            try:
                teff, grid = for_spectral_type(text, regime=self._regime[0], band=self._regime[1])
            except ValueError as exc:
                error = str(exc)
        self.cfg.templates.teff_prior = self._spt_teff = teff
        self.cfg.templates.teff_prior_err = None  # the error of the Teff this one replaces
        if self.sources[GRID_PATH] != 'user':
            self.editors[GRID_PATH].set(grid)
            self.sources[GRID_PATH] = 'default' if teff is None else 'spt'
            self._show_tag(GRID_PATH)
        self._show_spt_status(error)
        if not error:
            self.show_grid_status()

    def _show_spt_status(self, error: str = '') -> None:
        """Beside the spectral type: the temperature it stands for, what happens without one, or why it is no type"""
        teff = self.cfg.templates.teff_prior
        self.spt_error = error
        self.spt_status.setText(error or (f'about {teff:.0f} K' if teff is not None else
                                          'not given: every template temperature is tried (slower)'))
        self.spt_status.setStyleSheet(f'color: {theme.colour("flagged", self.spt_status.palette()).name()}'
                                      if error else '')

    def show_grid_status(self) -> None:
        """Say whether each selected grid is present locally and over which Teff range"""
        try:
            status = self._template_status(self.get_config())
        except FileNotFoundError as exc:  # a templates.local_dir that is not a usable grid
            self.grid_status.setText(f'not usable: {exc}')
            return
        parts = [(f'{g}: ' if len(status) > 1 else '') + (f'downloaded, {t[0]:.0f}–{t[1]:.0f} K' if t else
                                                          'not downloaded: downloaded when you press Measure RVs')
                 for g, t in status.items()]
        self.grid_status.setText('; '.join(parts))

    def _show_tag(self, path: str) -> None:
        src, tag = self.sources[path], self.tags[path]
        tag.setText(SOURCE_TEXT[src] + (f' ({self.details[path]})' if self.details.get(path) and src != 'user'
                                        else ''))
        role = SOURCE_ROLE.get(src)
        tag.setStyleSheet(f'color: {theme.colour(role, tag.palette()).name()}' if role else '')

    def _load(self, cfg: Any, sources: dict[str, str]) -> None:
        self.cfg = copy.deepcopy(cfg)
        for path, ed in self.editors.items():
            ed.set(_get(self.cfg, path))
            self.sources[path] = sources[path]
            self._show_tag(path)
        if self.cfg.templates.teff_prior != self._spt_teff or self.spt_error:  # the prior is no longer the box's
            self.spt.clear()
            self._spt_teff = None
            if self.sources[GRID_PATH] == 'spt':
                self.sources[GRID_PATH] = 'user'
                self._show_tag(GRID_PATH)
        self._show_spt_status()
        self.show_grid_status()
        self.show_cube(self._brightest)
        if self._detected:  # programmatic sets emit no edit signal: the advice follows the new R and methods here
            self._show_advice(*self._detected)

    def set_config(self, cfg: Any) -> None:
        """Show ``cfg`` (opened settings, the Advanced dialog): boxes whose value changes become 'set by you'"""
        current = self.get_config()
        self._load(cfg, {p: 'user' if _get(cfg, p) != _get(current, p) else self.sources[p] for p in self.editors})

    def show_cube(self, brightest: tuple[int, int] | None) -> None:
        """Show the IFU extraction row for a loaded cube whose brightest spaxel is ``brightest`` (None hides it)"""
        self._brightest = brightest
        self.form.setRowVisible(self._cube_row, brightest is not None)
        if brightest is None:
            return
        c = self.cfg.input.cube
        radius = CUBE_RADIUS_DEFAULT if c.radius is None else c.radius
        where = f'brightest spaxel {brightest}' if c.position is None else \
            f'spaxel ({c.position[0]:g}, {c.position[1]:g})'
        self.cube_text.setText(f'{where}, radius {radius:g} spaxels')

    def get_config(self) -> Any:
        """A copy of the session config with the boxes applied"""
        for path, ed in self.editors.items():
            _set(self.cfg, path, ed.get())
        return copy.deepcopy(self.cfg)

    def autofill(self, name: str, spectrum: Any, defaults: Any, description: str) -> None:
        """
        Fill the boxes not set by the user from the first spectrum of object ``name`` and its regime ``defaults``
        (`config.default_for`). The R box only shows the spectrum's R (``input.resolution`` stays empty, so every
        spectrum keeps its own); the medium box stays 'auto' (each file's header is read).
        """
        meta = spectrum.meta
        r_src = meta.get('resolution_source', 'header')
        self.detected.setText(f'Detected for {name}: {description}')
        if self.sources[R_PATH] != 'user':
            src = 'implausible' if meta.get('resolution_implausible') else \
                r_src if r_src in ('estimated', 'documented') else 'header'
            self.editors[R_PATH].set(None)
            self.editors[R_PATH].edit.setPlaceholderText(f'{spectrum.resolution:.0f}')
            self.sources[R_PATH] = src
            self._show_tag(R_PATH)
        if self.sources['input.medium'] != 'user':
            self.sources['input.medium'] = 'header' if str(meta.get('medium_source', '')).startswith('header') \
                else 'default'
            self.details['input.medium'] = meta.get('medium_in', '')
            self._show_tag('input.medium')
        if self.sources['methods.enabled'] != 'user':
            self.editors['methods.enabled'].set(defaults.methods.enabled)
            if self.cfg.methods.options == self._auto_options:  # options from settings or Advanced are kept
                self.cfg.methods.options = copy.deepcopy(defaults.methods.options)
                self._auto_options = copy.deepcopy(defaults.methods.options)
            self.sources['methods.enabled'] = 'default'
            self._show_tag('methods.enabled')
        self._show_advice(spectrum, r_src)

    def _show_advice(self, spectrum: Any, r_src: str) -> None:
        """Say which methods suit the R (the box's, else the spectrum's) and band, and why on each method's box"""
        self._detected = spectrum, r_src
        R = self.editors[R_PATH].get() if self.sources[R_PATH] == 'user' else None
        estimated = R is None and r_src == 'estimated'
        R = spectrum.resolution if R is None else R
        regime, band = self._regime = regime_for(R, (spectrum.wmin, spectrum.wmax))
        if self.sources[GRID_PATH] == 'spt':  # the grid of a spectral type depends on the R and the band
            self.editors[GRID_PATH].set(for_spectral_type(self.spt.text(), regime=regime, band=band)[1])
            self.show_grid_status()
        self.advice = method_advice(regime, R)
        names = [METHOD_LABELS[m] for m, a in self.advice.items() if a.recommended]
        r_text = 'unknown R' if R is None else f'R {R:.0f}' + (' (estimated)' if estimated else '')
        too_low = resolution_too_low(R)
        lead = 'The methods are left at the low-R defaults' if too_low else 'Recommended'
        self.recommended.setText(f'{too_low}. ' * bool(too_low) +
                                 f'{lead} for {r_text}, {BAND_TEXT[band]}: {", ".join(names)}. '
                                 'Hover over a method for why.')
        self.recommended.setStyleSheet(f'color: {theme.colour("flagged", self.recommended.palette()).name()}'
                                       if too_low else '')
        for m, box in self.editors[METHODS_PATH].boxes.items():
            box.setToolTip(f'{METHOD_TIPS[m]}\n{self.advice[m].reason}')
        self._show_method_note()
        self._show_status()

    def _show_status(self) -> None:
        """The velocity-frame row: what happens to the detected spectrum and its size (gold when the frame is
        unknown: Measure RVs then asks)"""
        if not self._detected:
            return
        spectrum, cfg = self._detected[0], self.get_config()
        st = self._frame_status(spectrum, cfg)
        lab = self.status[FRAME_PATH]
        lab.setText(st.text + '.' + BIG_SETTINGS_LINK)
        lab.setStyleSheet(f'color: {theme.colour("flagged", lab.palette()).name()}' if st.state == 'unknown' else '')

    def _show_method_note(self) -> None:
        """A gold note on each ticked method that is not recommended for the detected spectrum (never blocks it)"""
        boxes = self.editors[METHODS_PATH].boxes
        self.method_note.setText('\n'.join(f'{METHOD_LABELS[m]}: {a.reason}' for m, a in self.advice.items()
                                           if not a.recommended and boxes[m].isChecked()))
        self.method_note.setStyleSheet(f'color: {theme.colour("flagged", self.method_note.palette()).name()}')
