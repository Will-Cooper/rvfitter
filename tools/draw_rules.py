"""
Draw how rvfitter measures an RV and which atomic lines it uses, for docs/ (docs/how_it_works.png, docs/lines_used.png)

Thresholds are the package's own constants, and whether a line is used comes from `regions.select` on a flat spectrum,
so the pictures follow the code; run it again when a rule changes. Only the reasons are written here, and a line that is
not used everywhere but has none stops the script.

usage: python tools/draw_rules.py
"""
import logging
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from rvfitter import regions, templates  # noqa: E402
from rvfitter.config import GRID_ORDER, REGIME_EDGES  # noqa: E402
from rvfitter.features import features  # noqa: E402
from rvfitter.methods import _common, linecentre  # noqa: E402
from rvfitter.results import METHOD_AGREEMENT_RESEL  # noqa: E402
from rvfitter.types import Spectrum  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / 'docs'
BLUE, GOLD, GREY = '#004488', '#DDAA33', '#BBBBBB'
R_LOW, R_HIGH = REGIME_EDGES
R_SEARCH = 24. * 299792.458 / 1000.  # `_common.range_resolved` for the default range of ±500 km/s
GRIDS = {'phoenix-newera': 'PHOENIX NewEra', 'sonora-diamondback': 'Sonora Diamondback',
         'sonora-flameskimmer': 'Sonora Flame Skimmer'}
TEFF = 2300.  # [K] of the template windows shown; the lines do not depend on it
CASES = [('R 2600', 2600.), ('R 8000', 8000.), ('R 40 000', 40000.)]
REASONS = {  # why, and who or what shows it ('tested': the numbers are in the caveats of features.ecsv)
    'Li I 6710': 'Most field dwarfs have burnt their lithium: no line to measure (Kirkpatrick+99; tested)',
    'H-alpha 6565': 'Emission from the active chromosphere, not the photosphere (Kirkpatrick+99)',
    'K I 7667': 'Inside the O$_2$ A band of our atmosphere: used once the reduction has removed it',
    'K I 7701': 'Inside the O$_2$ A band of our atmosphere: used once the reduction has removed it',
    'Cs I 8946': 'Strong, but blends with the star\'s own 8942 Å feature: 10 to 20 km/s off (tested)',
    'Na I 11385': 'Inside the deep 1.13 μm water band of our atmosphere',
    'Na I 11407': 'Inside the deep 1.13 μm water band of our atmosphere',
    'K I 11776': 'Blended with molecular lines: 6 to 17 km/s off in noise-free models (tested)',
    'Fe I 11886': 'Blended with Fe I 11887, only 31 km/s away (tested)',
    'Fe I 11887': 'Blended with Fe I 11886, only 31 km/s away (tested)',
    'Fe I 11976': 'Blended with FeH at low resolution: 4 to 8 km/s off (McLean+03; tested)',
    'Al I 13127': 'Blended at low resolution: 10 to 77 km/s off (tested)',
    'K I 15167': 'Merges with K I 15173, only 105 km/s away (tested; one line at R 2000 in Cushing+05)',
    'K I 15173': 'Merges with K I 15167, only 105 km/s away (tested; one line at R 2000 in Cushing+05)',
}


def _box(ax, x, y, w, h, title, text='', edge=BLUE, fill='white'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1', fc=fill, ec=edge, lw=1.6))
    middle = x + w / 2
    if text:
        ax.text(middle, y + h - 1.3, title, ha='center', va='top', fontsize=12, weight='bold')
        ax.text(middle, y + (h - 3.2) / 2, text, ha='center', va='center', fontsize=10.5, linespacing=1.35)
    else:
        ax.text(middle, y + h / 2, title, ha='center', va='center', fontsize=12, weight='bold')


def _arrow(ax, start, end, label='', dx=1., ha='left'):
    ax.annotate('', end, start, arrowprops=dict(arrowstyle='-|>', lw=1.5, color='black', shrinkA=0, shrinkB=0))
    if label:
        ax.text((start[0] + end[0]) / 2 + dx, (start[1] + end[1]) / 2, label, ha=ha, va='center', fontsize=10.5,
                style='italic')


def _grid_text():
    """'PHOENIX NewEra (from 2300 K)'..., the recommended grids with their Teff coverage"""
    out = []
    for g in GRID_ORDER[0][1]:
        lo, hi = templates.KNOWN_GRIDS[g].coverage['teff']
        out.append(f'{GRIDS[g]} ({f"from {lo:.0f} K" if hi > 4000. else f"{lo:.0f} to {hi:.0f} K"})')
    return '\n'.join(out)


def flow():
    """The steps from a spectrum to the adopted RV, and under them what changes with the resolving power"""
    fig, (ax, bars) = plt.subplots(2, 1, figsize=(11.5, 15.), height_ratios=(3.6, 1.), layout='constrained')
    ax.set(xlim=(0, 100), ylim=(0, 104))
    ax.axis('off')
    _box(ax, 20, 98, 60, 5, 'Reduced 1D spectrum', fill='#EEF3F8')
    _arrow(ax, (50, 98), (50, 95.3))
    _box(ax, 20, 87.3, 60, 8, '1. Read', 'Wavelengths to vacuum; corrected for the Earth\'s motion')
    _arrow(ax, (50, 87.3), (50, 84.6))
    _box(ax, 4, 71.1, 92, 13.5, '2. Measure our own atmosphere in the star\'s spectrum',
         'Its absorption is divided out; pixels that lose more than half their light to it are dropped.\n'
         'Its lines should not move, so their shift is an error of the wavelengths: taken out\n'
         f'if well measured at R {R_LOW:.0f} or more, else counted in the error of the RV')
    _arrow(ax, (26, 71.1), (26, 67.6))
    _arrow(ax, (74, 71.1), (74, 67.6))
    _box(ax, 4, 31.2, 44, 36.4, '3a. Line centring',
         'No model, no temperature, no spectral type\n\n'
         'The same atomic lines are tried in every star.\n'
         'Gaussian, Lorentzian and Voigt profiles are\nfitted, and the best is kept.\n'
         'Velocity = its centre against the wavelength\nmeasured in the laboratory.\n\n'
         'A line counts only if it is\n'
         f'{linecentre.DETECTION:.0f}σ above the noise, and\n'
         f'{linecentre.STANDS_OUT:.0f}σ above the bands around it', fill='#EEF3F8')
    _box(ax, 52, 56.9, 44, 10.7, '3b. Starting temperature',
         'From the spectral type you give, or from\nevery spectral index of ultracool dwarfs\n'
         'that the spectrum covers, optical or near-IR')
    _arrow(ax, (74, 56.9), (74, 55.2))
    _box(ax, 52, 40.6, 44, 14.6, '3c. Choose the star\'s model once',
         f'Temperature fitted within {_common.TEFF_WINDOW:.0f} K of that start,\nwith gravity; then frozen.\n'
         + _grid_text())
    _arrow(ax, (74, 40.6), (74, 39.))
    _box(ax, 52, 31.2, 44, 7.8, '3d. Template fit',
         'The frozen model is slid in velocity\nuntil it matches the spectrum', fill='#EEF3F8')
    _arrow(ax, (26, 31.2), (26, 28))
    _arrow(ax, (74, 31.2), (74, 28))
    _box(ax, 12, 17.5, 76, 10.5, f'4. Do the two agree within {METHOD_AGREEMENT_RESEL:.0f} resolution elements?',
         'If one could not run on this spectrum, the other stands alone.\n'
         'If one tried the same data and none of its fits held, there is no RV')
    _arrow(ax, (31, 17.5), (31, 12.9), 'yes', -1., 'right')
    _arrow(ax, (75, 17.5), (75, 12.9), 'no')
    _box(ax, 4, 1.4, 54, 11.5, 'Adopted RV: the two combined',
         'Error: noise, line-to-line scatter,\nwavelength shift and choice of model', edge='black', fill='#EEF3F8')
    _box(ax, 62, 1.4, 34, 11.5, 'No RV, with the reason', 'Better than one forced\nout of bad data', edge='black')

    rows = [('Wavelength shift', [(1000, R_LOW, GOLD, 'in the error'), (R_LOW, 1e5, BLUE, 'removed if well measured')]),
            ('Line windows', [(1000, R_SEARCH, GOLD, 'move with the star\'s lines'),
                              (R_SEARCH, 1e5, BLUE,
                               f'find the star first, then line cores ({linecentre.MAX_FWHM:.0f} km/s)')]),
            ('Template windows', [(1000, R_LOW, GOLD, 'around atomic lines, CO'),
                                  (R_LOW, 1e5, BLUE, 'everything outside strong telluric bands')]),
            ('Start, if no type given', [(1000, R_HIGH, GOLD, 'spectral indices'),
                                         (R_HIGH, 1e5, BLUE, 'every model is tried')]),
            ('Rotation', [(1000, R_LOW, GOLD, 'not resolved: set to 0'), (R_LOW, 1e5, BLUE, 'fitted')]),
            ('Check (not adopted)', [(1000, R_HIGH, GOLD, 'cross-correlation'),
                                     (R_HIGH, 1e5, BLUE, 'star against telluric lines')])]
    for i, (_, parts) in enumerate(rows):
        for lo, hi, colour, text in parts:
            bars.barh(i, hi - lo, left=lo, height=.78, color=colour, ec='white', lw=2)
            bars.text(np.sqrt(lo * hi), i, text, ha='center', va='center', fontsize=10,
                      color='black' if colour == GOLD else 'white')
    bars.set(xscale='log', xlim=(1000, 1e5), ylim=(len(rows) - .5, -.5), xlabel='Resolving power R')
    bars.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=11)
    ticks = [1000, 2500, R_LOW, R_SEARCH, R_HIGH, 45000, 1e5]
    bars.set_xticks(ticks, [f'{t:,.0f}'.replace(',', ' ') if t >= 1e4 else f'{round(t, -2):.0f}' for t in ticks])
    bars.minorticks_off()
    bars.set_title('What changes with resolution', fontsize=13, weight='bold')
    fig.savefig(DOCS / 'how_it_works.png', dpi=150)


def _used(resolution, corrected):
    """Names of the lines that line centring and the template fit use in a flat spectrum of 6000-24 500 Å"""
    wave = np.exp(np.arange(np.log(6000.), np.log(24500.), 1. / (2.5 * resolution)))
    flux = 1. + np.random.default_rng(1).normal(0., .01, wave.size)
    spec = Spectrum(wave, flux, np.full(wave.size, .01), resolution=resolution)
    got = regions.select(spec, teff=TEFF, methods=['linecentre', 'template_fit'],
                         options=regions.SelectOptions(telluric_corrected=corrected))
    return {r.name for r in got['linecentre']}, got['template_fit']


def lines():
    """Every catalogue line: whether line centring uses it at three resolutions, and why not"""
    lines_ = sorted((f for f in features() if f.kind == 'line'), key=lambda f: f.wave_vac)
    used = {(r, c): _used(r, c)[0] for _, r in CASES for c in (False, True)}
    windows = _used(CASES[0][1], False)[1]
    fig, (grid, why) = plt.subplots(1, 2, figsize=(13., 9.), width_ratios=(1.2, 2.4), sharey=True,
                                    layout='constrained')
    for i, f in enumerate(lines_):
        states = [BLUE if f.name in used[r, False] else GOLD if f.name in used[r, True] else GREY for _, r in CASES]
        fitted = BLUE if any(w.wmin <= f.wave_vac <= w.wmax for w in windows) else GREY
        for x, colour in enumerate([*states, fitted]):
            grid.add_patch(plt.Rectangle((x + .06 + .25 * (x == 3), i - .4), .88, .8, color=colour))
            grid.text(x + .5 + .25 * (x == 3), i, 'yes' if colour == BLUE else 'if corr.' if colour == GOLD else 'no',
                      ha='center', va='center', fontsize=9.5, color='white' if colour == BLUE else 'black')
        if set(states) != {BLUE} and f.name not in REASONS:
            raise ValueError(f'{f.name} is not used everywhere and REASONS has no reason for it')
        why.text(0., i, REASONS.get(f.name, 'Used'), va='center', fontsize=11,
                 color='black' if f.name in REASONS else '#777777')
    grid.set_yticks(range(len(lines_)), [f.name for f in lines_], fontsize=11)
    grid.set(xlim=(0, 4.3), ylim=(len(lines_) - .4, -.6))
    grid.set_xticks([.5, 1.5, 2.5, 3.75], [*(n.replace('R ', 'Lines\nR ') for n, _ in CASES), 'Template\nR 2600'],
                    fontsize=10)
    grid.set_title('Used from the ground?', fontsize=12, weight='bold')
    why.set_title('Why it is left out, where it is', fontsize=12, weight='bold', loc='left')
    why.set(xlim=(0, 1), xticks=[])
    for a in (grid, why):
        a.tick_params(length=0, labelleft=a is grid)
        a.spines[:].set_visible(False)
    fig.suptitle('Atomic lines in rvfitter: which are used, and why the others are not', fontsize=15, weight='bold')
    fig.supxlabel(
        'Lines: line centring, the same for every star; "if corr.": only when the reduction has removed the '
        f'atmosphere. Template: windows of the template fit below R {R_LOW:.0f}\n(here for a star of {TEFF:.0f} K); '
        'above, it uses everything outside strong telluric bands. A blend spoils the centre of a single line\n'
        'but not the template fit, whose model contains the blend too. Which of these lines a star has is decided by\n'
        'its spectrum: a line counts at '
        f'{linecentre.DETECTION:.0f}σ above the noise and {linecentre.STANDS_OUT:.0f}σ above the spectrum around it. '
        '\nOne more than 5σ away from the star\'s other lines is set aside (2 of 987 in the public spectra).',
        fontsize=10.5)
    fig.savefig(DOCS / 'lines_used.png', dpi=150)


if __name__ == '__main__':
    logging.disable(logging.WARNING)
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'dejavuserif'})
    flow()
    lines()
