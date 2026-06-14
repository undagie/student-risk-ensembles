"""Paper-quality plotting and table export helpers.

A small style preset, dual-format figure saving (PNG plus PDF), and table
serialization to CSV, Markdown, and LaTeX. The Okabe-Ito palette is used
by default because it is colorblind-safe and widely accepted in journal
production workflows.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

OKABE_ITO = (
    '#E69F00', '#56B4E9', '#009E73', '#F0E442',
    '#0072B2', '#D55E00', '#CC79A7', '#000000',
)

PAUL_TOL_BRIGHT = (
    '#4477AA', '#EE6677', '#228833', '#CCBB44',
    '#66CCEE', '#AA3377', '#BBBBBB',
)


def setup_paper_style(font_size: int = 10, palette: Sequence[str] = OKABE_ITO,
                       use_latex: bool = False) -> None:
    """Configure matplotlib for camera-ready output.

    Call once at the top of a notebook before any plotting. ``use_latex``
    enables matplotlib's mathtext (not real LaTeX) for math labels.
    """
    import matplotlib as mpl
    mpl.rcParams.update({
        'figure.dpi': 110,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': font_size,
        'axes.titlesize': font_size + 1,
        'axes.labelsize': font_size,
        'xtick.labelsize': font_size - 1,
        'ytick.labelsize': font_size - 1,
        'legend.fontsize': font_size - 1,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.5,
        'lines.linewidth': 1.5,
        'lines.markersize': 4,
        'axes.prop_cycle': mpl.cycler(color=list(palette)),
        'text.usetex': False,
        'mathtext.default': 'regular' if not use_latex else 'it',
    })


def save_figure(fig, path: str | Path, formats: Sequence[str] = ('png', 'pdf'),
                close: bool = False) -> list[Path]:
    """Save a figure to multiple formats with the same stem."""
    out = []
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        target = base.with_suffix(f'.{ext}')
        fig.savefig(target)
        out.append(target)
    if close:
        import matplotlib.pyplot as plt
        plt.close(fig)
    return out


def _to_markdown_fallback(df: pd.DataFrame, floatfmt: str = '.4f') -> str:
    cols = list(df.columns)
    rows = df.astype(object).values.tolist()
    fmt = lambda v: format(v, floatfmt) if isinstance(v, float) else str(v)
    head = '| ' + ' | '.join(cols) + ' |'
    sep = '| ' + ' | '.join(['---'] * len(cols)) + ' |'
    body = '\n'.join('| ' + ' | '.join(fmt(v) for v in r) + ' |' for r in rows)
    return f'{head}\n{sep}\n{body}'


def save_table(df: pd.DataFrame, path: str | Path,
               formats: Sequence[str] = ('csv', 'md', 'tex'),
               float_format: str = '%.4f',
               caption: Optional[str] = None,
               label: Optional[str] = None,
               index: bool = False) -> list[Path]:
    """Persist a DataFrame in CSV, Markdown, and LaTeX with one call.

    LaTeX output uses booktabs style if available and includes the optional
    caption and label so it can be ``\\input{}``-ed directly into the paper.
    """
    out = []
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)

    if 'csv' in formats:
        csv_path = base.with_suffix('.csv')
        df.to_csv(csv_path, index=index, float_format=float_format)
        out.append(csv_path)

    if 'md' in formats:
        md_path = base.with_suffix('.md')
        try:
            md = df.to_markdown(index=index, floatfmt=float_format.replace('%', ''))
        except (ImportError, Exception):
            md = _to_markdown_fallback(df)
        md_path.write_text(md, encoding='utf-8')
        out.append(md_path)

    if 'tex' in formats:
        tex_path = base.with_suffix('.tex')
        try:
            tex = df.to_latex(index=index, float_format=float_format,
                              caption=caption, label=label,
                              escape=True, position='ht')
        except TypeError:
            tex = df.to_latex(index=index, float_format=float_format)
        tex_path.write_text(tex, encoding='utf-8')
        out.append(tex_path)

    return out


def format_p_value(p: float, with_stars: bool = True) -> str:
    """Render a p-value the way reviewers expect to see it."""
    if pd.isna(p):
        return 'n/a'
    if p < 1e-4:
        s = '<0.0001'
    else:
        s = f'{p:.4f}'
    if with_stars:
        s += ' ' + significance_stars(p)
    return s


def significance_stars(p: float) -> str:
    """Three-tier convention: *** p<0.001, ** p<0.01, * p<0.05, ns otherwise."""
    if pd.isna(p):
        return 'n/a'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def annotate_bars(ax, fmt: str = '{:.3f}', y_offset: float = 0.01,
                   fontsize: Optional[int] = None) -> None:
    """Print numeric value above each bar in a bar chart."""
    for patch in ax.patches:
        h = patch.get_height()
        if h is None or h != h:
            continue
        ax.text(patch.get_x() + patch.get_width() / 2,
                h + y_offset,
                fmt.format(h),
                ha='center', va='bottom',
                fontsize=fontsize)
