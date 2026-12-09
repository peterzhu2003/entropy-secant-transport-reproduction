"""Redraw manuscript figures from archived data, without rerunning solvers."""
from pathlib import Path
import csv
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter, NullFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'code' / 'results'
MAN = ROOT / 'manuscript'
BLUE, ORANGE, GREEN = '#166A85', '#C76B3A', '#6675A5'

def style():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 10, 'axes.labelsize': 11,
        'axes.titlesize': 11, 'legend.fontsize': 9, 'xtick.labelsize': 9,
        'ytick.labelsize': 9, 'axes.linewidth': .8, 'lines.linewidth': 1.7,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'savefig.dpi': 400,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.labelpad': 5,
    })

def export(fig, name):
    for ext in ('png', 'pdf'):
        path = OUT / f'{name}.{ext}'
        fig.savefig(path, facecolor='white')
        shutil.copy2(path, MAN / path.name)
    plt.close(fig)

def tensor():
    style()
    rows = list(csv.DictReader((OUT / 'G_full_tensor.csv').open()))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.45), sharey=True)
    fig.subplots_adjust(left=.10, right=.98, bottom=.18, top=.78, wspace=.15)
    for i, (ax, ratio) in enumerate(zip(axs, ('10', '100'))):
        for model, color, marker, ls, label in [
            ('full_tensor', BLUE, 'o', '-', 'Full tensor'),
            ('diagonal_control', ORANGE, 's', '--', 'Cross term omitted')]:
            rr = [r for r in rows if r['ratio'] == ratio and r['model'] == model]
            ax.loglog([int(r['N']) for r in rr], [float(r['L2']) for r in rr],
                      marker=marker, color=color, ls=ls, ms=5.5,
                      mfc=color if model == 'full_tensor' else 'white', mew=1.2, label=label)
        full = [r for r in rows if r['ratio'] == ratio and r['model'] == 'full_tensor']
        # Arbitrarily offset asymptotic guide; it is not a fitted data series.
        ns = np.array([int(r['N']) for r in full[-2:]])
        guide = float(full[-1]['L2']) * .55 * (ns / ns[-1]) ** -2.
        ax.loglog(ns, guide, ':', lw=1.1, color='#76818A')
        ax.text(np.sqrt(ns[0]*ns[1]), np.sqrt(guide.prod())*.72,
                r'$O(N^{-2})$', color='#596872', ha='center', va='top', fontsize=9)
        ticks = [16, 32, 64] if ratio == '10' else [16, 32, 64, 128]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set(xlabel=r'Cells per direction, $N$', ylim=(9e-6, 8e-3))
        ax.set_title(rf'({chr(97+i)}) $\chi={ratio}$', loc='left', pad=10, fontweight='bold')
        ax.grid(which='major', axis='y', color='#DFE6EA', linewidth=.65)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(which='both', top=False, right=False)
    axs[0].set_ylabel(r'$L^2$ error')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.55, 1.0),
               ncol=2, frameon=False, handlelength=2.6, columnspacing=2.7)
    export(fig, 'G_full_tensor')

def _scientific(value):
    if .01 <= abs(value) < 1000:
        return f'{value:.3g}'
    mantissa, exponent = f'{value:.2e}'.split('e')
    return rf'{float(mantissa):.2f}\times 10^{{{int(exponent)}}}'


def heterogeneous():
    """Phase-by-time panels, inspired by reference paper Figs. 4--5.

    The two rows are c and K*c**alpha for our own Case 2, with a common
    linear color scale within each row. Cell values are never smoothed.
    """
    style()
    d = np.load(OUT / 'H_heterogeneous.npz')
    concentration = d['snapshots']
    sorbed = d['K'][None, :] * concentration ** d['alpha'][None, :]
    n = int(np.sqrt(concentration.shape[1]))
    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, .045],
                         left=.075, right=.93, bottom=.16, top=.90,
                         wspace=.25, hspace=1.18)
    fig.text(.075, .968, r'Dissolved concentration, $c$', fontsize=11, fontweight='bold')
    fig.text(.075, .493, r'Sorbed storage, $s=Kc^\alpha$', fontsize=11, fontweight='bold')
    for row, (values, symbol) in enumerate([(concentration, 'c'), (sorbed, 's')]):
        for col, (t, field) in enumerate(zip(d['snapshot_times'], values)):
            ax = fig.add_subplot(gs[row, col])
            im = ax.imshow(field.reshape(n, n).T, origin='lower', extent=[0, 1, 0, 1],
                           vmin=0, vmax=float(values.max()), cmap='turbo', interpolation='nearest')
            ax.set_title(rf'$t={t:.2f}$', fontsize=10, pad=6)
            ax.set(xlabel=r'$x$', xticks=[0, .5, 1], yticks=[0, .5, 1])
            ax.xaxis.labelpad = 1
            ax.tick_params(labelsize=8, length=3)
            if col == 0:
                ax.set_ylabel(r'$y$')
            else:
                ax.tick_params(labelleft=False)
            text = (rf'${symbol}_{{\min}}={_scientific(float(field.min()))}$'
                    + '\n' + rf'${symbol}_{{\max}}={_scientific(float(field.max()))}$')
            ax.text(.5, -.29, text, transform=ax.transAxes, ha='center', va='top',
                    fontsize=8.2, linespacing=1.5)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[row, 3]))
        cb.locator = MaxNLocator(4)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=8)
        cb.outline.set_linewidth(.5)
    export(fig, 'H_heterogeneous')
    # Preserve the constitutive transformation as reusable numerical data.
    np.savez_compressed(OUT/'H_sorbed_snapshots.npz', snapshot_times=d['snapshot_times'],
                        xy=d['xy'], concentration=concentration, sorbed_storage=sorbed)
    mass_accounting(d['history'])


def mass_accounting(h):
    style()
    fig, ax = plt.subplots(figsize=(7.2, 2.65))
    fig.subplots_adjust(left=.10, right=.97, bottom=.24, top=.80)
    for col, label, color, ls in [(2, 'Cumulative input', BLUE, '-'),
                                  (1, 'Stored mass', ORANGE, '--'),
                                  (3, 'Cumulative removal', GREEN, '-.')]:
        ax.plot(h[:, 0], h[:, col], color=color, ls=ls, label=label)
    ax.set(xlabel=r'Time, $t$', ylabel='Mass', xlim=(0, h[-1, 0]), ylim=(0, .165))
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.025), ncol=3,
              frameon=False, fontsize=9, borderaxespad=0, columnspacing=2)
    ax.set_yticks([0, .05, .10, .15])
    ax.grid(axis='y', color='#D7DEE5', lw=.6)
    ax.spines[['top', 'right']].set_visible(False)
    export(fig, 'H_mass_accounting')

if __name__ == '__main__':
    tensor()
    heterogeneous()
