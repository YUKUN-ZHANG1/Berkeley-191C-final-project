"""Analyze compact expanded exports and draw standalone scientific figures."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jacobi_factoring.circuits import configure_quantum_caches

configure_quantum_caches()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

COLORS = {35: '#2879C4', 61: '#EE7B32'}
INK = '#17263A'
INTEGER_FIELDS = ('P', 'Q', 'N', 'B_max', 'zero_phase', 'ell', 'M', 'streamed_blocks')
FLOAT_FIELDS = ('p_Q', 'p_factor', 'total_probability', 'normalization_error',
                'max_amplitude_error', 'ancilla_leakage_probability')


def read_cases(directory):
    path = directory / 'quantum.csv'
    manifest = json.loads((directory / 'validation.json').read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest['files_sha256']['quantum.csv']:
        raise ValueError('Source CSV differs from its migration manifest')
    with path.open(encoding='utf-8', newline='') as stream:
        raw = list(csv.DictReader(stream))
    rows = []
    for original in raw:
        row = dict(original)
        row.update({k: int(original[k]) for k in INTEGER_FIELDS})
        row.update({k: float(original[k]) for k in FLOAT_FIELDS})
        row['n'] = row['N'].bit_length()
        row['P_gt_M'] = row['P'] > row['M']
        P, Q, M = row['P'], row['Q'], row['M']
        row['noncoprime_fraction'] = (M // P + M // Q - M // (P * Q)) / M
        assert row['N'] == P * P * Q and row['M'] == 2**row['ell']
        assert all(math.isfinite(row[k]) for k in FLOAT_FIELDS)
        assert abs(row['p_Q'] - row['p_factor']) <= 1e-12
        rows.append(row)
    assert len(rows) == manifest['rows']['quantum']
    assert len({(r['N'], r['B_max'], r['zero_phase']) for r in rows}) == len(rows)
    return rows, digest


def summarize(rows, digest):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['Q'], row['B_max'], row['zero_phase'])].append(row)
    settings = []
    for (Q, bound, sigma), group in sorted(groups.items()):
        stable = [r for r in group if r['P_gt_M']]
        stable_values = [r['p_Q'] for r in stable]
        assert stable and max(stable_values) - min(stable_values) <= 1e-12
        settings.append(dict(Q=Q, B_max=bound, zero_phase=sigma, cases=len(group),
                             min_N_bits=min(r['n'] for r in group),
                             max_N_bits=max(r['n'] for r in group),
                             p_Q_min=min(r['p_Q'] for r in group),
                             p_Q_max=max(r['p_Q'] for r in group),
                             P_gt_M_cases=len(stable),
                             P_gt_M_probability=statistics.median(stable_values)))
    lookup = {(r['N'], r['B_max'], r['zero_phase']): r for r in rows}
    paired = []
    for row in rows:
        if row['B_max'] != 35:
            continue
        other = lookup[row['N'], 61, row['zero_phase']]
        difference = other['p_Q'] - row['p_Q']
        paired.append(dict(P=row['P'], Q=row['Q'], N=row['N'], zero_phase=row['zero_phase'],
                           p_Q_B35=row['p_Q'], p_Q_B61=other['p_Q'],
                           difference_percentage_points=100*difference))
    changes = [r['difference_percentage_points'] for r in paired]
    phases = []
    for Q in sorted({r['Q'] for r in rows}):
        for bound in (35, 61):
            differences = [lookup[r['N'], bound, 1]['p_Q'] - r['p_Q'] for r in rows
                           if r['Q'] == Q and r['B_max'] == bound and r['zero_phase'] == -1]
            phases.append(dict(Q=Q, B_max=bound, paired_inputs=len(differences),
                               plus_minus_min_pp=100*min(differences),
                               plus_minus_max_pp=100*max(differences),
                               plus_minus_median_pp=100*statistics.median(differences),
                               plus_better=sum(v > 1e-12 for v in differences),
                               minus_better=sum(v < -1e-12 for v in differences)))
    by_Q = {str(Q): dict(inputs=len({r['N'] for r in rows if r['Q'] == Q}),
                         min_N_bits=min(r['n'] for r in rows if r['Q'] == Q),
                         max_N_bits=max(r['n'] for r in rows if r['Q'] == Q))
            for Q in sorted({r['Q'] for r in rows})}
    summary = dict(source='quantum.csv', source_sha256=digest,
                   analysis_scope='Recorded gate cases only; no new simulations or resource estimates',
                   cases=len(rows), distinct_N=len({r['N'] for r in rows}), by_Q=by_Q,
                   p_Q_equals_p_factor=True,
                   p_Q_range=[min(r['p_Q'] for r in rows), max(r['p_Q'] for r in rows)],
                   noncoprime_fraction_range=[min(r['noncoprime_fraction'] for r in rows),
                                             max(r['noncoprime_fraction'] for r in rows)],
                   max_amplitude_error=max(r['max_amplitude_error'] for r in rows),
                   max_normalization_error=max(r['normalization_error'] for r in rows),
                   all_ancilla_leakage_zero=all(r['ancilla_leakage_probability'] == 0 for r in rows),
                   bound_pairs=len(paired),
                   bound_decreases=sum(v < -1e-10 for v in changes),
                   bound_change_pp_range=[min(changes), max(changes)],
                   settings=settings, phase_effects=phases,
                   P_gt_M_cases=sum(r['P_gt_M'] for r in rows),
                   plateau_reason='For 1<=x<=M<P, (x/P^2)=1, so the extended Jacobi phase depends only on Q and sigma.',
                   limitations=['Q=31 has inputs only from 20 to 39 bits; Q=17 reaches 183 bits.',
                                'B_max changes from 35 to 61 together with ell=11 to 12 and M=2048 to 4096.',
                                'Coincident points are repeated cases, not independent noisy measurements.',
                                'No new Shor data or full-core resource counts are present.'])
    return summary, settings, paired


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 20,
                         'axes.titlesize': 22, 'axes.titleweight': 'bold',
                         'axes.labelsize': 22, 'xtick.labelsize': 18, 'ytick.labelsize': 18,
                         'legend.fontsize': 18, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#9CA6AF', 'axes.linewidth': 0.8,
                         'grid.color': '#E2E6EB', 'grid.linewidth': 0.7,
                         'axes.axisbelow': True, 'savefig.facecolor': 'white'})


def save(fig, output, stem, files):
    for suffix in ('pdf', 'png'):
        path = output / f'{stem}.{suffix}'
        fig.savefig(path, dpi=180)
        files.append(path)
    plt.close(fig)


def recovery_figure(rows, output, files):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.7), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.38, top=0.86, wspace=0.14)
    fig.suptitle('Expanded Jacobi recovery', x=0.11, y=0.98, ha='left', fontsize=25, weight='bold')
    for ax, Q in zip(axes, (17, 31)):
        selected = [r for r in rows if r['Q'] == Q]
        count = len({r['N'] for r in selected})
        ax.set_title(f'$Q={Q}$, {count} inputs', loc='left', pad=12)
        for bound in (35, 61):
            for sigma in (1, -1):
                group = [r for r in selected if r['B_max'] == bound and r['zero_phase'] == sigma]
                ax.scatter([r['n'] for r in group], [100*r['p_Q'] for r in group],
                           s=44, marker='o' if sigma == 1 else '^',
                           facecolors=COLORS[bound] if sigma == 1 else 'white',
                           edgecolors=COLORS[bound], linewidths=1.2, alpha=0.8,
                           zorder=3 if sigma == 1 else 4)
        ax.set_xlabel('Input width $n$ (bits)', labelpad=12)
        ax.set_ylim(89.5, 96.2)
        ax.set_yticks([90, 92, 94, 96])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis='y')
        ax.set_xlim((18, 188) if Q == 17 else (18.5, 40.5))
        ax.set_xticks([20, 60, 100, 140, 180] if Q == 17 else [20, 25, 30, 35, 39])
    axes[0].set_ylabel('Recovery probability', labelpad=9)
    handles = [Line2D([], [], linestyle='', marker='o' if sig == 1 else '^', markersize=9,
                      markerfacecolor=COLORS[b] if sig == 1 else 'white', markeredgecolor=COLORS[b],
                      label=fr'$B_{{\max}}={b},\ \sigma={"+1" if sig == 1 else "-1"}$')
               for b in (35, 61) for sig in (1, -1)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.55, 0.075), ncol=2,
               frameon=False, columnspacing=2.2, handletextpad=0.4)
    fig.text(0.11, 0.025, '1,272 gate cases. $p_Q=p_{\\mathrm{factor}}$. Coincident points overlap.', fontsize=15)
    save(fig, output, 'fig7_expanded_recovery', files)


def bound_figure(paired, output, files):
    fig, ax = plt.subplots(figsize=(11.6, 5.4))
    fig.subplots_adjust(left=0.19, right=0.97, bottom=0.34, top=0.79)
    fig.text(0.04, 0.95, 'Search-bound effect across 636 paired cases',
             fontsize=24, weight='bold', va='top')
    data = [[r['difference_percentage_points'] for r in paired if r['Q'] == Q] for Q in (17, 31)]
    ax.boxplot(data, positions=[1, 0], orientation='horizontal', widths=0.30, patch_artist=True,
                       showfliers=False, whis=(0, 100),
                       medianprops={'color': INK, 'linewidth': 2.2},
                       boxprops={'facecolor': '#E6EFF8', 'edgecolor': '#2879C4', 'linewidth': 1.5},
                       whiskerprops={'color': '#2879C4', 'linewidth': 1.5},
                       capprops={'color': '#2879C4', 'linewidth': 1.5})
    for y, group in zip([1, 0], data):
        ax.scatter(group, [y]*len(group), s=20, color='#2879C4', alpha=0.23, zorder=3)
    ax.set_yticks([1, 0], ['$Q=17$\n458 pairs', '$Q=31$\n178 pairs'])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlim(-2.5, 0.12)
    ax.set_xticks([-2.4, -1.8, -1.2, -0.6, 0])
    ax.axvline(0, color='#89939D', linewidth=1.0, linestyle='--')
    ax.set_xlabel('$p_Q(61)-p_Q(35)$ (percentage points)', labelpad=10)
    fig.text(0.04, 0.10, 'Pairs match $N$ and $\\sigma$. Boxes: IQR; whiskers: min-max. All 636 changes < 0.', fontsize=16)
    fig.text(0.04, 0.035, '$B_{\\max}:35\\to61$ also changes $\\ell:11\\to12$ and $M:2048\\to4096$.', fontsize=16)
    save(fig, output, 'fig8_bound_effect', files)


def validation_figure(rows, output, files):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.4))
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.30, top=0.80, wspace=0.34)
    fig.suptitle('Gate-level agreement over longer streamed inputs', x=0.06, y=0.98,
                 ha='left', fontsize=24, weight='bold')
    ax = axes[0]
    for bound in (35, 61):
        group = [r for r in rows if r['B_max'] == bound]
        ax.scatter([r['streamed_blocks'] for r in group], [r['max_amplitude_error']*1e16 for r in group],
                   s=30, color=COLORS[bound], alpha=0.38, label=f'$\\ell={11 if bound == 35 else 12}$')
    ax.set_title('Amplitude error', loc='left', pad=12)
    ax.set_xlabel('Streamed blocks', labelpad=12)
    ax.set_ylabel('Maximum error ($10^{-16}$)', labelpad=10)
    ax.set_xlim(1, 18)
    ax.set_xticks([2, 4, 7, 11, 14, 17])
    ax.set_ylim(0, 3.1)
    ax.grid(axis='y')
    ax.legend(loc='upper right', frameon=False, fontsize=17)
    ax = axes[1]
    inputs = {r['N']: r['n'] for r in rows}
    bins = [(20, 39), (40, 79), (80, 139), (140, 183)]
    counts = [sum(lo <= n <= hi for n in inputs.values()) for lo, hi in bins]
    ax.bar(range(4), counts, color='#A5BBD1', width=0.65)
    for i, count in enumerate(counts):
        ax.text(i, count+5, str(count), ha='center', fontsize=20, weight='bold')
    ax.set_title('Input coverage', loc='left', pad=12)
    ax.set_xticks(range(4), [f'{lo}-{hi}' for lo, hi in bins])
    ax.set_xlabel('Input width $n$ (bits)', labelpad=12)
    ax.set_ylabel('Distinct $N$', labelpad=8)
    ax.set_ylim(0, 205)
    ax.grid(axis='y')
    fig.text(0.06, 0.105, '1,272 cases. Maximum error $2.83\\times10^{-16}$. Zero recorded ancilla leakage.', fontsize=16)
    fig.text(0.06, 0.04, '$Q=31$ covers 20-39 bits; only $Q=17$ extends to 183 bits.', fontsize=16)
    save(fig, output, 'fig9_expanded_validation', files)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'results/simulations-2026-12-07')
    parser.add_argument('--output-dir', type=Path, default=ROOT / '.scratch/plots/expanded-2026-12-07')
    args = parser.parse_args()
    rows, digest = read_cases(args.input_dir)
    summary, settings, paired = summarize(rows, digest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    style()
    files = []
    recovery_figure(rows, args.output_dir, files)
    bound_figure(paired, args.output_dir, files)
    validation_figure(rows, args.output_dir, files)
    (args.input_dir / 'analysis_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    write_csv(args.input_dir / 'recovery_by_setting.csv', settings)
    write_csv(args.input_dir / 'bound_effects.csv', paired)
    print(json.dumps(dict(figures=[str(p) for p in files], cases=summary['cases'],
                          probability_range=summary['p_Q_range'], bound_pairs=summary['bound_pairs'],
                          bound_decreases=summary['bound_decreases']), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
