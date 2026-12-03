"""Render saved compact results; never recompute simulations while plotting."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path


# Use a noninteractive plotting backend and project-owned font/cache directories [P01]
def _pyplot():
    from ..circuits import configure_quantum_caches
    configure_quantum_caches()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


# Save a readable PNG and a vector PDF, then close the plotting resources [P01]
def _save_figure(figure, directory: Path, stem: str, *, layout_rect=None) -> list[Path]:
    plt = _pyplot()
    directory.mkdir(parents=True, exist_ok=True)
    figure.tight_layout(rect=layout_rect)
    paths = [directory / (stem + '.png'), directory / (stem + '.pdf')]
    figure.savefig(paths[0], dpi=160)
    figure.savefig(paths[1])
    plt.close(figure)
    return paths


# Keep algorithms, instances, phase rules, and cost assumptions in separate series [P01]
def _groups(rows: list[dict], sweep: str):
    grouped = defaultdict(list)
    axis = 'block_bits' if sweep == 'block_width' else 'B_max' if sweep == 'bound' else 'input_bits'
    for row in rows:
        item = dict(row, input_bits=row['N'].bit_length())
        key = (row['N'], row.get('zero_phase'), row.get('fourier_backend'), row.get('oracle_mode'), row.get('simulation_backend'), row.get('gate_basis'), row.get('connectivity'), row.get('algorithm', 'jacobi'), row.get('streaming_mode', 'baseline'))
        grouped[key].append(item)
    for key, items in grouped.items():
        phase = '' if key[1] is None else f', zero={key[1]:+d}'
        yield f'{key[7]}, N={key[0]}{phase}, {key[8]}', axis, sorted(items, key=lambda item: item[axis])


# Plot exact Q/factor probabilities separately, overlaying optional sampled frequencies [P01]
def plot_success_probabilities(rows: list[dict], sweep: str, directory: Path) -> list[Path]:
    plt = _pyplot()
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for label, axis, items in _groups(rows, sweep):
        x = [item[axis] for item in items]
        for panel, metric, sampled in [(axes[0], 'recovery_probability', 'sampled_recovery_frequency'), (axes[1], 'factor_probability', 'sampled_factor_frequency')]:
            valid = [(value, item[metric]) for value, item in zip(x, items) if item.get(metric) is not None]
            if valid:
                panel.plot([v[0] for v in valid], [v[1] for v in valid], marker='o', label=label)
            sample = [(value, item[sampled]) for value, item in zip(x, items) if item.get(sampled) is not None]
            if sample:
                panel.scatter(
                    [v[0] for v in sample],
                    [v[1] for v in sample],
                    marker='x',
                    label=label + ' sampled',
                )
            panel.set_xlabel(axis)
    for panel, title in zip(axes, ['Recover exactly Q', 'Any nontrivial divisor']):
        panel.set_title(title)
        panel.set_ylim(-0.03, 1.03)
        panel.grid(alpha=0.25)
        if panel.get_legend_handles_labels()[0]:
            panel.legend(fontsize=7)
    axes[0].set_ylabel('Probability / sampled frequency')
    return _save_figure(figure, directory, 'success-probabilities')


# Plot classical phase/transform/postprocess/circuit-build timings, not quantum depth [P01]
def plot_stage_timings(rows: list[dict], directory: Path) -> list[Path]:
    plt = _pyplot()
    stages = ['phase_generation_seconds', 'transform_seconds', 'probability_seconds', 'quantum_core_seconds',
            'reconstruction_seconds', 'evaluation_seconds', 'construction_seconds']
    figure, axis = plt.subplots(figsize=(max(7, min(16, len(rows) * 0.65)), 4.5))
    bottom = [0.0] * len(rows)
    for stage in stages:
        if not any(stage in row for row in rows):
            continue
        values = [row.get(stage, 0.0) for row in rows]
        axis.bar(range(len(rows)), values, bottom=bottom, label=stage.removesuffix('_seconds'))
        bottom = [a + b for a, b in zip(bottom, values)]
    labels = [f"N={row['N']}\nB={row['B_max']},m={row.get('block_bits') or 'auto'}\nz={row['zero_phase']:+d}" for row in rows]
    axis.set_xticks(range(len(rows)), labels, rotation=35, ha='right', fontsize=7)
    axis.set_ylabel('Classical wall time (seconds)')
    axis.set_title('Recorded stages; worker startup and monitoring excluded')
    axis.legend(fontsize=7)
    axis.grid(axis='y', alpha=0.25)
    return _save_figure(figure, directory, 'classical-stage-timings')


# Plot concrete logical gate/space/depth costs without filling unresolved T counts [P01]
def plot_quantum_resources(rows: list[dict], sweep: str, directory: Path) -> list[Path]:
    plt = _pyplot()
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for label, axis, items in _groups(rows, sweep):
        x = [item[axis] for item in items]
        for panel, metric, title in zip(axes, ['gate_count', 'logical_qubits', 'logical_depth'],
                                      ['Decomposed operation count', 'Declared peak logical qubits', 'Scheduled logical depth']):
            panel.plot(x, [item[metric] for item in items], marker='o', label=label)
            panel.set_xlabel(axis)
            panel.set_title(title)
            panel.grid(alpha=0.25)
            if all(item[metric] > 0 for item in items):
                panel.set_yscale('log')
    for panel in axes:
        panel.legend(fontsize=7)
    figure.suptitle('Schoolbook implementation; exact rotations are primitive, T synthesis unresolved')
    return _save_figure(figure, directory, 'quantum-resources')


# Load one run's metrics and produce type-appropriate figures from successful rows [P01]
def plot_results(metrics_path: str | Path, output_dir: str | Path | None = None) -> list[Path]:
    path = Path(metrics_path)
    document = json.loads(path.read_text(encoding='utf-8'))
    if document.get('schema_version') != 1 or not isinstance(document.get('rows'), list):
        raise ValueError('Unsupported experiment metrics schema')
    rows = [row for row in document['rows'] if row.get('status') == 'complete']
    if not rows:
        raise ValueError('No successful rows to plot')
    metadata = document['metadata']
    directory = Path(output_dir) if output_dir is not None else path.parent / 'figures'
    paths = plot_stage_timings(rows, directory)
    if metadata['kind'] == 'resources':
        paths += plot_quantum_resources(rows, metadata['sweep'], directory)
    else:
        paths += plot_success_probabilities(rows, metadata['sweep'], directory)
    return paths


# Plot saved statistics without running simulations [P01]
def plot_statistics(paths, output_dir: str | Path, *, x: str = 'N', quantum_only: bool = False) -> list[Path]:
    from .statistics import read_statistics
    if x not in ('N', 'B_max', 'block_bits', 'shots'):
        raise ValueError('Choose N, B_max, block_bits or shots as x')
    rows = [
        row
        for path in paths
        for row in read_statistics(path)
        if row['status'] == 'complete'
        and row.get(x) is not None
        and (not quantum_only or row.get('quantum_executed') is True)
    ]
    if not rows:
        raise ValueError('No completed statistics match the requested plot')
    resource_only = all(row['kind'] == 'resources' for row in rows)
    if resource_only:
        metrics = [
            ('gate_count', 'Measured operation count', 1),
            ('total_logical_qubits', 'Declared peak logical qubits', 1),
            ('logical_depth', 'ASAP logical depth', 1),
        ]
    else:
        metrics = [
            ('factor_probability', 'Probability / sampled frequency', 1),
            ('worker_wall_seconds', 'Mean classical worker wall time (s)', 1),
            ('peak_rss_bytes', 'Mean peak worker RSS (MiB)', 1024**2),
        ]
    keys = ['algorithm', 'kind', 'scope', 'preprocessing', 'quantum_executed', 'base', 'base_selection',
          'zero_phase', 'streaming_mode', 'oracle_mode', 'simulation_backend', 'gate_basis', 'connectivity', 'source_hash']
    keys += [name for name in ('N', 'B_max', 'block_bits') if name != x]
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[tuple(row.get(key) for key in keys)][row[x]].append(row)
    plt = _pyplot()
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for signature, points in grouped.items():
        first = next(iter(points.values()))[0]
        label = f"{first.get('algorithm') or first['kind']}, {first.get('streaming_mode') or first['kind']}"
        if first.get('quantum_executed') is not None:
            label += ', core' if first['quantum_executed'] else ', classical exit'
        for key in ('base', 'B_max', 'block_bits'):
            if key != x and first.get(key) is not None:
                label += f', {key}={first[key]}'
        label += f", src={str(first.get('source_hash') or '')[:6]}"
        for axis, (metric, title, scale) in zip(axes, metrics):
            valid = []
            for value, replicates in sorted(points.items()):
                available = [row[metric] for row in replicates if row.get(metric) is not None]
                if available:
                    valid.append((value, sum(available) / len(available) / scale))
            if valid:
                line = axis.plot(
                    [p[0] for p in valid],
                    [p[1] for p in valid],
                    marker='o',
                    label=label,
                )[0]
                if metric == 'factor_probability':
                    sampled = []
                    for value, replicates in sorted(points.items()):
                        available = [
                            row for row in replicates
                            if row.get('shots')
                            and row.get('sampled_factor_frequency') is not None
                        ]
                        total = sum(row['shots'] for row in available)
                        if total:
                            successes = sum(
                                row.get('sampled_successes')
                                if row.get('sampled_successes') is not None
                                else row['sampled_factor_frequency'] * row['shots']
                                for row in available
                            )
                            sampled.append((value, successes / total))
                    if sampled:
                        axis.scatter(
                            [p[0] for p in sampled],
                            [p[1] for p in sampled],
                            marker='x',
                            color=line.get_color(),
                        )
            axis.set_xlabel(x)
            axis.set_ylabel(title)
            axis.grid(alpha=0.25)
            if metric == 'factor_probability':
                axis.set_ylim(-0.03, 1.03)
    for axis in axes:
        if not axis.get_legend_handles_labels()[0]:
            axis.text(0.5, 0.5, 'No known values', ha='center', transform=axis.transAxes)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc='lower center', ncol=2, fontsize=7)
    figure.suptitle('Saved statistics only; x = shot-weighted samples; simulator time is not quantum runtime')
    return _save_figure(
        figure,
        Path(output_dir),
        'statistics-comparison',
        layout_rect=(0, 0.13,1, 0.94),
    )
