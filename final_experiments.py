
"""Launch the final synthetic benchmark and analyze its output."""

import argparse
import subprocess
import sys

from pathlib import Path


def run():
    p = argparse.ArgumentParser()

    p.add_argument(
        '--workers',
        type=int,
        default=1
    )

    p.add_argument(
        '--seed',
        type=int,
        default=2026
    )

    p.add_argument(
        '--out',
        default='results'
    )

    p.add_argument('--settings')

    p.add_argument(
        '--pilot',
        action='store_true'
    )

    a = p.parse_args()

    base = Path(__file__).resolve().parent

    # Select the experimental workload.

    dimensions = [
        '--cities', '6',
        '--budgets', '80',
        '--instances', '2',
        '--runs', '2'
    ] if a.pilot else [
        '--cities', '10', '25', '50', '100',
        '--budgets', '5000', '10000',
        '--instances', '10',
        '--runs', '10'
    ]

    # Keep pilot results separate from full experiments.

    out = (
        str(Path(a.out) / 'pilot')
        if a.pilot
        else a.out
    )

    # Construct the benchmark command.

    cmd = [
        sys.executable,
        str(base / 'benchmark.py'),
        *dimensions,
        '--workers', str(a.workers),
        '--seed', str(a.seed),
        '--out', out,
        '--exact-small'
    ]

    if a.settings:
        cmd += [
            '--settings',
            a.settings
        ]

    # Execute the benchmark.

    subprocess.run(
        cmd,
        check=True
    )

    # Perform statistical analysis.

    subprocess.run([
        sys.executable,
        str(base / 'analyze.py'),
        str(
            Path(out)
            / 'seeded'
            / 'benchmark'
            / 'summary.csv'
        )
    ], check=True)


if __name__ == '__main__':
    run()
