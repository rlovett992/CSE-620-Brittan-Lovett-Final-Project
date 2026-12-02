
"""Analyze benchmark data using paired instance-level comparisons."""

import argparse
import csv
import itertools

from pathlib import Path
from collections import defaultdict

import numpy as np

from scipy.stats import (
    wilcoxon,
    friedmanchisquare,
    rankdata
)

import main


# ---------- CSV OUTPUT ----------

def write(path, rows):
    if not rows:
        return

    with path.open('w', newline='') as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        w.writeheader()
        w.writerows(rows)


# ---------- STATISTICAL ANALYSIS ----------

def run():
    p = argparse.ArgumentParser()

    p.add_argument(
        'summary',
        type=Path
    )

    a = p.parse_args()

    with a.summary.open() as f:
        rows = list(csv.DictReader(f))

    out = a.summary.parent / 'analysis'
    out.mkdir(exist_ok=True)

    groups = defaultdict(list)

    # Group experiments by problem configuration.

    for r in rows:
        groups[(
            r['cities'],
            r['risk_model'],
            r['budget']
        )].append(r)

    stats = []
    tests = []
    ranks = []
    omnibus = []

    for key, group in groups.items():

        context = dict(zip(
            ('cities', 'risk_model', 'budget'),
            key
        ))

        methods = sorted({
            r['method']
            for r in group
        })

        instances = sorted({
            r['instance_seed']
            for r in group
        })

        for metric in (
            'hypervolume',
            'igd_plus',
            'seconds',
            'front_size'
        ):
            arrays = []

            # Calculate descriptive statistics.

            for method in methods:
                vals = [
                    float(r[metric])
                    for r in group
                    if r['method'] == method
                ]

                means = [
                    np.mean([
                        float(r[metric])
                        for r in group
                        if r['method'] == method
                        and r['instance_seed'] == i
                    ])
                    for i in instances
                ]

                arrays.append(means)

                stats.append(dict(
                    **context,
                    metric=metric,
                    method=method,
                    runs=len(vals),
                    instances=len(instances),
                    mean=np.mean(vals),
                    sd=(
                        np.std(vals, ddof=1)
                        if len(vals) > 1
                        else 0
                    ),
                    median=np.median(vals)
                ))

            if metric not in (
                'hypervolume',
                'igd_plus'
            ):
                continue

            # Rank algorithms by performance.

            x = np.array(arrays)

            sign = (
                -1 if metric == 'hypervolume'
                else 1
            )

            rr = rankdata(
                sign * x,
                axis=0
            ).mean(axis=1)

            ranks.extend(
                dict(
                    **context,
                    metric=metric,
                    method=m,
                    mean_rank=v
                )
                for m, v in zip(methods, rr)
            )

            # Friedman significance test.

            if (
                len(instances) >= 2
                and len(methods) >= 3
            ):
                result = (
                    friedmanchisquare(*x)
                    if np.any(np.ptp(x, axis=0))
                    else None
                )

                omnibus.append(dict(
                    **context,
                    metric=metric,
                    instances=len(instances),
                    statistic=(
                        result.statistic
                        if result
                        else 0
                    ),
                    p=(
                        result.pvalue
                        if result
                        else 1
                    )
                ))

            # Pairwise Wilcoxon significance tests.

            if len(instances) >= 2:
                for i, j in itertools.combinations(
                    range(len(methods)),
                    2
                ):
                    d = x[i] - x[j]

                    nonzero = d[d != 0]
                    r = rankdata(abs(nonzero))

                    effect = (
                        float(
                            np.sum(np.sign(nonzero) * r)
                            / sum(r)
                        )
                        if len(r)
                        else 0
                    )

                    tests.append(dict(
                        **context,
                        metric=metric,
                        a=methods[i],
                        b=methods[j],
                        instances=len(instances),
                        median_difference=np.median(d),
                        rank_biserial=effect,
                        p=(
                            wilcoxon(d).pvalue
                            if len(nonzero)
                            else 1
                        ),
                        p_holm=0
                    ))

        # Generate algorithm comparison box plots.

        for metric in (
            'hypervolume',
            'igd_plus'
        ):
            main.plt.boxplot([
                [
                    float(r[metric])
                    for r in group
                    if r['method'] == m
                ]
                for m in methods
            ])

            main.plt.xticks(
                range(1, len(methods) + 1),
                methods,
                rotation=20
            )

            main.plt.ylabel(metric)
            main.plt.tight_layout()

            main.plt.savefig(
                out / f'{"_".join(key)}_{metric}.png'
            )

            main.plt.close()

    # Holm multiple-comparison correction.

    running = 0

    for i, t in enumerate(
        sorted(tests, key=lambda t: t['p'])
    ):
        running = max(
            running,
            min(
                1,
                (len(tests) - i) * t['p']
            )
        )

        t['p_holm'] = running

    # Save all statistical results.

    for name, data in [
        ('descriptive', stats),
        ('pairwise', tests),
        ('rankings', ranks),
        ('friedman', omnibus)
    ]:
        write(
            out / f'{name}.csv',
            data
        )

    print(out)


if __name__ == '__main__':
    run()
