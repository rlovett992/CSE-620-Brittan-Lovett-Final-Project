
"""Matched-seed one-factor-at-a-time parameter sensitivity study."""

import argparse
import csv
import itertools
import json
import secrets

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import main


# ---------- PARAMETER CONFIGURATIONS ----------

GRID = {
    'population_size': [40, 80, 120],
    'mutation_rate': [.1, .3, .5],
    'crossover_rate': [.7, 1.],
    'sharing_radius': [.1, .2, .4],
    'initial_temperature': [.01, .05, .1],
    'restart_probability': [0, .05, .15],
    'weight_count': [5, 11, 21]
}

METHODS = {
    'population_size': ['nsga', 'nsga2'],
    'mutation_rate': ['nsga', 'nsga2'],
    'crossover_rate': ['nsga', 'nsga2'],
    'sharing_radius': ['nsga'],
    'initial_temperature': [
        'weighted_sa',
        'random_weight_sa',
        'mosa'
    ],
    'restart_probability': ['mosa'],
    'weight_count': [
        'weighted_sa',
        'random_weight_sa'
    ]
}


# ---------- PARAMETER SENSITIVITY ANALYSIS ----------

def run():
    p = main.build_parser()

    p.add_argument(
        '--parameters',
        nargs='+',
        choices=GRID,
        default=list(GRID)
    )

    p.add_argument(
        '--instances',
        type=int,
        default=3
    )

    a = p.parse_args()
    main.validate_args(p, a)

    if a.instances < 1 or a.dataset:
        p.error(
            'Use positive instance count and '
            'synthetic tuning instances'
        )

    seed = (
        a.seed
        if a.seed is not None
        else secrets.randbits(64)
    )

    out = (
        Path(a.out)
        / ('seeded' if a.seed is not None else 'unseeded')
        / 'tuning'
    )

    out.mkdir(parents=True, exist_ok=True)

    jobs = []
    meta = []

    for parameter, i in itertools.product(
        dict.fromkeys(a.parameters),
        range(a.instances)
    ):
        instance_seed = int(
            np.random.SeedSequence([
                seed,
                i
            ]).generate_state(
                1,
                dtype=np.uint64
            )[0]
        )

        _, m = main.instance(
            a.cities,
            instance_seed,
            a.risk_model
        )

        for value, method, r in itertools.product(
            GRID[parameter],
            METHODS[parameter],
            range(a.runs)
        ):
            b = argparse.Namespace(**vars(a))

            setattr(b, parameter, value)
            main.validate_args(p, b)

            rs = int(
                np.random.SeedSequence([
                    seed,
                    i,
                    r,
                    list(METHODS).index(parameter),
                    METHODS[parameter].index(method)
                ]).generate_state(
                    1,
                    dtype=np.uint64
                )[0]
            )

            jobs.append((
                r,
                method,
                rs,
                m,
                b
            ))

            meta.append((
                parameter,
                value,
                i,
                instance_seed,
                m
            ))

    rows = []

    def collect(results):
        for (
            r,
            method,
            rs,
            _,
            v,
            _,
            seconds
        ), (
            parameter,
            value,
            i,
            instance_seed,
            m
        ) in zip(results, meta):

            rows.append(dict(
                parameter=parameter,
                value=value,
                method=method,
                instance=i,
                instance_seed=instance_seed,
                run=r,
                run_seed=rs,
                hypervolume=main.hv(
                    v / np.maximum(
                        a.cities * m.max(axis=(1, 2)),
                        1e-12
                    ),
                    np.array([1.1, 1.1])
                ),
                seconds=seconds
            ))

    # Execute experiments.

    if a.workers == 1:
        collect(
            map(main.execute_job, jobs)
        )

    else:
        with ProcessPoolExecutor(
            max_workers=a.workers
        ) as pool:
            collect(
                pool.map(main.execute_job, jobs)
            )

    # Save raw sensitivity results.

    with (out / 'sensitivity.csv').open(
        'w', newline=''
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        w.writeheader()
        w.writerows(rows)

    (out / 'config.json').write_text(
        json.dumps(
            dict(
                arguments=vars(a),
                seed=seed
            ),
            indent=2
        )
    )

    # Generate parameter sensitivity visualizations.

    for parameter in dict.fromkeys(a.parameters):
        for method in METHODS[parameter]:
            values = GRID[parameter]

            groups = [
                [
                    r['hypervolume']
                    for r in rows
                    if r['parameter'] == parameter
                    and r['method'] == method
                    and r['value'] == v
                ]
                for v in values
            ]

            main.plt.errorbar(
                values,
                [np.mean(g) for g in groups],
                yerr=[
                    np.std(g, ddof=1)
                    if len(g) > 1
                    else 0
                    for g in groups
                ],
                marker='o',
                label=method
            )

        main.plt.xlabel(parameter)
        main.plt.ylabel('Hypervolume')
        main.plt.legend()
        main.plt.tight_layout()

        main.plt.savefig(
            out / f'{parameter}.png'
        )

        main.plt.close()

    print(out)


if __name__ == '__main__':
    run()
