
"""Run a reproducible grid of experiments."""

import argparse
import csv
import itertools
import json
import secrets
import tempfile

from pathlib import Path

import numpy as np
import main


def run():
    parser = argparse.ArgumentParser(
        parents=[],
        description=__doc__
    )

    parser.add_argument(
        '--cities',
        nargs='+',
        type=int,
        default=[10, 25, 50]
    )

    parser.add_argument(
        '--budgets',
        nargs='+',
        type=int,
        default=[4000]
    )

    parser.add_argument(
        '--risk-models',
        nargs='+',
        choices=['independent', 'positive', 'negative'],
        default=['independent', 'positive', 'negative']
    )

    parser.add_argument('--instances', type=int, default=3)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--exact-small', action='store_true')
    parser.add_argument('--out', default='results')

    parser.add_argument(
        '--settings',
        type=Path,
        help='JSON object of algorithm parameter overrides'
    )

    args = parser.parse_args()

    if (
        min(args.instances, args.runs, args.workers) < 1
        or min(args.cities) < 3
        or min(args.budgets) < 2
        or (args.seed is not None and args.seed < 0)
    ):
        parser.error('Invalid experiment dimensions or seed')

    settings = (
        json.loads(args.settings.read_text())
        if args.settings
        else {}
    )

    allowed = {
        'population_size',
        'mutation_rate',
        'crossover_rate',
        'sharing_radius',
        'sharing_exponent',
        'initial_temperature',
        'final_temperature',
        'weight_count',
        'restart_probability',
        'reversal_probability',
        'checkpoints'
    }

    if (
        not isinstance(settings, dict)
        or set(settings) - allowed
    ):
        parser.error('Unknown settings keys')

    base_parser = main.build_parser()
    base = base_parser.parse_args([])

    for key, value in settings.items():
        if (
            type(value) not in (int, float)
            or (
                type(getattr(base, key)) is int
                and type(value) is not int
            )
        ):
            parser.error(f'Invalid type for {key}')

        setattr(base, key, value)

    main.validate_args(base_parser, base)

    seed = (
        args.seed
        if args.seed is not None
        else secrets.randbits(64)
    )

    root = Path(args.out) / (
        'seeded'
        if args.seed is not None
        else 'unseeded'
    )

    root.mkdir(parents=True, exist_ok=True)

    destination = root / 'benchmark'

    if destination.is_symlink() or (
        destination.exists()
        and not destination.is_dir()
    ):
        parser.error('Unsafe benchmark destination')

    rows = []

    with tempfile.TemporaryDirectory(
        dir=root,
        prefix='.suite-'
    ) as temp:

        staging = Path(temp) / 'new'
        staging.mkdir()

        for cities, risk, index in itertools.product(
            dict.fromkeys(args.cities),
            dict.fromkeys(args.risk_models),
            range(args.instances)
        ):
            risk_id = [
                'independent',
                'positive',
                'negative'
            ].index(risk)

            instance_seed = int(
                np.random.SeedSequence([
                    seed,
                    cities,
                    risk_id,
                    index
                ]).generate_state(
                    1,
                    dtype=np.uint64
                )[0]
            )

            for budget in dict.fromkeys(args.budgets):
                case = argparse.Namespace(**vars(base))

                case.cities = cities
                case.risk_model = risk
                case.budget = budget
                case.runs = args.runs
                case.workers = args.workers
                case.instance_seed = instance_seed

                case.seed = int(
                    np.random.SeedSequence([
                        seed,
                        cities,
                        risk_id,
                        index,
                        budget,
                        1
                    ]).generate_state(
                        1,
                        dtype=np.uint64
                    )[0]
                )

                case.exact = (
                    args.exact_small and cities <= 10
                )

                case.run_type = root.name
                case.out = str(root)

                label = (
                    f'n{cities}_{risk}_i{index}_b{budget}'
                )

                folder = staging / label
                folder.mkdir()

                print(label, flush=True)

                main.run_experiment(
                    case,
                    folder,
                    np.random.SeedSequence(
                        case.seed
                    ).spawn(2)[1]
                )

                with (folder / 'metrics.csv').open() as f:
                    rows.extend(
                        dict(
                            case=label,
                            cities=cities,
                            risk_model=risk,
                            instance=index,
                            instance_seed=instance_seed,
                            budget=budget,
                            **row
                        )
                        for row in csv.DictReader(f)
                    )

        with (staging / 'summary.csv').open(
            'w', newline=''
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(rows[0])
            )

            writer.writeheader()
            writer.writerows(rows)

        (staging / 'suite_config.json').write_text(
            json.dumps(
                dict(
                    seed=seed,
                    arguments=vars(args),
                    settings=settings
                ),
                default=str,
                indent=2
            )
        )

        backup = Path(temp) / 'previous'

        if destination.exists():
            destination.rename(backup)

        try:
            staging.rename(destination)

        except BaseException:
            if backup.exists():
                backup.rename(destination)

            raise

    print(f'Suite seed: {seed}')
    print(f'Results: {destination}')


if __name__ == '__main__':
    run()
