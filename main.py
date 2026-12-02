
import argparse
from datasets import load_dataset
from concurrent.futures import ProcessPoolExecutor
import os
import itertools
import math
import csv
import json
import secrets
import tempfile
import time
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------- PROBLEM GENERATION AND EVALUATION ----------

def instance(city_count, seed, risk_model="independent"):
    rng = np.random.default_rng(seed)
    coordinates = rng.uniform(0, 100, (city_count, 2))

    distances = np.linalg.norm(
        coordinates[:, None] - coordinates[None, :],
        axis=2
    )

    risks = rng.uniform(0, 1, (city_count, city_count))
    risks = (risks + risks.T) / 2

    if risk_model != "independent":
        normalized = distances / max(distances.max(), 1e-12)
        signal = normalized if risk_model == "positive" else 1 - normalized
        risks = 0.8 * signal + 0.2 * risks

    np.fill_diagonal(risks, 0)

    return coordinates, np.stack([distances, risks])


def evaluate(route, matrices):
    return np.sort(
        matrices[:, route, np.roll(route, -1)],
        axis=1
    ).sum(axis=1)


# ---------- PARETO UTILITIES ----------

def fronts(objectives):
    dominates = (
        (objectives[:, None, :] <= objectives[None, :, :]).all(2)
        & (objectives[:, None, :] < objectives[None, :, :]).any(2)
    )

    counts = dominates.sum(0)
    layers = []
    active = np.flatnonzero(counts == 0)

    while len(active):
        layers.append(active)
        counts[active] = -1
        counts -= dominates[active].sum(0)
        active = np.flatnonzero(counts == 0)

    return layers


def crowd(objectives):
    size = len(objectives)
    distances = np.zeros(size)

    if size <= 2:
        return np.full(size, np.inf)

    for objective in range(objectives.shape[1]):
        order = np.argsort(objectives[:, objective])

        span = (
            objectives[order[-1], objective]
            - objectives[order[0], objective]
        )

        if span > 0:
            distances[order[[0, -1]]] = np.inf

            distances[order[1:-1]] += (
                objectives[order[2:], objective]
                - objectives[order[:-2], objective]
            ) / span

    return distances


def mutate(route, rng):
    route = route.copy()

    left, right = sorted(
        rng.choice(len(route), 2, replace=False)
    )

    route[left:right + 1] = route[left:right + 1][::-1]

    return route


def cross(parent_a, parent_b, rng):
    left, right = sorted(
        rng.choice(len(parent_a), 2, replace=False)
    )

    child = np.full(len(parent_a), -1)
    child[left:right + 1] = parent_a[left:right + 1]

    used = set(child[left:right + 1])

    values = [
        x for x in np.roll(parent_b, -right - 1)
        if x not in used
    ]

    slots = [
        k % len(parent_a)
        for k in range(right + 1, right + 1 + len(parent_a))
        if child[k % len(parent_a)] == -1
    ]

    child[slots] = values

    return child


def archive(routes, objectives):
    order = np.lexsort(
        (objectives[:, 1], objectives[:, 0])
    )

    ordered = objectives[order]

    previous = np.r_[
        np.inf,
        np.minimum.accumulate(ordered[:, 1])[:-1]
    ]

    keep = order[ordered[:, 1] < previous]

    return routes[keep], objectives[keep]


# ---------- EXACT PARETO SOLVER ----------

def exact_pareto(matrices, batch_size=8192):
    n = matrices.shape[1]

    if not np.array_equal(
        matrices,
        matrices.transpose(0, 2, 1)
    ):
        raise ValueError(
            "Exact solver requires symmetric matrices"
        )

    tours = (
        (0, *tail)
        for tail in itertools.permutations(range(1, n))
        if tail[0] < tail[-1]
    )

    routes = np.empty((0, n), dtype=int)
    objectives = np.empty((0, 2))
    count = 0

    while batch := list(itertools.islice(tours, batch_size)):
        candidates = np.array(batch)

        values = np.sort(
            matrices[
                :,
                candidates,
                np.roll(candidates, -1, axis=1)
            ],
            axis=2
        ).sum(axis=2).T

        routes, objectives = archive(
            np.concatenate((routes, candidates)),
            np.concatenate((objectives, values))
        )

        count += len(batch)

    return routes, objectives, count


# ---------- PERFORMANCE METRICS ----------

def igd_plus(objectives, target):
    return float(np.mean([
        np.linalg.norm(
            np.maximum(objectives - point, 0),
            axis=1
        ).min()
        for point in target
    ]))


def recovery_rate(objectives, target):
    return float(np.mean([
        np.isclose(
            objectives,
            point,
            rtol=1e-10,
            atol=1e-12
        ).all(axis=1).any()
        for point in target
    ]))


def hv(objectives, reference):
    objectives = objectives[
        (objectives < reference).all(1)
    ]

    area = 0.0
    previous_risk = reference[1]

    for distance, risk in objectives[
        np.argsort(objectives[:, 0])
    ]:
        if risk < previous_risk:
            area += (
                (reference[0] - distance)
                * (previous_risk - risk)
            )

            previous_risk = risk

    return area


# ---------- TRACKED EVALUATION ----------

def tracked_evaluate(route, matrices, tracker):
    objective = evaluate(route, matrices)

    if tracker is not None:
        tracker.record(objective)

    return objective


# ---------- NSGA-II ----------

def nsga(
    matrices,
    budget,
    rng,
    population_size=80,
    tracker=None,
    mutation_rate=0.3,
    crossover_rate=1.0
):
    city_count = matrices.shape[1]
    population_size = min(population_size, budget)

    population = np.array([
        rng.permutation(city_count)
        for _ in range(population_size)
    ])

    objectives = np.array([
        tracked_evaluate(candidate, matrices, tracker)
        for candidate in population
    ])

    archive_routes, archive_objectives = archive(
        population,
        objectives
    )

    used = population_size

    while used < budget:
        rank = np.zeros(len(population))
        crowding = np.zeros(len(population))

        for i, front in enumerate(fronts(objectives)):
            rank[front] = i
            crowding[front] = crowd(objectives[front])

        def pick():
            a, b = rng.integers(len(population), size=2)

            return population[min(
                (a, b),
                key=lambda candidate: (
                    rank[candidate],
                    -crowding[candidate]
                )
            )]

        offspring = []

        for _ in range(min(population_size, budget - used)):
            a, b = pick(), pick()

            candidate = (
                cross(a, b, rng)
                if crossover_rate == 1
                or rng.random() < crossover_rate
                else a.copy()
            )

            if rng.random() < mutation_rate:
                candidate = mutate(candidate, rng)

            offspring.append(candidate)

        offspring = np.array(offspring)

        offspring_objectives = np.array([
            tracked_evaluate(candidate, matrices, tracker)
            for candidate in offspring
        ])

        used += len(offspring)

        archive_routes, archive_objectives = archive(
            np.concatenate([archive_routes, offspring]),
            np.concatenate([
                archive_objectives,
                offspring_objectives
            ])
        )

        population = np.concatenate([
            population,
            offspring
        ])

        objectives = np.concatenate([
            objectives,
            offspring_objectives
        ])

        keep = []

        for front in fronts(objectives):
            keep.extend(
                front[np.argsort(-crowd(objectives[front]))][
                    :population_size - len(keep)
                ]
            )

            if len(keep) == population_size:
                break

        population = population[keep]
        objectives = objectives[keep]

    return archive_routes, archive_objectives


# ---------- ORIGINAL NSGA ----------

def sharing_fitness(objectives, sigma=0.2, alpha=1.0):
    span = np.maximum(
        np.ptp(objectives, axis=0),
        1e-12
    )

    normalized = (
        objectives - objectives.min(axis=0)
    ) / span

    fitness = np.zeros(len(objectives))
    base = float(len(objectives))

    for front in fronts(objectives):
        points = normalized[front]

        distances = np.linalg.norm(
            points[:, None] - points[None, :],
            axis=2
        )

        niche = np.maximum(
            0,
            1 - (distances / sigma) ** alpha
        ).sum(axis=1)

        fitness[front] = base / niche
        base = 0.99 * fitness[front].min()

    return fitness


def original_nsga(
    matrices,
    budget,
    rng,
    population_size=80,
    tracker=None,
    mutation_rate=0.3,
    crossover_rate=1.0,
    sigma=0.2,
    alpha=1.0
):
    city_count = matrices.shape[1]
    population_size = min(population_size, budget)

    population = np.array([
        rng.permutation(city_count)
        for _ in range(population_size)
    ])

    objectives = np.array([
        tracked_evaluate(route, matrices, tracker)
        for route in population
    ])

    archive_routes, archive_values = archive(
        population,
        objectives
    )

    used = population_size

    while used < budget:
        fitness = sharing_fitness(
            objectives,
            sigma,
            alpha
        )

        probabilities = fitness / fitness.sum()
        count = min(population_size, budget - used)

        parents = rng.choice(
            len(population),
            size=(count, 2),
            p=probabilities
        )

        children = []

        for a, b in parents:
            child = (
                cross(population[a], population[b], rng)
                if crossover_rate == 1
                or rng.random() < crossover_rate
                else population[a].copy()
            )

            if rng.random() < mutation_rate:
                child = mutate(child, rng)

            children.append(child)

        population = np.array(children)

        objectives = np.array([
            tracked_evaluate(route, matrices, tracker)
            for route in population
        ])

        used += count

        archive_routes, archive_values = archive(
            np.concatenate((archive_routes, population)),
            np.concatenate((archive_values, objectives))
        )

    return archive_routes, archive_values


# ---------- WEIGHTED AND RANDOM-WEIGHT SA ----------

def anneal(
    matrices,
    budget,
    rng,
    adaptive=False,
    tracker=None,
    initial_temperature=0.05,
    final_temperature=0.00005,
    weight_count=21
):
    scale = matrices.shape[1] * matrices.max(axis=(1, 2))
    scale = np.maximum(scale, 1e-12)

    weights = np.linspace(
        0,
        1,
        min(weight_count, budget)
    )

    routes = []
    objectives = []

    for i, fixed_weight in enumerate(weights):
        steps = (
            budget // len(weights)
            + (i < budget % len(weights))
        )

        route = rng.permutation(matrices.shape[1])

        current_objectives = tracked_evaluate(
            route,
            matrices,
            tracker
        )

        routes.append(route)
        objectives.append(current_objectives)

        for j in range(1, steps):
            candidate = mutate(route, rng)

            candidate_objectives = tracked_evaluate(
                candidate,
                matrices,
                tracker
            )

            routes.append(candidate)
            objectives.append(candidate_objectives)

            weight = rng.random() if adaptive else fixed_weight

            delta = (
                (candidate_objectives - current_objectives)
                / scale
                @ np.array([weight, 1 - weight])
            )

            temperature = initial_temperature * (
                final_temperature / initial_temperature
            ) ** (j / max(1, steps - 1))

            if (
                delta <= 0
                or rng.random() < np.exp(-delta / temperature)
            ):
                route = candidate
                current_objectives = candidate_objectives

    return archive(
        np.array(routes),
        np.array(objectives)
    )


# ---------- MULTI-OBJECTIVE SIMULATED ANNEALING ----------

def mosa(
    matrices,
    budget,
    rng,
    initial_temperature=0.05,
    final_temperature=0.00005,
    restart_probability=0.05,
    tracker=None,
    reversal_probability=0.5
):
    scale = np.maximum(
        matrices.shape[1] * matrices.max(axis=(1, 2)),
        1e-12
    )

    route = rng.permutation(matrices.shape[1])

    current = tracked_evaluate(
        route,
        matrices,
        tracker
    )

    routes = route[None, :]
    values = current[None, :]

    for step in range(1, budget):
        if rng.random() < restart_probability:
            distances = crowd(values)

            a, b = rng.integers(len(routes), size=2)

            index = (
                a if distances[a] >= distances[b]
                else b
            )

            route = routes[index]
            current = values[index]

        if rng.random() < reversal_probability:
            candidate = mutate(route, rng)

        else:
            candidate = route.copy()

            a, b = rng.choice(
                len(route),
                2,
                replace=False
            )

            candidate[a], candidate[b] = (
                candidate[b],
                candidate[a]
            )

        objective = tracked_evaluate(
            candidate,
            matrices,
            tracker
        )

        delta = (objective - current) / scale

        temperature = initial_temperature * (
            final_temperature / initial_temperature
        ) ** (step / max(1, budget - 1))

        if (
            not ((delta >= 0).all() and (delta > 0).any())
            or rng.random() < np.exp(-delta.sum() / temperature)
        ):
            route = candidate
            current = objective

        routes, values = archive(
            np.concatenate((routes, candidate[None, :])),
            np.concatenate((values, objective[None, :]))
        )

    return routes, values


# ---------- CONVERGENCE TRACKING ----------

class ConvergenceTracker:
    def __init__(self, budget, checkpoints):
        self.checkpoints = set(
            np.linspace(
                1,
                budget,
                min(budget, checkpoints),
                dtype=int
            )
        )

        self.pending = []
        self.snapshots = []
        self.values = np.empty((0, 2))
        self.count = 0

    def record(self, objective):
        self.count += 1
        self.pending.append(objective.copy())

        if self.count in self.checkpoints:
            values = np.concatenate((
                self.values,
                np.array(self.pending)
            ))

            _, self.values = archive(
                np.arange(len(values)),
                values
            )

            self.snapshots.append((
                self.count,
                self.values.copy()
            ))

            self.pending.clear()


# ---------- OUTPUT FILES ----------

def save_instance(out, xy, m, args):
    with (out / 'coordinates.csv').open(
        'w', newline=''
    ) as file:
        writer = csv.writer(file)
        writer.writerow(['city_id', 'x', 'y'])

        writer.writerows(
            (i, *point)
            for i, point in enumerate(xy)
        )

    for name, matrix in zip(('distance', 'risk'), m):
        with (out / f'{name}_matrix.csv').open(
            'w', newline=''
        ) as file:
            writer = csv.writer(file)

            writer.writerow([
                'city_id',
                *range(len(xy))
            ])

            writer.writerows(
                (i, *row)
                for i, row in enumerate(matrix)
            )

    (out / 'config.json').write_text(
        json.dumps(vars(args), indent=4) + '\n',
        encoding='utf-8'
    )


def save_routes(path, routes, objectives):
    with path.open('w', newline='') as file:
        writer = csv.writer(file)

        writer.writerow([
            'solution_id',
            'distance',
            'risk',
            'route'
        ])

        for i, (route, objective) in enumerate(
            zip(routes, objectives)
        ):
            closed_route = [*route, route[0]]

            writer.writerow([
                i,
                *objective,
                ' -> '.join(map(str, closed_route))
            ])


# ---------- COMMAND-LINE ARGUMENTS ----------

def build_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--dataset',
        help='Folder containing coordinates.csv and optional matrices'
    )

    parser.add_argument('--cities', type=int, default=30)
    parser.add_argument('--budget', type=int, default=4000)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--instance-seed', type=int, default=None)
    parser.add_argument('--out', default='results')
    parser.add_argument('--exact', action='store_true')
    parser.add_argument('--exact-limit', type=int, default=10)

    parser.add_argument(
        '--risk-model',
        choices=['independent', 'positive', 'negative'],
        default='independent'
    )

    parser.add_argument('--checkpoints', type=int, default=51)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--population-size', type=int, default=80)
    parser.add_argument('--mutation-rate', type=float, default=0.3)
    parser.add_argument('--crossover-rate', type=float, default=1.0)
    parser.add_argument('--sharing-radius', type=float, default=0.2)
    parser.add_argument('--sharing-exponent', type=float, default=1.0)
    parser.add_argument('--initial-temperature', type=float, default=0.05)
    parser.add_argument('--final-temperature', type=float, default=0.00005)
    parser.add_argument('--weight-count', type=int, default=21)
    parser.add_argument('--restart-probability', type=float, default=0.05)
    parser.add_argument('--reversal-probability', type=float, default=0.5)

    return parser


def validate_args(parser, args):
    if min(
        args.workers,
        args.population_size,
        args.weight_count
    ) < 1:
        parser.error(
            'Workers, population size and weight count must be positive'
        )

    for value in (
        args.mutation_rate,
        args.crossover_rate,
        args.restart_probability,
        args.reversal_probability
    ):
        if not 0 <= value <= 1:
            parser.error(
                'Probabilities must be between zero and one'
            )

    if (
        not all(
            math.isfinite(v) and v > 0
            for v in (
                args.sharing_radius,
                args.sharing_exponent,
                args.initial_temperature,
                args.final_temperature
            )
        )
        or args.final_temperature > args.initial_temperature
    ):
        parser.error(
            'Require positive finite sharing parameters and '
            '0 < final temperature <= initial temperature'
        )

    if args.checkpoints < 2:
        parser.error(
            'Require at least two convergence checkpoints'
        )

    if args.cities < 3 or args.budget < 2 or args.runs < 1:
        parser.error(
            'Require at least 3 cities, 2 evaluations and 1 run'
        )

    if args.exact and args.cities > args.exact_limit:
        parser.error(
            'Exact enumeration exceeds --exact-limit'
        )

    if any(
        x is not None and x < 0
        for x in (args.seed, args.instance_seed)
    ):
        parser.error(
            'Seeds must be nonnegative integers'
        )


# ---------- PARALLEL WORKER ----------

def execute_job(job):
    run, name, seed, matrices, args = job

    rng = np.random.default_rng(seed)

    tracker = ConvergenceTracker(
        args.budget,
        args.checkpoints
    )

    ga = dict(
        population_size=args.population_size,
        mutation_rate=args.mutation_rate,
        crossover_rate=args.crossover_rate
    )

    temperatures = dict(
        initial_temperature=args.initial_temperature,
        final_temperature=args.final_temperature
    )

    start = time.perf_counter()

    if name == 'nsga2':
        routes, values = nsga(
            matrices,
            args.budget,
            rng,
            tracker=tracker,
            **ga
        )

    elif name == 'nsga':
        routes, values = original_nsga(
            matrices,
            args.budget,
            rng,
            tracker=tracker,
            sigma=args.sharing_radius,
            alpha=args.sharing_exponent,
            **ga
        )

    elif name == 'mosa':
        routes, values = mosa(
            matrices,
            args.budget,
            rng,
            tracker=tracker,
            restart_probability=args.restart_probability,
            reversal_probability=args.reversal_probability,
            **temperatures
        )

    else:
        routes, values = anneal(
            matrices,
            args.budget,
            rng,
            adaptive=name == 'random_weight_sa',
            tracker=tracker,
            weight_count=args.weight_count,
            **temperatures
        )

    return (
        run,
        name,
        seed,
        routes,
        values,
        tracker.snapshots,
        time.perf_counter() - start
    )


# ---------- EXPERIMENT EXECUTION ----------

def run_experiment(args, out, run_stream):
    if getattr(args, 'dataset', None):
        coordinates, matrices, ids = load_dataset(
            args.dataset,
            args.instance_seed,
            args.risk_model
        )

        with (out / 'city_ids.csv').open(
            'w', newline=''
        ) as f:
            writer = csv.writer(f)
            writer.writerow(['city_id', 'source_id'])
            writer.writerows(enumerate(ids))

    else:
        coordinates, matrices = instance(
            args.cities,
            args.instance_seed,
            args.risk_model
        )

    save_instance(out, coordinates, matrices, args)

    scale = np.maximum(
        args.cities * matrices.max(axis=(1, 2)),
        1e-12
    )

    reference = np.array([1.1, 1.1])

    rows = []
    all_runs = []
    route_runs = []
    histories = []

    methods = (
        'weighted_sa',
        'nsga2',
        'random_weight_sa',
        'mosa',
        'nsga'
    )

    streams = run_stream.spawn(args.runs * 4)
    nsga_streams = run_stream.spawn(args.runs)

    jobs = []

    for run in range(args.runs):
        for method_index, name in enumerate(methods):
            stream = (
                nsga_streams[run]
                if name == 'nsga'
                else streams[run * 4 + method_index]
            )

            run_seed = int(
                stream.generate_state(
                    1,
                    dtype=np.uint64
                )[0]
            )

            jobs.append((
                run,
                name,
                run_seed,
                matrices,
                args
            ))

    if args.workers == 1:
        results = list(map(execute_job, jobs))

    else:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(jobs))
        ) as pool:
            results = list(pool.map(execute_job, jobs))

    for (
        run,
        name,
        run_seed,
        routes,
        objectives,
        snapshots,
        elapsed
    ) in results:

        histories.append((run, name, snapshots))

        all_runs.append((
            run,
            name,
            objectives / scale
        ))

        route_runs.append((
            name,
            routes,
            objectives
        ))

        save_routes(
            out / f'{name}_{run}.csv',
            routes,
            objectives
        )

        rows.append(dict(
            run=run,
            method=name,
            run_seed=run_seed,
            evaluations=args.budget,
            seconds=elapsed,
            hypervolume=hv(
                objectives / scale,
                reference
            ),
            front_size=len(objectives)
        ))

    pooled = np.concatenate([
        objectives
        for _, _, objectives in all_runs
    ])

    pooled = np.unique(pooled, axis=0)

    _, target = archive(
        np.arange(len(pooled)),
        pooled
    )

    exact_rows = []

    if args.exact:
        start = time.perf_counter()

        exact_routes, exact_values, count = exact_pareto(
            matrices
        )

        exact_seconds = time.perf_counter() - start

        assert count == math.factorial(args.cities - 1) // 2

        target = exact_values / scale
        exact_hv = hv(target, reference)

        save_routes(
            out / 'exact_pareto.csv',
            exact_routes,
            exact_values
        )

        (out / 'exact_summary.json').write_text(
            json.dumps(dict(
                tours=count,
                seconds=exact_seconds,
                hypervolume=exact_hv
            ), indent=4)
        )

        plt.scatter(
            *exact_values.T,
            label='Exact Pareto front',
            marker='x',
            c='black',
            s=40
        )

    upper = np.triu_indices(args.cities, 1)

    correlation = np.corrcoef(
        matrices[0][upper],
        matrices[1][upper]
    )[0, 1]

    (out / 'instance_summary.json').write_text(
        json.dumps(dict(
            edge_correlation=float(correlation),
            reference=reference.tolist(),
            objective_scale=scale.tolist()
        ), indent=4)
    )

    for row, (_, _, objectives) in zip(rows, all_runs):
        row['igd_plus'] = igd_plus(objectives, target)

        row['igd_reference'] = (
            'exact' if args.exact else 'pooled'
        )

        if args.exact:
            gaps = (
                objectives.min(axis=0)
                - target.min(axis=0)
            ) * scale

            exact_rows.append(dict(
                run=row['run'],
                method=row['method'],
                hypervolume_ratio=row['hypervolume'] / exact_hv,
                recovery_rate=recovery_rate(objectives, target),
                igd_plus=row['igd_plus'],
                distance_gap=gaps[0],
                risk_gap=gaps[1]
            ))

    if exact_rows:
        with (out / 'exact_comparison.csv').open(
            'w', newline=''
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(exact_rows[0])
            )

            writer.writeheader()
            writer.writerows(exact_rows)

    with (out / 'metrics.csv').open(
        'w', newline=''
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    for name in methods:
        objectives = np.concatenate([
            objectives
            for _, method, objectives in all_runs
            if method == name
        ])

        objectives = np.unique(objectives, axis=0)

        _, objectives = archive(
            np.arange(len(objectives)),
            objectives
        )

        objectives = objectives * scale

        plt.scatter(
            objectives[:, 0],
            objectives[:, 1],
            label=name,
            s=15
        )

    plt.xlabel('Distance')
    plt.ylabel('Risk (additive score)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / 'pareto.png', dpi=180)
    plt.close()

    save_visualizations(
        out,
        coordinates,
        matrices,
        rows,
        exact_rows,
        all_runs,
        route_runs,
        scale,
        target,
        args.exact
    )

    save_convergence(
        out,
        histories,
        scale,
        reference,
        target,
        args.exact
    )


# ---------- DATA VISUALIZATION ----------

def save_visualizations(
    out,
    coordinates,
    matrices,
    rows,
    exact_rows,
    all_runs,
    route_runs,
    scale,
    target,
    exact
):
    names = list(dict.fromkeys(
        row['method'] for row in rows
    ))

    labels = {
        'weighted_sa': 'Weighted-sum SA',
        'nsga2': 'NSGA-II',
        'random_weight_sa': 'Random-weight SA',
        'mosa': 'MOSA',
        'nsga': 'NSGA'
    }

    def finish(fig, filename):
        fig.tight_layout()

        fig.savefig(
            out / filename,
            dpi=180,
            bbox_inches='tight'
        )

        plt.close(fig)

    def metric_plot(
        data,
        key,
        filename,
        title,
        ylabel,
        multiplier=1
    ):
        fig, ax = plt.subplots(
            figsize=(max(7, 1.8 * len(names)), 4)
        )

        for i, name in enumerate(names):
            values = np.array([
                row[key]
                for row in data
                if row['method'] == name
            ]) * multiplier

            ax.bar(
                i,
                values.mean(),
                yerr=(
                    values.std(ddof=1)
                    if len(values) > 1 else 0
                ),
                alpha=.55,
                capsize=5
            )

            ax.scatter(
                np.full(len(values), i),
                values,
                s=18,
                zorder=3
            )

        ax.set_xticks(
            range(len(names)),
            [labels[n] for n in names]
        )

        ax.set(title=title, ylabel=ylabel)
        ax.grid(axis='y', alpha=.2)

        finish(fig, filename)

    for key, title, ylabel in [
        (
            'hypervolume',
            'Hypervolume (higher is better)',
            'Normalized hypervolume'
        ),
        (
            'igd_plus',
            'IGD+ (lower is better)',
            'Normalized IGD+'
        ),
        (
            'seconds',
            'Algorithm runtime',
            'Seconds'
        ),
        (
            'front_size',
            'Nondominated objective vectors per run',
            'Count'
        )
    ]:
        metric_plot(
            rows,
            key,
            ('runtime' if key == 'seconds' else key) + '.png',
            title,
            ylabel
        )

    fig, axes = plt.subplots(
        1,
        len(names),
        figsize=(3.2 * len(names), 4),
        sharex=True,
        sharey=True
    )

    for ax, name in zip(axes, names):
        values = np.concatenate([
            v for _, method, v in all_runs
            if method == name
        ]) * scale

        ax.scatter(
            *values.T,
            s=12,
            alpha=.6,
            label='Run archives'
        )

        if exact:
            ax.scatter(
                *(target * scale).T,
                marker='x',
                s=24,
                label='Exact front'
            )

            ax.legend(fontsize=8)

        ax.set(
            title=labels[name],
            xlabel='Distance'
        )

    axes[0].set_ylabel('Risk (additive score)')

    finish(fig, 'pareto_individual.png')

    # City map.

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(*coordinates.T)

    if len(coordinates) <= 50:
        for i, (x, y) in enumerate(coordinates):
            ax.annotate(
                str(i),
                (x, y),
                xytext=(3, 3),
                textcoords='offset points',
                fontsize=8
            )

    ax.set(
        title='Synthetic city layout',
        xlabel='X',
        ylabel='Y',
        aspect='equal'
    )

    finish(fig, 'city_map.png')

    # Distance and risk heatmaps.

    for name, matrix in zip(
        ('distance', 'risk'),
        matrices
    ):
        fig, ax = plt.subplots(figsize=(6, 5))

        image = ax.imshow(
            matrix,
            interpolation='nearest'
        )

        fig.colorbar(
            image,
            ax=ax,
            label=name.capitalize()
        )

        ax.set(
            title=f'{name.capitalize()} matrix',
            xlabel='City ID',
            ylabel='City ID'
        )

        finish(fig, f'{name}_heatmap.png')

    # Distance-risk correlation.

    upper = np.triu_indices(len(coordinates), 1)

    d = matrices[0][upper]
    r = matrices[1][upper]

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.scatter(d, r, s=10, alpha=.4)

    ax.set(
        title=(
            'Edge distance vs risk '
            f'(Pearson r = {np.corrcoef(d, r)[0, 1]:.3f})'
        ),
        xlabel='Edge distance',
        ylabel='Edge risk'
    )

    finish(fig, 'distance_risk_correlation.png')

    # Best and balanced routes.

    for mode, title in [
        ('best_distance', 'Shortest archived routes'),
        ('best_risk', 'Lowest-risk archived routes'),
        ('balanced', 'Equal-weight normalized compromise routes')
    ]:
        fig, axes = plt.subplots(
            1,
            len(names),
            figsize=(3.5 * len(names), 4),
            sharex=True,
            sharey=True
        )

        fig.suptitle(title)

        for ax, name in zip(axes, names):
            routes = np.concatenate([
                r for method, r, v in route_runs
                if method == name
            ])

            values = np.concatenate([
                v for method, r, v in route_runs
                if method == name
            ])

            scores = (
                values[:, 0]
                if mode == 'best_distance'
                else values[:, 1]
                if mode == 'best_risk'
                else (values / scale).mean(axis=1)
            )

            i = np.argmin(scores)
            route = routes[i]

            closed = coordinates[
                np.r_[route, route[0]]
            ]

            ax.plot(
                *closed.T,
                '-o',
                markersize=3,
                linewidth=1
            )

            ax.set(
                title=(
                    f'{labels[name]}\n'
                    f'Distance {values[i, 0]:.2f} | '
                    f'Risk {values[i, 1]:.3f}'
                ),
                aspect='equal',
                xlabel='X'
            )

        axes[0].set_ylabel('Y')

        finish(fig, f'{mode}_routes.png')

    # Exact comparison visualizations.

    if exact_rows:
        metric_plot(
            exact_rows,
            'hypervolume_ratio',
            'hypervolume_ratio.png',
            'Exact hypervolume recovered',
            'Percent',
            100
        )

        metric_plot(
            exact_rows,
            'recovery_rate',
            'pareto_recovery.png',
            'Exact Pareto objective vectors recovered',
            'Percent',
            100
        )

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(11, 4)
        )

        for ax, key, title in zip(
            axes,
            ('distance_gap', 'risk_gap'),
            ('Distance gap', 'Risk gap')
        ):
            for i, name in enumerate(names):
                values = [
                    row[key]
                    for row in exact_rows
                    if row['method'] == name
                ]

                ax.bar(i, np.mean(values), alpha=.55)

                ax.scatter(
                    np.full(len(values), i),
                    values,
                    s=18
                )

            ax.set_xticks(
                range(len(names)),
                [labels[n] for n in names],
                rotation=15
            )

            ax.set(
                title=title,
                ylabel='Absolute gap from optimum'
            )

        finish(fig, 'optimality_gaps.png')


# ---------- CONVERGENCE VISUALIZATIONS ----------

def save_convergence(
    out,
    histories,
    scale,
    reference,
    target,
    exact
):
    rows = []

    for run, name, snapshots in histories:
        for evaluations, values in snapshots:
            normalized = values / scale

            rows.append(dict(
                run=run,
                method=name,
                evaluations=evaluations,
                hypervolume=hv(normalized, reference),
                igd_plus=igd_plus(normalized, target),
                best_distance=values[:, 0].min(),
                best_risk=values[:, 1].min(),
                front_size=len(values),
                igd_reference='exact' if exact else 'pooled'
            ))

    with (out / 'convergence.csv').open(
        'w', newline=''
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    names = list(dict.fromkeys(
        row['method'] for row in rows
    ))

    for key, filename, label in [
        ('hypervolume', 'hypervolume', 'Normalized hypervolume'),
        ('igd_plus', 'igd_plus', 'Normalized IGD+'),
        ('best_distance', 'distance', 'Best distance'),
        ('best_risk', 'risk', 'Best risk'),
        ('front_size', 'front_size', 'Archive size')
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))

        for name in names:
            selected = [
                row for row in rows
                if row['method'] == name
            ]

            x = sorted({
                row['evaluations']
                for row in selected
            })

            values = np.array([
                [
                    row[key]
                    for row in selected
                    if row['evaluations'] == step
                ]
                for step in x
            ])

            mean = values.mean(axis=1)

            line, = ax.plot(
                x,
                mean,
                label=name
            )

            if values.shape[1] > 1:
                sd = values.std(axis=1, ddof=1)

                ax.fill_between(
                    x,
                    mean - sd,
                    mean + sd,
                    alpha=.15,
                    color=line.get_color()
                )

        ax.set(
            xlabel='Objective evaluations',
            ylabel=label,
            title=f'{label} convergence'
        )

        ax.legend()
        fig.tight_layout()

        fig.savefig(
            out / f'{filename}_convergence.png',
            dpi=180
        )

        plt.close(fig)


# ---------- MAIN ENTRY POINT ----------

def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.dataset:
        args.cities = len(
            load_dataset(
                args.dataset,
                0,
                args.risk_model
            )[0]
        )

    validate_args(parser, args)

    args.run_type = (
        'seeded'
        if args.seed is not None
        or args.instance_seed is not None
        else 'unseeded'
    )

    args.seed = (
        args.seed
        if args.seed is not None
        else secrets.randbits(64)
    )

    instance_stream, run_stream = (
        np.random.SeedSequence(args.seed).spawn(2)
    )

    if args.instance_seed is None:
        args.instance_seed = int(
            instance_stream.generate_state(
                1,
                dtype=np.uint64
            )[0]
        )

    print(f'Experiment seed: {args.seed}')
    print(f'Instance seed: {args.instance_seed}')

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)

    category = root / args.run_type

    if category.is_symlink() or (
        category.exists() and not category.is_dir()
    ):
        parser.error(
            f'Unsafe results category: {category}'
        )

    category.mkdir(exist_ok=True)

    experiment_type = (
        f'exact_{args.risk_model}'
        if args.exact
        else args.risk_model
    )

    if args.dataset:
        experiment_type = (
            'dataset_'
            + Path(args.dataset).resolve().name
            + '_'
            + experiment_type
        )

    destination = category / experiment_type

    if destination.is_symlink() or (
        destination.exists() and not destination.is_dir()
    ):
        parser.error(
            f'Unsafe results destination: {destination}'
        )

    with tempfile.TemporaryDirectory(
        dir=category,
        prefix='.experiment-'
    ) as temporary:

        out = Path(temporary) / 'new'
        out.mkdir()

        run_experiment(args, out, run_stream)

        backup = Path(temporary) / 'previous'

        if destination.exists():
            destination.rename(backup)

        try:
            out.rename(destination)

        except BaseException:
            if backup.exists():
                backup.rename(destination)

            raise

    print(f'Results: {destination.resolve()}')


if __name__ == '__main__':
    main()
