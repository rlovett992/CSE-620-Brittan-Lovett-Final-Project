import argparse
import itertools
import math
import csv
import json
import secrets
import tempfile
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Problem generation and evaluation

def instance(city_count, seed, risk_model="independent"):
    """Generate symmetric distance and risk matrices."""
    rng = np.random.default_rng(seed)
    coordinates = rng.uniform(0, 100, (city_count, 2))
    distances = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=2)
    risks = rng.uniform(0, 1, (city_count, city_count))
    risks = (risks + risks.T) / 2
    if risk_model != "independent":
        normalized = distances / max(distances.max(), 1e-12)
        signal = normalized if risk_model == "positive" else 1 - normalized
        risks = 0.8 * signal + 0.2 * risks
    np.fill_diagonal(risks, 0)
    return (coordinates, np.stack([distances, risks]))

def evaluate(route, matrices):
    """Evaluate both objectives for a closed tour."""
    return np.sort(matrices[:, route, np.roll(route, -1)], axis=1).sum(axis=1)

# Pareto utilities and genetic operators

def fronts(objectives):
    """Return nondominated fronts in increasing rank order."""
    dominates = (objectives[:, None, :] <= objectives[None, :, :]).all(2) & (objectives[:, None, :] < objectives[None, :, :]).any(2)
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
    """Calculate NSGA-II crowding distances for one front."""
    size = len(objectives)
    distances = np.zeros(size)
    if size <= 2:
        return np.full(size, np.inf)
    for objective in range(objectives.shape[1]):
        order = np.argsort(objectives[:, objective])
        span = objectives[order[-1], objective] - objectives[order[0], objective]
        if span > 0:
            distances[order[[0, -1]]] = np.inf
            distances[order[1:-1]] += (objectives[order[2:], objective] - objectives[order[:-2], objective]) / span
    return distances

def mutate(route, rng):
    """Reverse a randomly selected segment of a tour."""
    route = route.copy()
    left, right = sorted(rng.choice(len(route), 2, replace=False))
    route[left:right + 1] = route[left:right + 1][::-1]
    return route

def cross(parent_a, parent_b, rng):
    """Perform order crossover while preserving valid permutations."""
    left, right = sorted(rng.choice(len(parent_a), 2, replace=False))
    child = np.full(len(parent_a), -1)
    child[left:right + 1] = parent_a[left:right + 1]
    used = set(child[left:right + 1])
    values = [x for x in np.roll(parent_b, -right - 1) if x not in used]
    slots = [k % len(parent_a) for k in range(right + 1, right + 1 + len(parent_a)) if child[k % len(parent_a)] == -1]
    child[slots] = values
    return child

def archive(routes, objectives):
    """Keep unique nondominated objective vectors and their routes."""
    # Sort by distance, then risk; retain strictly improving risk values.
    order = np.lexsort((objectives[:, 1], objectives[:, 0]))
    ordered = objectives[order]
    previous = np.r_[np.inf, np.minimum.accumulate(ordered[:, 1])[:-1]]
    keep = order[ordered[:, 1] < previous]
    return routes[keep], objectives[keep]


def exact_pareto(matrices, batch_size=8192):
    """Enumerate symmetric tours in bounded batches, fixing city zero."""
    n = matrices.shape[1]
    if not np.array_equal(matrices, matrices.transpose(0, 2, 1)):
        raise ValueError("Exact solver requires symmetric matrices")
    tours = ((0, *tail) for tail in itertools.permutations(range(1, n))
             if tail[0] < tail[-1])
    routes = np.empty((0, n), dtype=int)
    objectives = np.empty((0, 2))
    count = 0
    while batch := list(itertools.islice(tours, batch_size)):
        candidates = np.array(batch)
        values = np.sort(matrices[:, candidates, np.roll(candidates, -1, axis=1)], axis=2).sum(axis=2).T
        routes, objectives = archive(np.concatenate((routes, candidates)),
                                     np.concatenate((objectives, values)))
        count += len(batch)
    return routes, objectives, count


def igd_plus(objectives, target):
    """Mean distance from reference points to their closest approximation."""
    return float(np.mean([np.linalg.norm(np.maximum(objectives - point, 0), axis=1).min()
                          for point in target]))


def recovery_rate(objectives, target):
    """Fraction of exact objective vectors recovered, with numeric tolerance."""
    return float(np.mean([np.isclose(objectives, point, rtol=1e-10, atol=1e-12).all(axis=1).any()
                          for point in target]))

# Optimization algorithms

def tracked_evaluate(route, matrices, tracker):
    objective = evaluate(route, matrices)
    if tracker is not None:
        tracker.record(objective)
    return objective


def nsga(matrices, budget, rng, population_size=80, tracker=None):
    """Run NSGA-II within the objective evaluation budget."""
    city_count = matrices.shape[1]
    population_size = min(population_size, budget)
    population = np.array([rng.permutation(city_count) for _ in range(population_size)])
    objectives = np.array([tracked_evaluate(candidate, matrices, tracker) for candidate in population])
    archive_routes, archive_objectives = archive(population, objectives)
    used = population_size
    while used < budget:
        rank = np.zeros(len(population))
        crowding = np.zeros(len(population))
        for i, front in enumerate(fronts(objectives)):
            rank[front] = i
            crowding[front] = crowd(objectives[front])

        def pick():
            a, b = rng.integers(len(population), size=2)
            return population[min((a, b), key=lambda candidate: (rank[candidate], -crowding[candidate]))]
        offspring = []
        for _ in range(min(population_size, budget - used)):
            candidate = cross(pick(), pick(), rng)
            if rng.random() < 0.3:
                candidate = mutate(candidate, rng)
            offspring.append(candidate)
        offspring = np.array(offspring)
        offspring_objectives = np.array([tracked_evaluate(candidate, matrices, tracker) for candidate in offspring])
        used += len(offspring)
        archive_routes, archive_objectives = archive(np.concatenate([archive_routes, offspring]), np.concatenate([archive_objectives, offspring_objectives]))
        population = np.concatenate([population, offspring])
        objectives = np.concatenate([objectives, offspring_objectives])
        keep = []
        for front in fronts(objectives):
            keep.extend(front[np.argsort(-crowd(objectives[front]))][:population_size - len(keep)])
            if len(keep) == population_size:
                break
        population, objectives = (population[keep], objectives[keep])
    return (archive_routes, archive_objectives)

def sharing_fitness(objectives, sigma=0.2, alpha=1.0):
    """Assign rank-ordered shared fitness in normalized objective space."""
    span = np.maximum(np.ptp(objectives, axis=0), 1e-12)
    normalized = (objectives - objectives.min(axis=0)) / span
    fitness = np.zeros(len(objectives))
    base = float(len(objectives))
    for front in fronts(objectives):
        points = normalized[front]
        distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
        niche = np.maximum(0, 1 - (distances / sigma) ** alpha).sum(axis=1)
        fitness[front] = base / niche
        base = 0.99 * fitness[front].min()
    return fitness


def original_nsga(matrices, budget, rng, population_size=80, tracker=None):
    """NSGA-style generational GA with fitness sharing and roulette selection.

    The external archive is for reporting only, not reproductive selection.
    """
    city_count = matrices.shape[1]
    population_size = min(population_size, budget)
    population = np.array([rng.permutation(city_count) for _ in range(population_size)])
    objectives = np.array([tracked_evaluate(route, matrices, tracker) for route in population])
    archive_routes, archive_values = archive(population, objectives)
    used = population_size
    while used < budget:
        fitness = sharing_fitness(objectives)
        probabilities = fitness / fitness.sum()
        count = min(population_size, budget - used)
        parents = rng.choice(len(population), size=(count, 2), p=probabilities)
        children = []
        for a, b in parents:
            child = cross(population[a], population[b], rng)
            if rng.random() < 0.3:
                child = mutate(child, rng)
            children.append(child)
        population = np.array(children)
        objectives = np.array([tracked_evaluate(route, matrices, tracker) for route in population])
        used += count
        archive_routes, archive_values = archive(
            np.concatenate((archive_routes, population)),
            np.concatenate((archive_values, objectives)))
    return archive_routes, archive_values


def anneal(matrices, budget, rng, adaptive=False, tracker=None):
    """Run weighted-sum or random-weight simulated annealing."""
    scale = matrices.shape[1] * matrices.max(axis=(1, 2))
    scale = np.maximum(scale, 1e-12)
    weights = np.linspace(0, 1, min(21, budget))
    routes = []
    objectives = []
    for i, fixed_weight in enumerate(weights):
        steps = budget // len(weights) + (i < budget % len(weights))
        route = rng.permutation(matrices.shape[1])
        current_objectives = tracked_evaluate(route, matrices, tracker)
        routes.append(route)
        objectives.append(current_objectives)
        for j in range(1, steps):
            candidate = mutate(route, rng)
            candidate_objectives = tracked_evaluate(candidate, matrices, tracker)
            routes.append(candidate)
            objectives.append(candidate_objectives)
            weight = rng.random() if adaptive else fixed_weight
            delta = (candidate_objectives - current_objectives) / scale @ np.array([weight, 1 - weight])
            temperature = 0.05 * 0.001 ** (j / max(1, steps - 1))
            if delta <= 0 or rng.random() < np.exp(-delta / temperature):
                route, current_objectives = (candidate, candidate_objectives)
    return archive(np.array(routes), np.array(objectives))

def mosa(matrices, budget, rng, initial_temperature=0.05,
         final_temperature=0.00005, restart_probability=0.05, tracker=None):
    """Dominance-based MOSA variant with an external nondominated archive."""
    scale = np.maximum(matrices.shape[1] * matrices.max(axis=(1, 2)), 1e-12)
    route = rng.permutation(matrices.shape[1])
    current = tracked_evaluate(route, matrices, tracker)
    routes, values = route[None, :], current[None, :]
    for step in range(1, budget):
        if rng.random() < restart_probability:
            # Favor sparsely populated portions of the archive.
            distances = crowd(values)
            a, b = rng.integers(len(routes), size=2)
            index = a if distances[a] >= distances[b] else b
            route, current = routes[index], values[index]
        if rng.random() < 0.5:
            candidate = mutate(route, rng)
        else:
            candidate = route.copy()
            a, b = rng.choice(len(route), 2, replace=False)
            candidate[a], candidate[b] = candidate[b], candidate[a]
        objective = tracked_evaluate(candidate, matrices, tracker)
        # Accept improvements and incomparable moves; penalize dominated moves.
        delta = (objective - current) / scale
        temperature = initial_temperature * (final_temperature / initial_temperature) ** (step / max(1, budget - 1))
        if not ((delta >= 0).all() and (delta > 0).any()) or rng.random() < np.exp(-delta.sum() / temperature):
            route, current = candidate, objective
        routes, values = archive(np.concatenate((routes, candidate[None, :])),
                                 np.concatenate((values, objective[None, :])))
    return routes, values


class ConvergenceTracker:
    """Record all evaluated candidates at common evaluation checkpoints."""
    def __init__(self, budget, checkpoints):
        self.checkpoints = set(np.linspace(1, budget, min(budget, checkpoints), dtype=int))
        self.pending = []
        self.snapshots = []
        self.values = np.empty((0, 2))
        self.count = 0

    def record(self, objective):
        self.count += 1
        self.pending.append(objective.copy())
        if self.count in self.checkpoints:
            values = np.concatenate((self.values, np.array(self.pending)))
            _, self.values = archive(np.arange(len(values)), values)
            self.snapshots.append((self.count, self.values.copy()))
            self.pending.clear()


# Performance metrics

def hv(objectives, reference):
    """Calculate two-dimensional minimization hypervolume."""
    objectives = objectives[(objectives < reference).all(1)]
    area = 0.0
    previous_risk = reference[1]
    for distance, risk in objectives[np.argsort(objectives[:, 0])]:
        if risk < previous_risk:
            area += (reference[0] - distance) * (previous_risk - risk)
            previous_risk = risk
    return area

# Readable output files

def save_instance(out, xy, m, args):
    """Write the instance and experiment configuration as readable files."""
    with (out / 'coordinates.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['city_id', 'x', 'y'])
        writer.writerows(((i, *point) for i, point in enumerate(xy)))
    for name, matrix in zip(('distance', 'risk'), m):
        with (out / f'{name}_matrix.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['city_id', *range(len(xy))])
            writer.writerows(((i, *row) for i, row in enumerate(matrix)))
    (out / 'config.json').write_text(json.dumps(vars(args), indent=4) + '\n', encoding='utf-8')

def save_routes(path, routes, objectives):
    """Write routes and their objective values to CSV."""
    with path.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['solution_id', 'distance', 'risk', 'route'])
        for i, (route, objective) in enumerate(zip(routes, objectives)):
            closed_route = [*route, route[0]]
            writer.writerow([i, *objective, ' -> '.join(map(str, closed_route))])

# Command-line interface and result management

def main():
    """Parse arguments, initialize seeds, and safely replace results."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--cities', type=int, default=30)
    parser.add_argument('--budget', type=int, default=4000)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--instance-seed', type=int, default=None)
    parser.add_argument('--out', default='results')
    parser.add_argument('--exact', action='store_true')
    parser.add_argument('--exact-limit', type=int, default=10)
    parser.add_argument('--risk-model', choices=['independent', 'positive', 'negative'], default='independent')
    parser.add_argument('--checkpoints', type=int, default=51)
    args = parser.parse_args()
    if args.checkpoints < 2:
        parser.error('Require at least two convergence checkpoints')
    if args.cities < 3 or args.budget < 2 or args.runs < 1:
        parser.error("Require at least 3 cities, 2 evaluations and 1 run")
    if args.exact and args.cities > args.exact_limit:
        parser.error("Exact enumeration exceeds --exact-limit; increase explicitly if desired")
    if any((x is not None and x < 0 for x in (args.seed, args.instance_seed))):
        parser.error('Seeds must be nonnegative integers')
    args.run_type = 'seeded' if args.seed is not None or args.instance_seed is not None else 'unseeded'
    args.seed = args.seed if args.seed is not None else secrets.randbits(64)
    instance_stream, run_stream = np.random.SeedSequence(args.seed).spawn(2)
    if args.instance_seed is None:
        args.instance_seed = int(instance_stream.generate_state(1, dtype=np.uint64)[0])
    print(f'Experiment seed: {args.seed}')
    print(f'Instance seed: {args.instance_seed}')
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    category = root / args.run_type
    if category.is_symlink() or (category.exists() and not category.is_dir()):
        parser.error(f'Unsafe results category: {category}')
    category.mkdir(exist_ok=True)
    experiment_type = f"exact_{args.risk_model}" if args.exact else args.risk_model
    destination = category / experiment_type
    if destination.is_symlink() or (destination.exists() and (not destination.is_dir())):
        parser.error(f'Unsafe results destination: {destination}')
    with tempfile.TemporaryDirectory(prefix='.motsp-', dir=root) as temporary:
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

# Experiment execution and visualization

def run_experiment(args, out, run_stream):
    """Run all algorithms, calculate metrics, and save plots."""
    coordinates, matrices = instance(args.cities, args.instance_seed, args.risk_model)
    save_instance(out, coordinates, matrices, args)
    scale = np.maximum(args.cities * matrices.max(axis=(1, 2)), 1e-12)
    reference = np.array([1.1, 1.1])
    rows = []
    all_runs = []
    route_runs = []
    methods = {'weighted_sa': anneal, 'nsga2': nsga, 'random_weight_sa': lambda matrices, b, r, tracker=None: anneal(matrices, b, r, True, tracker), 'mosa': mosa, 'nsga': original_nsga}
    histories = []
    streams = run_stream.spawn(args.runs * 4)
    nsga_streams = run_stream.spawn(args.runs)
    for run in range(args.runs):
        for method_index, (name, algorithm) in enumerate(methods.items()):
            stream = nsga_streams[run] if name == "nsga" else streams[run * 4 + method_index]
            run_seed = int(stream.generate_state(1, dtype=np.uint64)[0])
            tracker = ConvergenceTracker(args.budget, args.checkpoints)
            start = time.perf_counter()
            routes, objectives = algorithm(matrices, args.budget, np.random.default_rng(run_seed), tracker=tracker)
            histories.append((run, name, tracker.snapshots))
            elapsed = time.perf_counter() - start
            all_runs.append((run, name, objectives / scale))
            route_runs.append((name, routes, objectives))
            save_routes(out / f'{name}_{run}.csv', routes, objectives)
            rows.append(dict(run=run, method=name, run_seed=run_seed, evaluations=args.budget, seconds=elapsed, hypervolume=hv(objectives / scale, reference), front_size=len(objectives)))
    pooled = np.concatenate([objectives for _, _, objectives in all_runs])
    pooled = np.unique(pooled, axis=0)
    _, target = archive(np.arange(len(pooled)), pooled)
    exact_rows = []
    if args.exact:
        start = time.perf_counter()
        exact_routes, exact_values, count = exact_pareto(matrices)
        exact_seconds = time.perf_counter() - start
        assert count == math.factorial(args.cities - 1) // 2
        target = exact_values / scale
        exact_hv = hv(target, reference)
        save_routes(out / 'exact_pareto.csv', exact_routes, exact_values)
        (out / 'exact_summary.json').write_text(json.dumps(dict(tours=count, seconds=exact_seconds, hypervolume=exact_hv), indent=4))
        plt.scatter(*exact_values.T, label='Exact Pareto front', marker='x', c='black', s=40)
    upper = np.triu_indices(args.cities, 1)
    correlation = np.corrcoef(matrices[0][upper], matrices[1][upper])[0, 1]
    (out / 'instance_summary.json').write_text(json.dumps(dict(edge_correlation=float(correlation), reference=reference.tolist(), objective_scale=scale.tolist()), indent=4))
    for row, (_, _, objectives) in zip(rows, all_runs):
        row['igd_plus'] = igd_plus(objectives, target)
        row['igd_reference'] = 'exact' if args.exact else 'pooled'
        if args.exact:
            gaps = (objectives.min(axis=0) - target.min(axis=0)) * scale
            exact_rows.append(dict(run=row['run'], method=row['method'],
                                   hypervolume_ratio=row['hypervolume'] / exact_hv,
                                   recovery_rate=recovery_rate(objectives, target),
                                   igd_plus=row['igd_plus'], distance_gap=gaps[0], risk_gap=gaps[1]))
    if exact_rows:
        with (out / 'exact_comparison.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(exact_rows[0]))
            writer.writeheader()
            writer.writerows(exact_rows)
    with open(out / 'metrics.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in methods:
        objectives = np.concatenate([objectives for _, method, objectives in all_runs if method == name])
        objectives = np.unique(objectives, axis=0)
        _, objectives = archive(np.arange(len(objectives)), objectives)
        objectives = objectives * scale
        plt.scatter(objectives[:, 0], objectives[:, 1], label=name, s=15)
    plt.xlabel('Distance')
    plt.ylabel('Risk (additive score)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / 'pareto.png', dpi=180)
    plt.close()
    save_visualizations(out, coordinates, matrices, rows, exact_rows, all_runs, route_runs, scale, target, args.exact)
    save_convergence(out, histories, scale, reference, target, args.exact)

def save_visualizations(out, coordinates, matrices, rows, exact_rows, all_runs, route_runs, scale, target, exact):
    """Create report-ready figures without additional objective evaluations."""
    names = list(dict.fromkeys(row['method'] for row in rows))
    labels = {'weighted_sa': 'Weighted-sum SA', 'nsga2': 'NSGA-II',
              'random_weight_sa': 'Random-weight SA', 'mosa': 'MOSA', 'nsga': 'NSGA'}

    def finish(fig, filename):
        fig.tight_layout()
        fig.savefig(out / filename, dpi=180, bbox_inches='tight')
        plt.close(fig)

    def metric_plot(data, key, filename, title, ylabel, multiplier=1):
        fig, ax = plt.subplots(figsize=(max(7, 1.8 * len(names)), 4))
        for i, name in enumerate(names):
            values = np.array([row[key] for row in data if row['method'] == name]) * multiplier
            ax.bar(i, values.mean(), yerr=values.std(ddof=1) if len(values) > 1 else 0,
                   alpha=.55, capsize=5)
            ax.scatter(np.full(len(values), i), values, s=18, zorder=3)
        ax.set_xticks(range(len(names)), [labels[n] for n in names])
        ax.set(title=title, ylabel=ylabel)
        ax.grid(axis='y', alpha=.2)
        finish(fig, filename)

    for key, title, ylabel in [('hypervolume', 'Hypervolume (higher is better)', 'Normalized hypervolume'),
                               ('igd_plus', 'IGD+ (lower is better)', 'Normalized IGD+'),
                               ('seconds', 'Algorithm runtime', 'Seconds'),
                               ('front_size', 'Nondominated objective vectors per run', 'Count')]:
        metric_plot(rows, key, ('runtime' if key == 'seconds' else key) + '.png', title, ylabel)

    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 4), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        values = np.concatenate([v for _, method, v in all_runs if method == name]) * scale
        ax.scatter(*values.T, s=12, alpha=.6, label='Run archives')
        if exact:
            ax.scatter(*(target * scale).T, marker='x', s=24, label='Exact front')
            ax.legend(fontsize=8)
        ax.set(title=labels[name], xlabel='Distance')
    axes[0].set_ylabel('Risk (additive score)')
    finish(fig, 'pareto_individual.png')

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(*coordinates.T)
    if len(coordinates) <= 50:
        for i, (x, y) in enumerate(coordinates):
            ax.annotate(str(i), (x, y), xytext=(3, 3), textcoords='offset points', fontsize=8)
    ax.set(title='Synthetic city layout', xlabel='X', ylabel='Y', aspect='equal')
    finish(fig, 'city_map.png')

    for name, matrix in zip(('distance', 'risk'), matrices):
        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(matrix, interpolation='nearest')
        fig.colorbar(image, ax=ax, label=name.capitalize())
        ax.set(title=f'{name.capitalize()} matrix', xlabel='City ID', ylabel='City ID')
        finish(fig, f'{name}_heatmap.png')

    upper = np.triu_indices(len(coordinates), 1)
    d, r = matrices[0][upper], matrices[1][upper]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(d, r, s=10, alpha=.4)
    ax.set(title=f'Edge distance vs risk (Pearson r = {np.corrcoef(d, r)[0, 1]:.3f})',
           xlabel='Edge distance', ylabel='Edge risk')
    finish(fig, 'distance_risk_correlation.png')

    for mode, title in [('best_distance', 'Shortest archived routes'), ('best_risk', 'Lowest-risk archived routes'),
                        ('balanced', 'Equal-weight normalized compromise routes')]:
        fig, axes = plt.subplots(1, len(names), figsize=(3.5 * len(names), 4), sharex=True, sharey=True)
        fig.suptitle(title)
        for ax, name in zip(axes, names):
            routes = np.concatenate([r for method, r, v in route_runs if method == name])
            values = np.concatenate([v for method, r, v in route_runs if method == name])
            scores = values[:, 0] if mode == 'best_distance' else values[:, 1] if mode == 'best_risk' else (values / scale).mean(axis=1)
            i = np.argmin(scores)
            route = routes[i]
            closed = coordinates[np.r_[route, route[0]]]
            ax.plot(*closed.T, '-o', markersize=3, linewidth=1)
            ax.set(title=f'{labels[name]}\nDistance {values[i, 0]:.2f} | Risk {values[i, 1]:.3f}', aspect='equal', xlabel='X')
        axes[0].set_ylabel('Y')
        finish(fig, f'{mode}_routes.png')

    if exact_rows:
        metric_plot(exact_rows, 'hypervolume_ratio', 'hypervolume_ratio.png', 'Exact hypervolume recovered', 'Percent', 100)
        metric_plot(exact_rows, 'recovery_rate', 'pareto_recovery.png', 'Exact Pareto objective vectors recovered', 'Percent', 100)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, key, title in zip(axes, ('distance_gap', 'risk_gap'), ('Distance gap', 'Risk gap')):
            for i, name in enumerate(names):
                values = [row[key] for row in exact_rows if row['method'] == name]
                ax.bar(i, np.mean(values), alpha=.55)
                ax.scatter(np.full(len(values), i), values, s=18)
            ax.set_xticks(range(len(names)), [labels[n] for n in names], rotation=15)
            ax.set(title=title, ylabel='Absolute gap from optimum')
        finish(fig, 'optimality_gaps.png')


def save_convergence(out, histories, scale, reference, target, exact):
    """Export checkpoint metrics using the same final reference for every run."""
    rows = []
    for run, name, snapshots in histories:
        for evaluations, values in snapshots:
            normalized = values / scale
            rows.append(dict(run=run, method=name, evaluations=evaluations,
                             hypervolume=hv(normalized, reference),
                             igd_plus=igd_plus(normalized, target),
                             best_distance=values[:, 0].min(), best_risk=values[:, 1].min(),
                             front_size=len(values), igd_reference='exact' if exact else 'pooled'))
    with (out / 'convergence.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    names = list(dict.fromkeys(row['method'] for row in rows))
    for key, filename, label in [('hypervolume', 'hypervolume', 'Normalized hypervolume'),
                                 ('igd_plus', 'igd_plus', 'Normalized IGD+'),
                                 ('best_distance', 'distance', 'Best distance'),
                                 ('best_risk', 'risk', 'Best risk'),
                                 ('front_size', 'front_size', 'Archive size')]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name in names:
            selected = [row for row in rows if row['method'] == name]
            x = sorted({row['evaluations'] for row in selected})
            values = np.array([[row[key] for row in selected if row['evaluations'] == step] for step in x])
            mean = values.mean(axis=1)
            line, = ax.plot(x, mean, label=name)
            if values.shape[1] > 1:
                sd = values.std(axis=1, ddof=1)
                ax.fill_between(x, mean - sd, mean + sd, alpha=.15, color=line.get_color())
        ax.set(xlabel='Objective evaluations', ylabel=label, title=f'{label} convergence')
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f'{filename}_convergence.png', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    main()
