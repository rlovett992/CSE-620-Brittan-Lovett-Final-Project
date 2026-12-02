## How to Set Up

### Prerequisites

- Python 3.10 or newer
- pip
- Git (optional)
- Visual Studio Code or another Python-compatible editor

### Create a Virtual Environment

Open a terminal in the project directory and create a Python
virtual environment:

```powershell
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Alternatively, on Linux or macOS:

```bash
source venv/bin/activate
```

### Install Dependencies

Install the required Python libraries:

```powershell
pip install -r requirements.txt
```

The primary dependencies for this project are:

- NumPy: Numerical operations, matrix generation, and objective evaluation.
- Matplotlib: Data visualization and figure generation.

### Verify Installation

Run the included unit tests to verify that the project is
functioning correctly:

```powershell
python -m unittest -v
```

All tests should pass before conducting experiments.

---

## How to Run

### Standard Execution

Run the program using its default configuration:

```powershell
python main.py
```

By default, the program generates a random problem instance
with independent distance and risk objectives. Each optimization
algorithm is executed, evaluated, and compared against the others.

### Command-Line Arguments

| Argument | Description | Default |
|---|---|---|
| `--cities` | Number of cities in the TSP instance | 30 |
| `--budget` | Objective evaluation budget per algorithm per run | 4000 |
| `--runs` | Number of independent runs per algorithm | 3 |
| `--seed` | Experiment seed for reproducibility | Random |
| `--instance-seed` | Seed used specifically for instance generation | Automatically derived |
| `--risk-model` | Relationship between distance and risk | independent |
| `--exact` | Enable exhaustive Pareto front calculation | Disabled |
| `--out` | Root results directory | results |

To display the available command-line arguments:

```powershell
python main.py --help
```

### Seeded and Unseeded Execution

An unseeded experiment generates a new random seed each time
the program is executed:

```powershell
python main.py
```

A seeded experiment allows results to be reproduced:

```powershell
python main.py --seed 42
```

To reuse the same problem instance while allowing the
optimization algorithms to use new random seeds:

```powershell
python main.py --instance-seed 42
```

All generated seeds are recorded in the output files, allowing
previous experiments to be reproduced.

### Risk Models

Three risk models are currently supported.

#### Independent Risk

Distance and risk are generated independently of one another.

```powershell
python main.py --risk-model independent
```

#### Positively Correlated Risk

Shorter edges tend to have lower risk, while longer edges
tend to have higher risk. The objectives generally agree
with one another.

```powershell
python main.py --risk-model positive
```

#### Negatively Correlated Risk

Shorter edges tend to have higher risk, while longer edges
tend to have lower risk. This introduces stronger conflict
between the two objectives.

```powershell
python main.py --risk-model negative
```

### Exact Pareto Front Calculation

For small problem instances, exhaustive search can be used
to calculate the true Pareto front.

```powershell
python main.py --cities 10 --exact
```

Exact search has factorial time complexity and is not
recommended for large problem instances.

### Custom Experiments

Command-line arguments can be combined to create customized
experiments.

```powershell
python main.py --cities 50 --budget 10000 --runs 10
```

```powershell
python main.py --cities 10 --exact --seed 42 --risk-model negative
```

```powershell
python main.py --cities 100 --budget 50000 --runs 30 --risk-model positive
```

### Results Directory

Results are separated according to seeding behavior, risk
model, and whether exact search was enabled.

```text
results/
├── seeded/
│   ├── independent/
│   ├── positive/
│   ├── negative/
│   ├── exact_independent/
│   ├── exact_positive/
│   └── exact_negative/
└── unseeded/
    ├── independent/
    ├── positive/
    ├── negative/
    ├── exact_independent/
    ├── exact_positive/
    └── exact_negative/
```

Directories are created as needed.

Running an experiment replaces the previous results within
its corresponding directory. Results belonging to other
experiment categories remain unchanged.

Changing the number of cities, evaluation budget, number of
runs, or seed does not create a separate directory.

---

## Understanding the Results

The program generates CSV, JSON, and PNG files containing
experimental data, configuration information, performance
metrics, and visual representations of the results.

### Optimization Objectives

The problem contains two minimization objectives:

- **Distance:** The total distance traveled along a complete tour.
- **Risk:** The total accumulated risk associated with the edges
  traveled along a complete tour.

A desirable solution minimizes both objectives. However,
depending on the risk model, improving one objective may
cause the other objective to become worse.

The generated risk values are synthetic additive scores,
not measured probabilities of an accident or other event.

### Pareto Dominance

A solution dominates another solution if:

1. It is no worse in every objective.
2. It is strictly better in at least one objective.

A nondominated solution is a solution for which no other
solution in the comparison set satisfies both conditions.

The Pareto front represents the collection of nondominated
objective vectors. For approximate algorithms, this is the
best front discovered rather than a guaranteed optimal front.

### Pareto Front Visualizations

| File | Description |
|---|---|
| `pareto.png` | Combined Pareto fronts from all algorithms |
| `pareto_individual.png` | Individual Pareto fronts for each algorithm |

Each point represents a discovered solution.

- The horizontal axis represents total distance.
- The vertical axis represents total risk.
- Points closer to the bottom-left corner are generally desirable.
- A well-distributed front represents a diverse collection of
  trade-offs between distance and risk.

When exact search is enabled, the true Pareto front is
included for comparison.

### Performance Metrics

| Metric | Preferred Value | Description |
|---|---|---|
| Hypervolume | Higher | Measures the objective-space region dominated by the discovered front relative to a reference point |
| IGD+ | Lower | Measures how well the discovered front approximates a reference Pareto front |
| Front Size | Context dependent | Number of unique nondominated solutions discovered |
| Runtime | Lower | Time required to execute an algorithm |
| Hypervolume Ratio | Closer to 1 | Discovered hypervolume relative to exact hypervolume |
| Pareto Recovery Rate | Higher | Fraction of exact Pareto objective vectors recovered |
| Distance Optimality Gap | Closer to 0 | Difference from the optimal distance objective |
| Risk Optimality Gap | Closer to 0 | Difference from the optimal risk objective |

#### Hypervolume

Hypervolume measures the region of objective space dominated
by an algorithm's discovered Pareto front relative to a
reference point.

A higher hypervolume generally indicates better convergence
toward desirable objective values, better coverage of the
objective space, or both.

Hypervolume values should only be compared directly when
the same objective normalization and reference point are used.

#### Inverted Generational Distance Plus (IGD+)

IGD+ measures how well an algorithm's discovered solutions
approximate a reference Pareto front.

A lower IGD+ value indicates a better approximation.

When exact search is enabled, the true Pareto front is used
as the reference. Otherwise, the combined nondominated
solutions discovered by the tested algorithms are used as
an empirical reference front.

An empirical reference front is not guaranteed to contain
the globally optimal solutions.

#### Pareto Front Size

Front size represents the number of unique nondominated
solutions discovered by an algorithm.

A larger front may indicate greater solution diversity.
However, a larger front does not necessarily indicate
better overall solution quality.

Front size should be evaluated alongside hypervolume,
IGD+, and the Pareto front visualizations.

#### Runtime

Runtime measures how long an optimization algorithm takes
to execute.

Algorithms should be compared using equivalent objective
evaluation budgets and consistent hardware conditions.

Runtime may vary between experiments even when the same
random seed is used.

### Performance Visualizations

| File | Description |
|---|---|
| `hypervolume.png` | Hypervolume comparison between algorithms |
| `igd_plus.png` | IGD+ comparison between algorithms |
| `runtime.png` | Execution time comparison |
| `front_size.png` | Nondominated solution count comparison |

When multiple runs are performed, these visualizations
display individual run results, averages, and sample
standard deviation error bars.

A smaller standard deviation indicates more consistent
performance across independent runs. It does not necessarily
indicate better solution quality.

### Problem Instance Visualizations

| File | Description |
|---|---|
| `city_map.png` | Spatial distribution of the generated cities |
| `distance_heatmap.png` | Distance between every pair of cities |
| `risk_heatmap.png` | Risk associated with every pair of cities |
| `distance_risk_correlation.png` | Relationship between edge distance and edge risk |

#### City Map

The city map displays the coordinates of each generated
city. It provides a visual representation of the problem
instance being solved.

The coordinates are synthetic and do not necessarily
represent real geographic locations.

#### Distance and Risk Heatmaps

Each row and column represents a city.

The color of each cell represents the distance or risk
associated with traveling between the corresponding cities.
The color bar indicates the numerical value represented
by each color.

Because the current problem uses symmetric matrices,
traveling from city A to city B has the same distance
and risk as traveling from city B to city A.

Diagonal entries are zero because they represent traveling
from a city to itself.

#### Distance-Risk Correlation

The correlation plot displays the relationship between
distance and risk for individual edges.

Each point represents an edge between two cities.

The Pearson correlation coefficient indicates the strength
and direction of the linear relationship:

| Correlation | Interpretation |
|---|---|
| Near +1 | Strong positive correlation |
| Near 0 | Little or no linear correlation |
| Near -1 | Strong negative correlation |

Negative correlation generally creates greater conflict
between the objectives, making the multi-objective
optimization problem more interesting.

### Route Visualizations

| File | Description |
|---|---|
| `best_distance_routes.png` | Shortest discovered route from each algorithm |
| `best_risk_routes.png` | Lowest-risk discovered route from each algorithm |
| `balanced_routes.png` | Representative compromise route from each algorithm |

Each route visits every city exactly once before returning
to its starting city.

#### Best Distance Routes

Displays the discovered route with the lowest total
distance for each algorithm.

These routes may have relatively high risk because
distance is the primary selection criterion.

#### Best Risk Routes

Displays the discovered route with the lowest total
risk for each algorithm.

These routes may have relatively high distance because
risk is the primary selection criterion.

#### Balanced Routes

Displays a representative compromise between distance
and risk for each algorithm.

The selected route minimizes an equally weighted
combination of normalized distance and risk among the
available discovered solutions.

This does not necessarily represent a universally optimal
compromise, since the preferred balance between objectives
depends on the decision maker.

### Exact Search Visualizations

The following additional visualizations are generated
when the `--exact` argument is enabled.

| File | Description |
|---|---|
| `hypervolume_ratio.png` | Approximate hypervolume relative to exact hypervolume |
| `pareto_recovery.png` | Fraction of exact Pareto solutions recovered |
| `optimality_gaps.png` | Distance and risk gaps relative to their true optimal values |

#### Hypervolume Ratio

The hypervolume ratio compares an algorithm's discovered
hypervolume against the exact Pareto front's hypervolume.

A ratio of 1.0 (100%) indicates that the discovered front
achieves the same hypervolume as the exact front, using
the same normalization and reference point.

#### Pareto Recovery Rate

The Pareto recovery rate measures the fraction of exact
Pareto objective vectors discovered by an algorithm.

A recovery rate of 100% indicates that every exact Pareto
objective vector has been recovered.

A low recovery rate does not necessarily indicate poor
performance, since approximate solutions may still be
very close to the exact front.

#### Optimality Gaps

Optimality gaps measure the difference between the best
individual objective values discovered by an algorithm
and their corresponding true optimal values.

A gap of zero indicates that the algorithm discovered
the optimal value for that objective.

The optimal distance and optimal risk values may belong
to different routes.

### CSV and JSON Files

| File | Description |
|---|---|
| `config.json` | Experiment configuration and seeds |
| `instance_summary.json` | Problem instance statistics and correlation |
| `coordinates.csv` | City coordinates |
| `distance_matrix.csv` | Pairwise distance values |
| `risk_matrix.csv` | Pairwise risk values |
| `metrics.csv` | Performance metrics for each algorithm and run |
| `weighted_sa_*.csv` | Weighted-sum simulated annealing solutions |
| `nsga2_*.csv` | NSGA-II solutions |
| `random_weight_sa_*.csv` | Random-weight simulated annealing solutions |
| `exact_pareto.csv` | Exact nondominated solutions |
| `exact_comparison.csv` | Performance relative to the exact front |
| `exact_summary.json` | Exact search statistics |

Exact search files are only generated when exact search
is enabled.

The CSV files provide the underlying numerical data used
to generate the visualizations. They can be opened using
Microsoft Excel, Visual Studio Code, or other data analysis
software.

### Comparing Algorithms

No single metric should be used to determine which
algorithm performs best.

A complete comparison should consider:

- Solution quality.
- Pareto front coverage.
- Solution diversity.
- Computational efficiency.
- Consistency across independent runs.
- Performance across different problem sizes.
- Performance across different risk models.
- Accuracy relative to the exact Pareto front, when available.

All algorithms should be evaluated using identical problem
instances and equivalent objective evaluation budgets.

Conclusions should be based on multiple independent runs
and problem instances rather than a single experiment.