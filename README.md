# Multi-Objective Traveling Salesman Problem (MOTSP)

## Project Overview

This project investigates and compares several optimization algorithms for solving the Multi-Objective Traveling Salesman Problem (MOTSP).

Unlike the traditional Traveling Salesman Problem (TSP), which focuses exclusively on minimizing travel distance, this implementation considers two competing objectives:

- Minimizing total travel distance.
- Minimizing total travel risk.

The project evaluates the ability of different optimization algorithms to discover high-quality, diverse Pareto-optimal solutions under equivalent objective evaluation budgets.

The framework supports synthetic problem generation, external datasets, exact Pareto-front enumeration, convergence tracking, automated benchmarking, parameter sensitivity analysis, statistical comparisons, multiprocessing, and comprehensive data visualization.

---

## Table of Contents

- Mathematical Problem Formulation
- Implemented Algorithms
- Project Features
- Installation
- Running the Project
- Command-Line Arguments
- Risk Models
- Random Seeds and Reproducibility
- Exact Pareto Solver
- External Datasets
- Performance Metrics
- Convergence Analysis
- Data Visualization
- Multiprocessing
- Automated Benchmarking
- Parameter Sensitivity Analysis
- Statistical Analysis
- Final Research Experiments
- Output Organization
- Project Structure
- Testing and Validation
- Limitations
- Project Status
- Future Work

---

## Mathematical Problem Formulation

Given a set of `n` cities, a solution is represented as a permutation of city indices.

Each solution must visit every city exactly once before returning to its starting city.

Two symmetric matrices represent the costs associated with traveling between cities:

- `D[i,j]`: Distance between cities `i` and `j`.
- `R[i,j]`: Risk associated with traveling between cities `i` and `j`.

The two objective functions are:

```text
Minimize:

f1(π) = Σ D[π(i), π(i+1)]

f2(π) = Σ R[π(i), π(i+1)]
```

The final city is connected back to the starting city.

A solution dominates another solution if it is no worse in either objective and strictly better in at least one objective.

The goal is to approximate the Pareto front rather than identify a single universally optimal solution.

Risk is represented as an additive edge cost. It should not be interpreted as a probability of an accident, failure, or other real-world event.

---

## Implemented Algorithms

The project currently implements five optimization algorithms.

| Algorithm | Abbreviation | Classification |
|---|---|---|
| Weighted-Sum Simulated Annealing | Weighted SA | Scalarized optimization |
| Random-Weight Simulated Annealing | Random-Weight SA | Experimental multi-objective heuristic |
| Multi-Objective Simulated Annealing | MOSA | Dominance-based optimization |
| Nondominated Sorting Genetic Algorithm | NSGA | Evolutionary optimization |
| Nondominated Sorting Genetic Algorithm II | NSGA-II | Elitist evolutionary optimization |

### Weighted-Sum Simulated Annealing

Weighted-Sum Simulated Annealing serves as a baseline algorithm.

The two objectives are normalized and combined into a single scalar objective using a weighted sum.

```text
F(π) = w × normalized_distance
     + (1 - w) × normalized_risk
```

The algorithm performs multiple independent annealing restarts using different fixed objective weights.

Features include:

- Configurable number of objective weights.
- Geometric temperature reduction.
- Route inversion mutations.
- Probabilistic acceptance of inferior solutions.
- Nondominated solution archiving.

The default implementation uses 21 objective weights, or fewer when the evaluation budget is insufficient.

A limitation of weighted-sum optimization is that it may fail to recover unsupported solutions on nonconvex portions of the Pareto front.

### Random-Weight Simulated Annealing

Random-Weight Simulated Annealing is an experimental variation of the weighted-sum baseline.

Instead of maintaining a fixed objective weight throughout each annealing restart, the algorithm randomly selects a new objective weight for each candidate move.

This approach investigates whether dynamically changing objective preferences improves exploration of the objective space.

This algorithm is an experimental heuristic and is not intended to represent a canonical published MOSA algorithm.

### Multi-Objective Simulated Annealing (MOSA)

The implemented MOSA variant directly considers both objective functions without requiring a fixed scalarization weight.

Its main components include:

- Pareto dominance-based acceptance.
- Temperature-dependent acceptance of dominated solutions.
- External nondominated solution archive.
- Archive-guided restarts.
- Crowding-distance-based restart selection.
- Route inversion and city-swap mutations.
- Geometric cooling schedule.

Archive-guided restarts encourage exploration of less densely populated regions of the objective space.

The implementation is a project-specific MOSA variant rather than an exact reproduction of a particular published algorithm.

### Nondominated Sorting Genetic Algorithm (NSGA)

The original NSGA-style implementation uses nondominated sorting and fitness sharing to encourage the discovery of diverse solutions.

Its main components include:

- Nondominated population sorting.
- Objective-space normalization.
- Fitness sharing.
- Roulette-wheel parent selection.
- Order crossover.
- Route inversion mutation.
- Nonelitist generational replacement.

An external nondominated archive is maintained for performance measurement and comparison.

This archive does not introduce elitist survival into the evolving population.

The implementation is an adaptation of the original NSGA approach for permutation-based MOTSP solutions.

### Nondominated Sorting Genetic Algorithm II (NSGA-II)

NSGA-II improves upon the original NSGA approach through elitist selection and crowding-distance-based diversity preservation.

Its main components include:

- Nondominated sorting.
- Crowding-distance calculation.
- Binary tournament selection.
- Order crossover.
- Route inversion mutation.
- Combined parent and offspring populations.
- Elitist environmental selection.

NSGA-II is included as an established multi-objective evolutionary optimization method against which the other approaches can be compared.

### Fair Algorithm Comparison

All five algorithms receive the same objective evaluation budget and operate on the same problem instance within an experiment.

Each algorithm receives an independent derived random seed.

Every evaluated nondominated objective vector is eligible for inclusion in its external archive, including candidates rejected by the simulated annealing acceptance rules.

Consequently, reported Pareto fronts represent the best nondominated solutions discovered throughout execution rather than only the final population or final accepted solution.

---

## Project Features

The framework currently supports:

- Five optimization algorithms.
- Configurable problem sizes.
- Configurable objective evaluation budgets.
- Multiple independent runs.
- Three synthetic risk models.
- Exact Pareto-front enumeration.
- External geographic and Cartesian datasets.
- Custom distance and risk matrices.
- Nondominated solution archives.
- Objective normalization.
- Hypervolume and IGD+ calculations.
- Exact Pareto recovery measurements.
- Optimality gap calculations.
- Convergence tracking.
- Automated parameter sensitivity analysis.
- Automated benchmark suites.
- Statistical significance testing.
- Parallel algorithm execution.
- Reproducible random seed management.
- CSV and JSON data exports.
- Automated PNG visualization generation.
- Unit testing and integration testing.

---

## Installation

### Requirements

- Python 3.10 or newer.
- NumPy.
- Matplotlib.
- SciPy.

The project has been successfully tested on Windows using Python 3.14.

### Clone the Repository

```bash
git clone https://github.com/<username>/<repository>.git
```

Navigate into the repository directory.

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Optional Virtual Environment

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Install the dependencies inside the virtual environment:

```bash
python -m pip install -r requirements.txt
```

---

## Running the Project

### Default Experiment

```bash
python main.py
```

The default experiment uses:

| Setting | Default |
|---|---:|
| Cities | 30 |
| Objective evaluations per algorithm per run | 4,000 |
| Independent runs per algorithm | 3 |
| Optimization algorithms | 5 |
| Risk model | Independent |
| Convergence checkpoints | 51 |
| Parallel workers | 1 |
| Output directory | results |

The default experiment therefore performs 15 algorithm runs and 60,000 objective evaluations.

### Custom Experiment

```bash
python main.py --cities 50 --budget 10000 --runs 5
```

### Seeded Experiment

```bash
python main.py --cities 30 --budget 4000 --runs 3 --seed 42
```

### Parallel Experiment

```bash
python main.py --cities 50 --budget 10000 --runs 10 --workers 12
```

### Display Available Arguments

```bash
python main.py --help
```

---

## Command-Line Arguments

### General Experiment Configuration

| Argument | Default | Description |
|---|---|---|
| `--cities` | 30 | Number of synthetic cities |
| `--budget` | 4000 | Objective evaluations per algorithm per run |
| `--runs` | 3 | Independent runs per algorithm |
| `--seed` | Random | Experiment seed |
| `--instance-seed` | Derived | Problem instance seed |
| `--risk-model` | independent | Synthetic risk generation model |
| `--out` | results | Output directory |
| `--workers` | 1 | Number of parallel worker processes |
| `--checkpoints` | 51 | Requested convergence checkpoints |
| `--exact` | Disabled | Enable exact Pareto enumeration |
| `--exact-limit` | 10 | Maximum permitted exact problem size |
| `--dataset` | None | External dataset directory |

### Genetic Algorithm Configuration

| Argument | Default |
|---|---:|
| `--population-size` | 80 |
| `--mutation-rate` | 0.3 |
| `--crossover-rate` | 1.0 |
| `--sharing-radius` | 0.2 |
| `--sharing-exponent` | 1.0 |

Fitness-sharing parameters apply to the original NSGA-style implementation.

### Simulated Annealing Configuration

| Argument | Default |
|---|---:|
| `--initial-temperature` | 0.05 |
| `--final-temperature` | 0.00005 |
| `--weight-count` | 21 |
| `--restart-probability` | 0.05 |
| `--reversal-probability` | 0.5 |

The weight count applies to the weighted and random-weight annealing algorithms.

Restart probability and reversal probability apply to MOSA.

These defaults are provisional and may be adjusted following parameter sensitivity analysis.

---

## Risk Models

The framework supports three synthetic risk models.

### Independent Risk

```bash
python main.py --risk-model independent
```

Edge risk is generated independently of geographic distance.

This model provides a baseline in which distance and risk do not have an intentionally imposed correlation.

### Positive Correlation

```bash
python main.py --risk-model positive
```

Longer edges generally receive higher risk values.

This creates objectives that tend to agree with one another.

### Negative Correlation

```bash
python main.py --risk-model negative
```

Shorter edges generally receive higher risk values.

This creates a stronger conflict between minimizing distance and minimizing risk.

### Risk Model Validation

The measured Pearson correlation between distance and risk is recorded in `instance_summary.json`.

A scatter plot is also generated to visualize the relationship between edge distance and edge risk.

The actual correlation varies depending on the generated problem instance.

---

## Random Seeds and Reproducibility

By default, each experiment generates a new random experiment seed.

The framework derives separate random streams for problem generation and algorithm execution.

### Reproduce an Experiment

```bash
python main.py --seed 42
```

### Reuse a Problem Instance

```bash
python main.py --instance-seed 123
```

This preserves the generated problem instance while allowing algorithm runs to receive newly generated random seeds.

### Control Both Seeds

```bash
python main.py --seed 42 --instance-seed 123
```

Recorded seed information includes:

- Experiment seed.
- Instance seed.
- Individual algorithm run seeds.
- Benchmark suite seed.
- Parameter sensitivity experiment seed.

Seed information is stored in the corresponding CSV and JSON output files.

Reproducibility requires consistent problem settings, algorithm parameters, implementation versions, and compatible software versions.

Execution times are not expected to be identical between repeated runs.

---

## Exact Pareto Solver

The framework includes an exhaustive enumeration solver for small symmetric MOTSP instances.

```bash
python main.py --cities 10 --exact --seed 42
```

For symmetric problems, equivalent tours produced by rotation and reversal are excluded.

The number of unique tours is:

```text
(n - 1)! / 2
```

| Cities | Unique tours |
|---:|---:|
| 5 | 12 |
| 6 | 60 |
| 7 | 360 |
| 8 | 2,520 |
| 9 | 20,160 |
| 10 | 181,440 |
| 11 | 1,814,400 |
| 12 | 19,958,400 |
| 13 | 239,500,800 |

The default exact enumeration limit is 10 cities because the search space grows factorially.

The limit can be overridden:

```bash
python main.py --cities 11 --exact --exact-limit 11
```

Increasing the limit may significantly increase execution time.

### Exact Comparison

When exact enumeration is enabled, the framework compares each heuristic algorithm against the true Pareto front.

Additional measurements include:

- Exact hypervolume ratio.
- Pareto objective-vector recovery rate.
- Exact-reference IGD+.
- Minimum distance optimality gap.
- Minimum risk optimality gap.

Exact enumeration is used for validation and is not included in the heuristic algorithms' objective evaluation budgets.

---

## External Datasets

The framework supports externally supplied city coordinates and optional custom objective matrices.

An example dataset is included in the repository.

```bash
python main.py --dataset example_dataset
```

Exact enumeration can also be enabled:

```bash
python main.py --dataset example_dataset --exact --seed 42
```

### Dataset Directory Structure

```text
example_dataset/
├── coordinates.csv
├── distance_matrix.csv    (optional)
└── risk_matrix.csv        (optional)
```

### Geographic Coordinates

Geographic datasets use the following CSV format:

```csv
city_id,latitude,longitude
Louisville,38.25,-85.76
Lexington,38.04,-84.50
Frankfort,38.20,-84.87
Bowling Green,36.97,-86.44
```

Geographic distances are calculated using the Haversine formula and are expressed in kilometers.

These distances represent approximate great-circle distances rather than actual road distances.

### Cartesian Coordinates

Cartesian datasets use the following format:

```csv
city_id,x,y
A,0,0
B,10,5
C,20,15
D,5,20
```

Euclidean distance is used when a custom distance matrix is not provided.

### Custom Distance and Risk Matrices

Optional matrices use city identifiers as both row and column labels.

```csv
city_id,A,B,C
A,0,10,15
B,10,0,20
C,15,20,0
```

Custom matrices must:

- Include every city in the coordinate dataset.
- Contain finite, nonnegative values.
- Be symmetric within the loader's numerical tolerance.
- Have a zero diagonal.

If a risk matrix is not provided, the selected synthetic risk model is used.

If a custom risk matrix is provided, it takes precedence over synthetic risk generation.

The number of cities is automatically determined from the dataset.

Original city identifiers are preserved through the generated `city_ids.csv` mapping.

---

## Performance Metrics

The framework evaluates optimization quality using several complementary metrics.

### Hypervolume (HV)

Hypervolume measures the objective-space region dominated by an approximation front relative to a fixed reference point.

Higher hypervolume indicates better combined convergence and objective-space coverage.

Both objectives are normalized using shared upper bounds:

```text
Objective scale = number of cities × maximum edge cost
```

The normalized hypervolume reference point is:

```text
(1.1, 1.1)
```

### Inverted Generational Distance Plus (IGD+)

IGD+ measures how closely an approximation front represents a reference Pareto front.

Lower IGD+ values indicate better performance.

Two reference-front modes are supported:

| Mode | Reference front |
|---|---|
| Exact | True Pareto front from exhaustive enumeration |
| Standard | Pooled nondominated front from all algorithm runs |

The pooled reference front is an empirical approximation and should not be interpreted as a guaranteed true Pareto front.

### Runtime

Runtime measures the elapsed execution time of each optimization algorithm, including its internal convergence tracking.

Plotting and subsequent statistical analysis are excluded.

Runtime comparisons should preferably use a single worker to avoid contention between concurrently executing algorithms.

### Pareto Front Size

Pareto front size measures the number of distinct nondominated objective vectors discovered during an algorithm run.

Larger fronts may indicate improved diversity, but front size alone does not guarantee superior solution quality.

### Exact Hypervolume Ratio

```text
Hypervolume ratio = Algorithm HV / Exact HV
```

A value of 1 indicates that the algorithm has recovered the full exact hypervolume.

### Pareto Recovery Rate

Measures the proportion of exact Pareto objective vectors recovered by an algorithm.

Objective vectors are compared using numerical tolerances.

### Optimality Gaps

The framework measures the difference between the best discovered value and the exact optimum for each objective independently.

```text
Distance gap = Best discovered distance - Exact minimum distance

Risk gap = Best discovered risk - Exact minimum risk
```

Smaller gaps indicate better performance.

---

## Convergence Analysis

The framework records optimization progress at consistent objective evaluation checkpoints.

By default, 51 checkpoints are requested across the evaluation budget, including the first and final evaluations.

The number of checkpoints is configurable:

```bash
python main.py --budget 10000 --checkpoints 101
```

Tracked convergence metrics include:

- Hypervolume.
- IGD+.
- Best discovered distance.
- Best discovered risk.
- Nondominated archive size.

Convergence measurements use cumulative nondominated archives of evaluated solutions.

All algorithms are compared using the same evaluation checkpoints and reference front.

This allows comparisons based on objective evaluations rather than generations or annealing iterations, which are not directly equivalent between algorithms.

The raw convergence data is saved to:

```text
convergence.csv
```

---

## Data Visualization

Every standard experiment generates 18 PNG visualizations.

Exact experiments generate three additional visualizations, for a total of 21.

### Pareto Front Visualizations

| Filename | Description |
|---|---|
| `pareto.png` | Combined algorithm Pareto fronts |
| `pareto_individual.png` | Individual algorithm Pareto plots |

### Performance Visualizations

| Filename | Description |
|---|---|
| `hypervolume.png` | Hypervolume comparison |
| `igd_plus.png` | IGD+ comparison |
| `runtime.png` | Algorithm runtime comparison |
| `front_size.png` | Nondominated archive size comparison |

### Problem Instance Visualizations

| Filename | Description |
|---|---|
| `city_map.png` | City coordinate layout |
| `distance_heatmap.png` | Distance matrix heatmap |
| `risk_heatmap.png` | Risk matrix heatmap |
| `distance_risk_correlation.png` | Distance-risk correlation scatter plot |

### Route Visualizations

| Filename | Description |
|---|---|
| `best_distance_routes.png` | Shortest discovered routes |
| `best_risk_routes.png` | Lowest-risk discovered routes |
| `balanced_routes.png` | Equal-weight normalized compromise routes |

Route visualizations select representative solutions from each algorithm's archived results across runs.

These are coordinate-based visualizations and should not be interpreted as actual road maps.

### Convergence Visualizations

| Filename | Description |
|---|---|
| `hypervolume_convergence.png` | Hypervolume over evaluations |
| `igd_plus_convergence.png` | IGD+ over evaluations |
| `distance_convergence.png` | Best distance over evaluations |
| `risk_convergence.png` | Best risk over evaluations |
| `front_size_convergence.png` | Archive size over evaluations |

### Exact Comparison Visualizations

| Filename | Description |
|---|---|
| `hypervolume_ratio.png` | Exact hypervolume recovery |
| `pareto_recovery.png` | Exact Pareto recovery rate |
| `optimality_gaps.png` | Distance and risk optimality gaps |

Performance charts display individual runs and mean values.

Sample standard deviation is included where multiple runs are available.

Convergence charts display mean progress and standard deviation bands when multiple runs are available.

Visualizations do not replace the underlying numerical data. Raw results remain available in CSV and JSON format.

---

## Multiprocessing

The framework supports parallel execution using Python's `ProcessPoolExecutor`.

Parallel execution distributes independent algorithm runs across available worker processes.

```bash
python main.py --workers 12
```

### Example Larger Experiment

```bash
python main.py --cities 100 --budget 10000 --runs 10 --workers 12
```

The number of workers should be selected based on available CPU resources and memory.

The framework limits the number of workers used by a main experiment to the number of available algorithm jobs.

Parallel execution has been successfully integration-tested on Windows using 12 workers.

### Runtime Considerations

Multiprocessing is useful for:

- Large benchmark suites.
- Multiple independent runs.
- Parameter sensitivity analysis.
- Final research experiments.

However, concurrent processes may compete for CPU and memory resources.

For controlled algorithm runtime comparisons, use:

```bash
python main.py --workers 1
```

The current implementation is CPU-based and does not require GPU acceleration.

---

## Automated Benchmarking

The `benchmark.py` script automates experiments across multiple problem configurations.

### Default Benchmark

```bash
python benchmark.py
```

### Custom Benchmark

```bash
python benchmark.py --cities 10 25 50 --budgets 1000 4000 --risk-models independent positive negative --instances 3 --runs 3 --workers 12 --seed 42
```

Benchmark dimensions include:

- Number of cities.
- Evaluation budget.
- Risk model.
- Independent problem instances.
- Independent algorithm runs.

### Benchmark Arguments

| Argument | Default |
|---|---|
| `--cities` | 10 25 50 |
| `--budgets` | 4000 |
| `--risk-models` | independent positive negative |
| `--instances` | 3 |
| `--runs` | 3 |
| `--workers` | 1 |
| `--seed` | Random |
| `--out` | results |
| `--exact-small` | Disabled |
| `--settings` | None |

### Exact Benchmark Comparisons

```bash
python benchmark.py --cities 6 8 10 --budgets 1000 --instances 3 --runs 3 --exact-small --seed 42
```

The `--exact-small` flag enables exact enumeration for benchmark instances containing no more than 10 cities.

### Custom Algorithm Settings

Benchmark settings can be supplied using a JSON file.

Example `settings.json`:

```json
{
    "population_size": 80,
    "mutation_rate": 0.3,
    "crossover_rate": 1.0,
    "sharing_radius": 0.2,
    "initial_temperature": 0.05,
    "final_temperature": 0.00005,
    "weight_count": 21,
    "restart_probability": 0.05,
    "reversal_probability": 0.5,
    "checkpoints": 51
}
```

Run the benchmark with these settings:

```bash
python benchmark.py --settings settings.json --workers 12 --seed 42
```

These values are illustrative defaults rather than experimentally finalized parameters.

### Benchmark Output

Each benchmark generates:

```text
benchmark/
├── summary.csv
├── suite_config.json
├── n10_independent_i0_b4000/
├── n10_positive_i0_b4000/
├── n10_negative_i0_b4000/
└── ...
```

Each case directory contains the complete numerical and visualization output for that experiment.

The summary file combines performance measurements across all benchmark cases.

---

## Parameter Sensitivity Analysis

The `tune.py` script investigates how algorithm parameters influence optimization performance.

The current implementation uses a one-factor-at-a-time experimental approach.

Each selected parameter is varied while other parameters remain fixed.

Matched problem instances and random seeds are used across the tested values of each parameter to improve comparison consistency.

### Parameter Search Grid

| Parameter | Tested values |
|---|---|
| Population size | 40, 80, 120 |
| Mutation rate | 0.1, 0.3, 0.5 |
| Crossover rate | 0.7, 1.0 |
| Sharing radius | 0.1, 0.2, 0.4 |
| Initial temperature | 0.01, 0.05, 0.1 |
| Restart probability | 0.0, 0.05, 0.15 |
| Weight count | 5, 11, 21 |

Parameters are evaluated only against the algorithms that use them.

### Run Parameter Sensitivity Analysis

```bash
python tune.py --cities 30 --budget 4000 --instances 3 --runs 3 --workers 12 --seed 42
```

### Test Specific Parameters

```bash
python tune.py --parameters population_size mutation_rate --cities 30 --budget 4000 --workers 12 --seed 42
```

### Small Validation Run

```bash
python tune.py --cities 10 --budget 500 --instances 2 --runs 2 --workers 12 --seed 42
```

### Sensitivity Analysis Output

```text
tuning/
├── sensitivity.csv
├── config.json
├── population_size.png
├── mutation_rate.png
├── crossover_rate.png
├── sharing_radius.png
├── initial_temperature.png
├── restart_probability.png
└── weight_count.png
```

The output includes individual hypervolume measurements, runtime measurements, parameter values, and random seeds.

The current tuning system does not automatically select a final configuration or investigate interactions between multiple parameters.

Final parameter selection requires reviewing the experimental results.

---

## Statistical Analysis

The `analyze.py` script performs statistical analysis on completed benchmark results.

### Run Statistical Analysis

```bash
python analyze.py results/seeded/benchmark/summary.csv
```

Experiments are grouped by:

- Number of cities.
- Risk model.
- Objective evaluation budget.

For significance testing, repeated algorithm runs are averaged within each problem instance.

This allows paired comparisons across matched problem instances rather than treating every repeated run as an independent problem.

### Descriptive Statistics

The framework calculates:

- Mean.
- Median.
- Sample standard deviation.
- Number of runs.
- Number of problem instances.

Descriptive statistics are generated for hypervolume, IGD+, runtime, and front size.

### Friedman Test

The Friedman test evaluates whether multiple algorithms demonstrate differences in performance across matched problem instances.

It is applied to hypervolume and IGD+.

### Wilcoxon Signed-Rank Test

Pairwise Wilcoxon signed-rank tests compare algorithm performance across matched problem instances.

### Rank-Biserial Correlation

Rank-biserial correlation provides an effect-size measurement for pairwise comparisons.

The sign reflects the direction of the difference between the first and second algorithms.

Metric direction must be considered when interpreting the effect size.

### Holm Correction

Holm multiple-comparison correction adjusts pairwise p-values to account for multiple statistical tests.

The current implementation applies the correction across all generated pairwise tests in an analysis invocation.

### Algorithm Rankings

Algorithms are ranked using instance-level performance.

- Higher hypervolume is preferred.
- Lower IGD+ is preferred.
- Lower mean rank indicates better relative performance.

### Statistical Analysis Output

```text
analysis/
├── descriptive.csv
├── pairwise.csv
├── rankings.csv
├── friedman.csv
└── *.png
```

The PNG files contain hypervolume and IGD+ comparison box plots for each problem configuration.

Statistical significance should be interpreted alongside effect sizes, sample sizes, descriptive statistics, and practical performance differences.

Pilot experiments are intended to validate the software pipeline and should not be treated as sufficient evidence of algorithm superiority.

---

## Final Research Experiments

The `final_experiments.py` script automates the planned final benchmark and subsequent statistical analysis.

### Pilot Experiment

```bash
python final_experiments.py --pilot --workers 12
```

The pilot experiment uses:

| Setting | Value |
|---|---|
| Cities | 6 |
| Evaluation budget | 80 |
| Risk models | 3 |
| Problem instances per configuration | 2 |
| Runs per algorithm | 2 |
| Algorithms | 5 |

The pilot performs 60 algorithm runs across six benchmark cases.

Exact enumeration is enabled for these small instances.

The pilot is intended to verify that the complete experimental pipeline operates correctly.

### Full Research Experiment

```bash
python final_experiments.py --workers 12
```

The planned full experiment uses:

| Setting | Value |
|---|---|
| Cities | 10, 25, 50, 100 |
| Evaluation budgets | 5,000 and 10,000 |
| Risk models | Independent, positive, negative |
| Instances per configuration | 10 |
| Runs per algorithm | 10 |
| Algorithms | 5 |
| Default suite seed | 2026 |

This produces:

- 24 problem configurations.
- 120 distinct synthetic problem instances reused across evaluation budgets.
- 240 benchmark cases.
- 12,000 individual algorithm runs.
- 90,000,000 heuristic objective evaluations.

Exact enumeration is additionally performed for eligible small instances.

The full experiment may require substantial execution time and storage space.

### Final Experiment With Tuned Parameters

```bash
python final_experiments.py --settings settings.json --workers 12 --seed 2026
```

For controlled runtime measurements, use a single worker.

### Pilot Output Isolation

Pilot experiments are stored separately from full research experiments.

```text
results/
├── pilot/
│   └── seeded/
│       └── benchmark/
└── seeded/
    └── benchmark/
```

This prevents pilot runs from replacing the full research benchmark results.

**The full research experiment has not yet been completed.**

---

## Output Organization

All numerical experiment data is exported using human-readable CSV and JSON files.

Visualizations are exported as PNG images.

### Standard Output Structure

```text
results/
├── seeded/
│   ├── independent/
│   ├── positive/
│   ├── negative/
│   ├── exact_independent/
│   ├── exact_positive/
│   ├── exact_negative/
│   ├── benchmark/
│   └── tuning/
├── unseeded/
│   ├── independent/
│   ├── positive/
│   ├── negative/
│   ├── exact_independent/
│   ├── exact_positive/
│   ├── exact_negative/
│   ├── benchmark/
│   └── tuning/
└── pilot/
    └── seeded/
        └── benchmark/
```

Directories are created only when required.

Providing either `--seed` or `--instance-seed` to the main experiment selects the seeded output category.

Otherwise, the unseeded category is selected.

External dataset experiments use additional dataset-specific directory names.

For example:

```text
results/unseeded/dataset_example_dataset_exact_independent/
```

### Standard Experiment Files

| Filename | Description |
|---|---|
| `config.json` | Resolved experiment configuration |
| `instance_summary.json` | Instance statistics and normalization information |
| `coordinates.csv` | City coordinates |
| `distance_matrix.csv` | Distance objective matrix |
| `risk_matrix.csv` | Risk objective matrix |
| `metrics.csv` | Per-run performance measurements |
| `convergence.csv` | Evaluation-based convergence measurements |
| `weighted_sa_*.csv` | Weighted SA solution archives |
| `random_weight_sa_*.csv` | Random-weight SA solution archives |
| `mosa_*.csv` | MOSA solution archives |
| `nsga_*.csv` | NSGA solution archives |
| `nsga2_*.csv` | NSGA-II solution archives |

Each algorithm run receives its own solution archive CSV file.

Exported routes repeat the starting city at the end to represent the return leg.

### Additional Exact Experiment Files

| Filename | Description |
|---|---|
| `exact_pareto.csv` | True Pareto-optimal objective vectors and representative routes |
| `exact_comparison.csv` | Per-run exact comparison measurements |
| `exact_summary.json` | Exact enumeration statistics |

External dataset experiments also generate `city_ids.csv`.

### Output Replacement Behavior

The main experiment and benchmark scripts retain the most recent successful execution within their corresponding output category.

For example:

```bash
python main.py --cities 30 --seed 42
python main.py --cities 50 --seed 100
```

Both commands write to:

```text
results/seeded/independent/
```

The second successful experiment replaces the first experiment's directory contents.

Different city counts, budgets, and seed values do not automatically create separate directories within the same category.

Main experiments and benchmark suites use temporary staging directories before replacing existing results.

A failed computation should leave the previous successful output intact.

Manually added files inside a replaced experiment directory will also be replaced.

Tuning and statistical analysis write directly to their corresponding output directories. They may overwrite matching filenames without removing unrelated files from previous executions.

To preserve separate experiments, specify different output roots:

```bash
python main.py --cities 30 --out experiment_30
python main.py --cities 50 --out experiment_50
```

Avoid running multiple independent experiment commands simultaneously against the same output destination.

---

## Project Structure

```text
CSE-620-Brittan-Lovett-Final-Project/
│
├── main.py
├── benchmark.py
├── datasets.py
├── tune.py
├── analyze.py
├── final_experiments.py
├── test_main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── example_dataset/
│   └── coordinates.csv
│
├── results/
└── test_results/
```

### File Responsibilities

| File | Responsibility |
|---|---|
| `main.py` | Optimization algorithms, problem generation, evaluation, metrics, convergence, visualization, and experiment execution |
| `benchmark.py` | Automated benchmark suites |
| `datasets.py` | External dataset loading and validation |
| `tune.py` | Parameter sensitivity analysis |
| `analyze.py` | Statistical analysis and comparison plots |
| `final_experiments.py` | Pilot and full research experiment automation |
| `test_main.py` | Automated unit tests |
| `requirements.txt` | Python dependencies |
| `README.md` | Project documentation |
| `.gitignore` | Git exclusion rules |

Generated results, Python caches, virtual environments, and machine-specific VS Code settings should be excluded from version control.

---

## Testing and Validation

### Run All Unit Tests

```bash
python -m unittest -v
```

The current unit test suite contains 10 tests.

| Test | Validation |
|---|---|
| `test_objectives` | Objective evaluation correctness |
| `test_operators` | Genetic operator route validity |
| `test_fronts_archive` | Nondominated sorting and archive correctness |
| `test_crowding` | Crowding-distance calculation |
| `test_metrics` | Hypervolume, IGD+, and recovery metrics |
| `test_exact_against_full_enumeration` | Exact Pareto solver correctness |
| `test_risk_models` | Synthetic risk generation |
| `test_budgets_and_quality` | Evaluation budgets and solution validity |
| `test_sharing_fitness` | NSGA fitness sharing |
| `test_convergence` | Convergence tracking correctness |

### Syntax Validation

```bash
python -m py_compile main.py benchmark.py datasets.py tune.py analyze.py final_experiments.py test_main.py
```

### Integration Test Commands

Standard experiment:

```bash
python main.py --out test_results
```

Exact enumeration:

```bash
python main.py --cities 10 --exact --seed 42 --out test_results
```

Positive risk model:

```bash
python main.py --risk-model positive --budget 1000 --out test_results
```

Negative risk model:

```bash
python main.py --risk-model negative --budget 1000 --out test_results
```

Multiprocessing:

```bash
python main.py --workers 12 --budget 1000 --out test_results
```

External dataset:

```bash
python main.py --dataset example_dataset --exact --budget 500 --out test_results
```

Parameter sensitivity:

```bash
python tune.py --cities 10 --budget 500 --instances 2 --runs 2 --workers 12 --seed 42 --out test_results
```

Complete pilot pipeline:

```bash
python final_experiments.py --pilot --workers 12 --out test_results
```

### Current Validation Results

| Validation | Status |
|---|---|
| Dependency installation | Passed |
| Python syntax validation | Passed |
| Unit tests | 10/10 passed |
| Integration tests | 8/8 passed |
| Windows multiprocessing | Passed |
| External dataset loading | Passed |
| Exact enumeration | Passed |
| Parameter sensitivity analysis | Passed |
| Automated statistical analysis | Passed |
| Complete pilot experiment | Passed |

The latest Windows unit test execution completed all 10 tests in approximately 0.128 seconds.

These results establish initial implementation and execution correctness. They do not establish that any particular optimization algorithm is superior.

---

## Troubleshooting

### SciPy Import Warning in VS Code

If VS Code displays:

```text
Import "scipy.stats" could not be resolved
```

Verify the selected Python interpreter:

```bash
python -c "import sys; print(sys.executable)"
```

Verify that SciPy is available:

```bash
python -c "import scipy.stats; print(scipy.stats.__file__)"
```

Select the matching Python interpreter using the VS Code command palette.

If necessary, configure Pylance to include the installed package directory using `python.analysis.extraPaths`.

Machine-specific paths should not be committed to the repository.

### External Dataset Header Error

If dataset loading produces:

```text
KeyError: 'city_id'
```

Verify that `coordinates.csv` contains a valid CSV header.

For geographic coordinates:

```csv
city_id,latitude,longitude
```

For Cartesian coordinates:

```csv
city_id,x,y
```

Ensure the file does not contain Markdown code fences, additional introductory text, or unexpected header whitespace.

### Git Line Ending Warnings

Windows may display warnings indicating that LF line endings will be replaced by CRLF.

These warnings do not normally prevent Git operations.

### Git Permission Errors

If the repository is located inside a synchronized directory such as OneDrive, filesystem permissions or synchronization activity may interfere with Git operations.

Verify that generated result directories are excluded through `.gitignore`.

If necessary, temporarily pause synchronization and retry the Git operation.

---

## Limitations

The current implementation has several limitations:

- Only two minimization objectives are supported.
- Distance and risk matrices must be symmetric.
- Exact enumeration is limited by factorial search-space growth.
- Synthetic risk values do not represent validated real-world probabilities.
- Geographic distance calculations do not represent actual road-network travel.
- Weighted-sum optimization may miss unsupported Pareto-optimal solutions.
- The random-weight annealer is experimental.
- MOSA and original NSGA are project-specific adaptations.
- Nondominated sorting and fitness sharing may become computationally expensive for large populations.
- Empirical IGD+ reference fronts are not guaranteed to be globally optimal.
- Parallel execution can affect runtime comparisons.
- Parameter sensitivity analysis does not currently measure parameter interactions.
- Statistical conclusions require sufficiently large and representative problem samples.
- Final research parameters have not yet been selected.
- Full-scale research experiments remain incomplete.

---

## Project Status

### Completed

- [x] Mathematical MOTSP formulation.
- [x] Synthetic problem generation.
- [x] Independent, positive, and negative risk models.
- [x] Weighted-Sum Simulated Annealing.
- [x] Random-Weight Simulated Annealing.
- [x] Multi-Objective Simulated Annealing.
- [x] Original NSGA-style implementation.
- [x] NSGA-II implementation.
- [x] Nondominated solution archiving.
- [x] Shared objective evaluation budgets.
- [x] Exact Pareto-front enumeration.
- [x] Hypervolume and IGD+ metrics.
- [x] Exact comparison metrics.
- [x] Human-readable numerical exports.
- [x] Automated visualizations.
- [x] Convergence tracking.
- [x] Configurable algorithm parameters.
- [x] Random seed management.
- [x] Multiprocessing.
- [x] Automated benchmarking.
- [x] External dataset support.
- [x] Parameter sensitivity analysis framework.
- [x] Statistical analysis framework.
- [x] Final experiment automation.
- [x] Unit testing.
- [x] Windows integration testing.
- [x] Complete pilot experiment.

### Remaining

- [ ] Review generated numerical results and visualizations.
- [ ] Improve malformed dataset error reporting.
- [ ] Verify seeded reproducibility across serial and parallel execution.
- [ ] Conduct formal parameter sensitivity experiments.
- [ ] Select final algorithm parameters.
- [ ] Perform final implementation review and cleanup.
- [ ] Execute full research experiments.
- [ ] Conduct final statistical analysis.
- [ ] Interpret experimental findings.
- [ ] Complete the final research report.

---

## Future Work

Potential extensions beyond the current research scope include:

- Additional multi-objective evolutionary algorithms.
- Multi-Objective Particle Swarm Optimization.
- Multi-Objective Ant Colony Optimization.
- Adaptive algorithm parameters.
- Hybrid evolutionary and local-search algorithms.
- Asymmetric traveling salesman problems.
- Additional optimization objectives.
- Road-network-based distance matrices.
- Empirically derived risk datasets.
- Improved nondominated sorting performance.
- GPU acceleration.
- Interactive result exploration.
- Automated multi-parameter tuning.

---

## References

1. Srinivas, N., and Deb, K. (1994). Multiobjective Optimization Using Nondominated Sorting in Genetic Algorithms. *Evolutionary Computation*, 2(3), 221–248.

2. Deb, K., Pratap, A., Agarwal, S., and Meyarivan, T. (2002). A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2), 182–197.

3. Kirkpatrick, S., Gelatt, C. D., and Vecchi, M. P. (1983). Optimization by Simulated Annealing. *Science*, 220(4598), 671–680.

4. Ishibuchi, H., Masuda, H., Tanigaki, Y., and Nojima, Y. (2015). Modified Distance Calculation in Generational Distance and Inverted Generational Distance. *Evolutionary Multi-Criterion Optimization*.

5. Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.

---

## Development Status

The project is currently in the experimental validation and research preparation phase.

All major software components have been implemented and have passed their initial unit and integration tests.

The next phase focuses on parameter selection, reproducibility validation, full-scale experimentation, statistical interpretation, and completion of the academic research report.