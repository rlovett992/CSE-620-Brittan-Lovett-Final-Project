# Multi-Objective Traveling Salesman Problem (MOTSP)

## 1. Overview

This project investigates the performance of five optimization algorithms applied to the Multi-Objective Traveling Salesman Problem (MOTSP).

Unlike the traditional Traveling Salesman Problem, this project considers two simultaneous optimization objectives:

- Minimize total travel distance.
- Minimize total travel risk.

The goal is to discover a diverse set of Pareto-optimal solutions representing different trade-offs between distance and risk.

### Implemented Algorithms

| Algorithm | Description |
|---|---|
| Weighted-Sum Simulated Annealing (Weighted SA) | Uses fixed objective weights to explore different trade-offs. |
| Random-Weight Simulated Annealing | Uses randomly changing objective weights during optimization. |
| Multi-Objective Simulated Annealing (MOSA) | Uses Pareto dominance, probabilistic acceptance, and archive-guided exploration. |
| Nondominated Sorting Genetic Algorithm (NSGA) | Uses nondominated sorting and fitness sharing. |
| Nondominated Sorting Genetic Algorithm II (NSGA-II) | Uses elitist selection and crowding distance. |

All five algorithms operate on identical problem instances and receive equal objective evaluation budgets.

The framework supports synthetic and external datasets, exact Pareto-front enumeration, convergence tracking, parameter sensitivity analysis, automated benchmarking, statistical analysis, multiprocessing, and data visualization.

## 2. Setup

### Requirements

- Python 3.10 or newer
- NumPy
- Matplotlib
- SciPy

The project has been successfully tested on Windows using Python 3.14.

### Installation

Clone the repository using GitHub or download the repository directly.

Open a terminal in the project directory and install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

### Verify Installation

Run the included unit tests:

```bash
python -m unittest -v
```

All 10 unit tests should pass.

### Project Files

| File | Purpose |
|---|---|
| `main.py` | Core optimization algorithms and experiment execution |
| `benchmark.py` | Automated benchmark suites |
| `datasets.py` | External dataset loading |
| `tune.py` | Algorithm parameter sensitivity analysis |
| `analyze.py` | Statistical analysis of benchmark results |
| `final_experiments.py` | Automated research experiments |
| `test_main.py` | Unit tests |
| `requirements.txt` | Required Python packages |
| `example_dataset/` | Example external dataset |

## 3. How to Use

### 3.1 Basic Execution

Run a standard experiment:

```bash
python main.py
```

Default experiment settings:

| Setting | Default |
|---|---:|
| Cities | 30 |
| Evaluations per algorithm per run | 4,000 |
| Runs per algorithm | 3 |
| Algorithms | 5 |
| Risk model | Independent |
| Workers | 1 |
| Convergence checkpoints | 51 |
| Output directory | results |

A default experiment performs 15 algorithm runs and 60,000 objective evaluations.

### 3.2 Custom Experiments

Specify the problem size, evaluation budget, and number of runs:

```bash
python main.py --cities 50 --budget 10000 --runs 5
```

Run an experiment using multiprocessing:

```bash
python main.py --cities 50 --budget 10000 --runs 10 --workers 12
```

Display all available arguments:

```bash
python main.py --help
```

### 3.3 General Arguments

| Argument | Default | Description |
|---|---|---|
| `--cities` | 30 | Number of synthetic cities |
| `--budget` | 4000 | Objective evaluations per algorithm per run |
| `--runs` | 3 | Independent runs per algorithm |
| `--seed` | Random | Experiment random seed |
| `--instance-seed` | Derived | Problem generation seed |
| `--risk-model` | independent | Synthetic risk model |
| `--workers` | 1 | Parallel worker processes |
| `--checkpoints` | 51 | Convergence checkpoints |
| `--out` | results | Output directory |
| `--exact` | Disabled | Enable exact Pareto enumeration |
| `--exact-limit` | 10 | Maximum exact enumeration problem size |
| `--dataset` | None | External dataset directory |

### 3.4 Algorithm Parameters

Genetic algorithm parameters:

| Argument | Default |
|---|---:|
| `--population-size` | 80 |
| `--mutation-rate` | 0.3 |
| `--crossover-rate` | 1.0 |
| `--sharing-radius` | 0.2 |
| `--sharing-exponent` | 1.0 |

Simulated annealing parameters:

| Argument | Default |
|---|---:|
| `--initial-temperature` | 0.05 |
| `--final-temperature` | 0.00005 |
| `--weight-count` | 21 |
| `--restart-probability` | 0.05 |
| `--reversal-probability` | 0.5 |

Example:

```bash
python main.py --cities 50 --budget 10000 --population-size 120 --mutation-rate 0.1 --seed 42
```

These parameters can be adjusted to investigate algorithm performance.

### 3.5 Risk Models

Three synthetic risk models are available.

| Model | Description |
|---|---|
| `independent` | Risk is generated independently of distance. |
| `positive` | Longer edges generally have higher risk. |
| `negative` | Shorter edges generally have higher risk. |

Independent risk:

```bash
python main.py --risk-model independent
```

Positive correlation:

```bash
python main.py --risk-model positive
```

Negative correlation:

```bash
python main.py --risk-model negative
```

The negative correlation model generally creates greater conflict between the two optimization objectives.

Risk is an additive edge cost, not a real-world probability.

### 3.6 Random Seeds and Reproducibility

Experiments generate a random seed by default.

To reproduce an experiment:

```bash
python main.py --seed 42
```

To reuse the same problem instance while allowing algorithm runs to vary:

```bash
python main.py --instance-seed 123
```

To control both:

```bash
python main.py --seed 42 --instance-seed 123
```

All resolved seeds are recorded in the output data.

When sharing experiments, use the same seeds, problem settings, algorithm parameters, and implementation version.

### 3.7 Exact Pareto Enumeration

Exact enumeration calculates the true Pareto front for small problem instances.

```bash
python main.py --cities 10 --exact --seed 42
```

The default exact enumeration limit is 10 cities.

For symmetric problems, the number of unique tours is:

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

The limit can be manually increased:

```bash
python main.py --cities 11 --exact --exact-limit 11
```

Exact enumeration becomes computationally expensive as the number of cities increases.

### 3.8 External Datasets

Run an experiment using the included example dataset:

```bash
python main.py --dataset example_dataset
```

Run an exact comparison:

```bash
python main.py --dataset example_dataset --exact --seed 42
```

External datasets use the following directory structure:

```text
example_dataset/
├── coordinates.csv
├── distance_matrix.csv    (optional)
└── risk_matrix.csv        (optional)
```

Geographic coordinate format:

```csv
city_id,latitude,longitude
Louisville,38.25,-85.76
Lexington,38.04,-84.50
Frankfort,38.20,-84.87
Bowling Green,36.97,-86.44
```

Geographic distances are calculated using the Haversine formula in kilometers.

Cartesian coordinate format:

```csv
city_id,x,y
A,0,0
B,10,5
C,20,15
D,5,20
```

Cartesian distances are calculated using Euclidean distance.

Optional custom distance and risk matrices use the following format:

```csv
city_id,A,B,C,D
A,0,10,15,20
B,10,0,20,15
C,15,20,0,10
D,20,15,10,0
```

Matrices must be symmetric, nonnegative, finite, and contain a zero diagonal.

If no custom risk matrix is supplied, the selected synthetic risk model is used.

### 3.9 Automated Benchmarking

The benchmark script runs experiments across multiple problem configurations.

```bash
python benchmark.py
```

Custom benchmark:

```bash
python benchmark.py --cities 10 25 50 --budgets 1000 4000 --risk-models independent positive negative --instances 3 --runs 3 --workers 12 --seed 42
```

| Argument | Default | Description |
|---|---|---|
| `--cities` | 10 25 50 | Problem sizes |
| `--budgets` | 4000 | Evaluation budgets |
| `--risk-models` | All three | Risk models |
| `--instances` | 3 | Problem instances per configuration |
| `--runs` | 3 | Runs per algorithm per instance |
| `--workers` | 1 | Parallel worker processes |
| `--seed` | Random | Benchmark seed |
| `--exact-small` | Disabled | Exact enumeration for small instances |
| `--settings` | None | Custom algorithm settings JSON |
| `--out` | results | Output directory |

Enable exact enumeration for small benchmark instances:

```bash
python benchmark.py --cities 6 8 10 --budgets 1000 --instances 3 --runs 3 --exact-small --seed 42
```

Custom algorithm settings can be supplied through a JSON file.

Example `settings.json`:

```json
{
    "population_size": 80,
    "mutation_rate": 0.3,
    "crossover_rate": 1.0,
    "sharing_radius": 0.2,
    "sharing_exponent": 1.0,
    "initial_temperature": 0.05,
    "final_temperature": 0.00005,
    "weight_count": 21,
    "restart_probability": 0.05,
    "reversal_probability": 0.5,
    "checkpoints": 51
}
```

Run using custom settings:

```bash
python benchmark.py --settings settings.json --workers 12 --seed 42
```

### 3.10 Parameter Sensitivity Analysis

The tuning script evaluates the effect of changing individual algorithm parameters while holding other parameters constant.

```bash
python tune.py --cities 30 --budget 4000 --instances 3 --runs 3 --workers 12 --seed 42
```

Available parameter search values:

| Parameter | Values |
|---|---|
| Population size | 40, 80, 120 |
| Mutation rate | 0.1, 0.3, 0.5 |
| Crossover rate | 0.7, 1.0 |
| Sharing radius | 0.1, 0.2, 0.4 |
| Initial temperature | 0.01, 0.05, 0.1 |
| Restart probability | 0.0, 0.05, 0.15 |
| Weight count | 5, 11, 21 |

Run a smaller tuning experiment:

```bash
python tune.py --cities 10 --budget 500 --instances 2 --runs 2 --workers 12 --seed 42
```

Parameter sensitivity analysis uses matched instances and seeds to improve comparison consistency.

The script does not automatically select optimal parameters. Results must be reviewed before choosing a final configuration.

### 3.11 Statistical Analysis

Analyze a completed benchmark:

```bash
python analyze.py results/seeded/benchmark/summary.csv
```

The analysis script produces:

- Descriptive statistics.
- Algorithm rankings.
- Friedman tests.
- Pairwise Wilcoxon signed-rank tests.
- Rank-biserial effect sizes.
- Holm-adjusted p-values.
- Performance comparison box plots.

Repeated algorithm runs are averaged within each problem instance before paired significance testing.

### 3.12 Final Research Experiments

Run a small pilot experiment to verify the complete experimental pipeline:

```bash
python final_experiments.py --pilot --workers 12
```

Pilot configuration:

| Setting | Value |
|---|---:|
| Cities | 6 |
| Evaluation budget | 80 |
| Risk models | 3 |
| Instances per configuration | 2 |
| Runs per algorithm | 2 |
| Total algorithm runs | 60 |

Run the full research experiment:

```bash
python final_experiments.py --workers 12
```

Full experiment configuration:

| Setting | Value |
|---|---|
| Cities | 10, 25, 50, 100 |
| Evaluation budgets | 5000, 10000 |
| Risk models | All three |
| Instances per configuration | 10 |
| Runs per algorithm | 10 |
| Algorithms | 5 |
| Default seed | 2026 |
| Total benchmark cases | 240 |
| Total algorithm runs | 12,000 |
| Total heuristic evaluations | 90,000,000 |

Run with custom algorithm settings:

```bash
python final_experiments.py --settings settings.json --workers 12 --seed 2026
```

The full experiment may require substantial execution time.

Use multiple workers to reduce total execution time. Use one worker when conducting controlled algorithm runtime comparisons.

## 4. How to Read the Data

### 4.1 Output Organization

Results are exported as CSV, JSON, and PNG files.

The default output directory is organized as follows:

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
│
├── unseeded/
│   ├── independent/
│   ├── positive/
│   ├── negative/
│   ├── exact_independent/
│   ├── exact_positive/
│   ├── exact_negative/
│   ├── benchmark/
│   └── tuning/
│
└── pilot/
    └── seeded/
        └── benchmark/
```

Directories are created only when needed.

External datasets receive additional dataset-specific output directories.

**Important:** Standard experiments and benchmark suites replace previous results within the same output category following successful execution.

For example, these two commands use the same output category:

```bash
python main.py --cities 30 --seed 42
python main.py --cities 50 --seed 100
```

The second experiment replaces the first experiment's output.

To preserve both experiments, use separate output directories:

```bash
python main.py --cities 30 --seed 42 --out experiment_30
python main.py --cities 50 --seed 100 --out experiment_50
```

### 4.2 Experiment Data Files

| File | Contents |
|---|---|
| `config.json` | Experiment settings, algorithm parameters, and seeds |
| `instance_summary.json` | Problem instance statistics and normalization information |
| `coordinates.csv` | City coordinates |
| `distance_matrix.csv` | Distance between every pair of cities |
| `risk_matrix.csv` | Risk between every pair of cities |
| `metrics.csv` | Performance measurements for individual algorithm runs |
| `convergence.csv` | Algorithm performance throughout execution |
| `weighted_sa_*.csv` | Weighted SA solution archives |
| `random_weight_sa_*.csv` | Random-Weight SA solution archives |
| `mosa_*.csv` | MOSA solution archives |
| `nsga_*.csv` | NSGA solution archives |
| `nsga2_*.csv` | NSGA-II solution archives |

The number at the end of an algorithm archive filename identifies the run.

For example:

```text
nsga2_0.csv
nsga2_1.csv
nsga2_2.csv
```

These files contain the nondominated solutions discovered during three independent NSGA-II runs.

Each archived solution includes its objective values and corresponding route.

### 4.3 Exact Experiment Data

Exact experiments generate three additional numerical data files.

| File | Contents |
|---|---|
| `exact_pareto.csv` | True Pareto-optimal objective vectors and representative routes |
| `exact_comparison.csv` | Comparison between heuristic algorithms and the true Pareto front |
| `exact_summary.json` | Exact enumeration statistics |

External dataset experiments also generate `city_ids.csv`, which maps internal city indices to original city identifiers.

### 4.4 Performance Metrics

| Metric | Preferred value | Interpretation |
|---|---|---|
| Hypervolume | Higher | Better combined convergence and objective-space coverage |
| IGD+ | Lower | Closer approximation of the reference Pareto front |
| Runtime | Lower | Faster algorithm execution |
| Front size | Context dependent | Number of distinct nondominated objective vectors |
| Best distance | Lower | Shortest discovered route |
| Best risk | Lower | Lowest-risk discovered route |
| Hypervolume ratio | Closer to 1 | Recovery of the exact Pareto front's hypervolume |
| Pareto recovery | Higher | Greater proportion of exact Pareto objective vectors recovered |
| Distance optimality gap | Closer to 0 | Difference from the exact minimum distance |
| Risk optimality gap | Closer to 0 | Difference from the exact minimum risk |

#### Hypervolume (HV)

Hypervolume measures the amount of objective space dominated by an approximation front relative to a reference point.

Both objectives are normalized using common problem-specific scales.

The normalized reference point is `(1.1, 1.1)`.

Higher hypervolume generally indicates better overall Pareto-front quality.

#### Inverted Generational Distance Plus (IGD+)

IGD+ measures how closely the discovered solutions approximate a reference Pareto front.

Lower values are preferred.

For exact experiments, the reference is the true Pareto front.

For standard experiments, the reference is the pooled nondominated front discovered across all algorithms and runs.

The pooled front is an empirical reference and is not guaranteed to contain every globally optimal solution.

#### Front Size

Front size represents the number of distinct nondominated objective vectors discovered.

A larger front may indicate greater diversity, but does not necessarily indicate better overall performance.

Front size should be interpreted alongside hypervolume and IGD+.

#### Runtime

Runtime measures algorithm execution time.

Runtime measurements from parallel experiments may be affected by competition for CPU resources.

Use single-worker experiments when making formal runtime comparisons.

#### Exact Comparison Metrics

Exact comparison metrics measure performance relative to the true Pareto front.

A hypervolume ratio of 1, full Pareto recovery, and optimality gaps of 0 represent ideal results for their respective measurements.

### 4.5 Pareto Front Graphs

| Graph | Contents |
|---|---|
| `pareto.png` | Combined Pareto fronts from all algorithms |
| `pareto_individual.png` | Separate Pareto-front plots for each algorithm |

Both distance and risk are minimization objectives.

Points closer to the lower-left region generally represent better objective values.

A solution dominates another solution when it is no worse in either objective and strictly better in at least one.

Different sections of a Pareto front represent different trade-offs. An algorithm may perform well in one region without performing well across the entire front.

### 4.6 Performance Graphs

| Graph | Contents |
|---|---|
| `hypervolume.png` | Hypervolume comparison |
| `igd_plus.png` | IGD+ comparison |
| `runtime.png` | Execution time comparison |
| `front_size.png` | Nondominated archive size comparison |

Performance graphs summarize measurements across independent runs.

Means and variability should be considered together. An algorithm with a strong average result but high variability may be less consistent than another algorithm.

### 4.7 Problem Instance Graphs

| Graph | Contents |
|---|---|
| `city_map.png` | Spatial distribution of cities |
| `distance_heatmap.png` | Distance matrix visualization |
| `risk_heatmap.png` | Risk matrix visualization |
| `distance_risk_correlation.png` | Relationship between edge distance and risk |

The correlation graph can be used to verify the behavior of the selected risk model.

Positive correlation indicates that distance and risk generally increase together.

Negative correlation indicates that increasing one objective generally decreases the other.

A correlation near zero indicates little linear relationship.

### 4.8 Route Graphs

| Graph | Contents |
|---|---|
| `best_distance_routes.png` | Shortest discovered routes |
| `best_risk_routes.png` | Lowest-risk discovered routes |
| `balanced_routes.png` | Representative equal-weight normalized compromise routes |

These graphs compare representative routes discovered by each algorithm.

The balanced route is a selected compromise solution, not necessarily a universally optimal route.

Geographic route visualizations represent connections between coordinates rather than actual road-network paths.

### 4.9 Convergence Graphs

| Graph | Contents |
|---|---|
| `hypervolume_convergence.png` | Hypervolume over objective evaluations |
| `igd_plus_convergence.png` | IGD+ over objective evaluations |
| `distance_convergence.png` | Best discovered distance over evaluations |
| `risk_convergence.png` | Best discovered risk over evaluations |
| `front_size_convergence.png` | Archive size over evaluations |

Convergence graphs show how algorithm performance changes throughout execution.

The horizontal axis represents objective evaluations rather than generations or iterations.

This provides a common comparison basis across simulated annealing and genetic algorithms.

Expected general behavior:

- Hypervolume increases or remains constant.
- IGD+ decreases or remains constant.
- Best distance decreases or remains constant.
- Best risk decreases or remains constant.
- Front size may increase or decrease as solutions are added or dominated.

Convergence graphs help identify algorithms that improve quickly, stagnate early, or continue discovering better solutions throughout the evaluation budget.

### 4.10 Exact Comparison Graphs

| Graph | Contents |
|---|---|
| `hypervolume_ratio.png` | Hypervolume relative to the true Pareto front |
| `pareto_recovery.png` | Proportion of exact Pareto objective vectors recovered |
| `optimality_gaps.png` | Differences from exact objective minima |

These graphs are generated only when exact enumeration is enabled.

Standard experiments generate 18 PNG graphs. Exact experiments generate 21.

### 4.11 Benchmark Results

Benchmark output directories contain:

```text
benchmark/
├── summary.csv
├── suite_config.json
├── n10_independent_i0_b4000/
├── n10_positive_i0_b4000/
├── n10_negative_i0_b4000/
└── ...
```

Each case directory contains the complete results for one problem instance and evaluation budget.

Example directory name:

```text
n50_negative_i2_b10000
```

This represents:

| Component | Meaning |
|---|---|
| `n50` | 50 cities |
| `negative` | Negative risk correlation |
| `i2` | Problem instance index 2 |
| `b10000` | Evaluation budget of 10,000 |

`summary.csv` combines performance measurements from all benchmark cases.

`suite_config.json` records the benchmark configuration.

Use `summary.csv` for overall algorithm comparisons and individual case directories for detailed investigation.

### 4.12 Parameter Sensitivity Results

Tuning output includes:

```text
tuning/
├── sensitivity.csv
├── config.json
└── *.png
```

| File | Contents |
|---|---|
| `sensitivity.csv` | Performance measurements for tested parameter values |
| `config.json` | Tuning experiment configuration |
| PNG files | Parameter performance comparisons |

When selecting parameters, consider:

- Mean hypervolume.
- Performance consistency.
- Execution time.
- Performance across different problem instances.

The parameter with the highest individual result is not necessarily the best overall configuration.

### 4.13 Statistical Analysis Results

Statistical analysis generates:

```text
analysis/
├── descriptive.csv
├── pairwise.csv
├── rankings.csv
├── friedman.csv
└── *.png
```

| File | Contents |
|---|---|
| `descriptive.csv` | Summary statistics for algorithm performance |
| `pairwise.csv` | Pairwise significance tests and effect sizes |
| `rankings.csv` | Mean algorithm rankings |
| `friedman.csv` | Overall significance tests across algorithms |
| PNG files | Hypervolume and IGD+ comparison box plots |

#### Descriptive Statistics

Use descriptive statistics to compare average performance, median performance, and variability.

#### Friedman Test

Tests whether performance differs among multiple algorithms across matched problem instances.

A p-value below 0.05 is commonly used as evidence of a statistically significant difference.

A significant Friedman test does not identify which individual algorithms differ.

#### Wilcoxon Signed-Rank Test

Compares two algorithms across matched problem instances.

Use the Holm-adjusted p-value when evaluating pairwise statistical significance.

#### Rank-Biserial Correlation

Measures the magnitude and direction of pairwise differences.

Values range from -1 to 1.

Values farther from zero indicate stronger directional differences.

The sign must be interpreted alongside algorithm ordering and whether the metric is being minimized or maximized.

#### Algorithm Rankings

Lower mean ranks indicate better relative performance.

Hypervolume rankings prefer higher values.

IGD+ rankings prefer lower values.

Statistical significance should be interpreted alongside effect sizes, descriptive statistics, sample sizes, and practical performance differences.

### 4.14 Sharing Results

All generated experiment results are tracked through Git and shared through the GitHub repository. This allows all project members to access numerical data, experiment configurations, statistical analysis, and generated visualizations directly.

When reviewing or comparing individual experiments, the most useful files are:

```text
config.json
instance_summary.json
metrics.csv
convergence.csv
```

For benchmark experiments:

```text
suite_config.json
summary.csv
```

For statistical comparisons:

```text
descriptive.csv
pairwise.csv
rankings.csv
friedman.csv
```

All CSV, JSON, and PNG files are included in the repository to simplify collaboration and ensure both project members have access to the same experimental data.

Before running new experiments, pull the latest repository changes to ensure the source code and existing results are up to date.

**Important:** Running a new experiment within an existing output category replaces the previous results. Use separate output directories when preserving multiple experiments is necessary.

## 5. Sources

### Optimization Algorithms

1. Kirkpatrick, S., Gelatt, C. D., and Vecchi, M. P. (1983). Optimization by Simulated Annealing. *Science*, 220(4598), 671–680.  
   https://doi.org/10.1126/science.220.4598.671

2. Srinivas, N., and Deb, K. (1994). Multiobjective Optimization Using Nondominated Sorting in Genetic Algorithms. *Evolutionary Computation*, 2(3), 221–248.  
   https://doi.org/10.1162/evco.1994.2.3.221

3. Deb, K., Pratap, A., Agarwal, S., and Meyarivan, T. (2002). A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2), 182–197.  
   https://doi.org/10.1109/4235.996017

### Performance Metrics

4. Zitzler, E., and Thiele, L. (1999). Multiobjective Evolutionary Algorithms: A Comparative Case Study and the Strength Pareto Approach. *IEEE Transactions on Evolutionary Computation*, 3(4), 257–271.  
   https://doi.org/10.1109/4235.797969

5. Ishibuchi, H., Masuda, H., Tanigaki, Y., and Nojima, Y. (2015). Modified Distance Calculation in Generational Distance and Inverted Generational Distance. *Evolutionary Multi-Criterion Optimization*, 110–125.  
   https://doi.org/10.1007/978-3-319-15892-1_8

### Statistical Analysis

6. Friedman, M. (1937). The Use of Ranks to Avoid the Assumption of Normality Implicit in the Analysis of Variance. *Journal of the American Statistical Association*, 32(200), 675–701.

7. Wilcoxon, F. (1945). Individual Comparisons by Ranking Methods. *Biometrics Bulletin*, 1(6), 80–83.

8. Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.

### Software Documentation

- Python: https://docs.python.org/3/
- NumPy: https://numpy.org/doc/
- Matplotlib: https://matplotlib.org/stable/
- SciPy: https://docs.scipy.org/doc/scipy/
- Python Multiprocessing: https://docs.python.org/3/library/multiprocessing.html
- Python Concurrent Futures: https://docs.python.org/3/library/concurrent.futures.html

The Random-Weight SA, MOSA, and original NSGA implementations contain project-specific adaptations and should not be interpreted as exact reproductions of published algorithms.