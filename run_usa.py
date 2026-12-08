#!/usr/bin/env python3
"""
Run the CSE 620 MOTSP algorithms on the USA toy dataset.

Input:
    example_dataset/usa.csv

The script creates the external-dataset directory structure expected by
datasets.py, then delegates execution to the repository's existing main.py.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_CSV = ROOT / "example_dataset" / "usa.csv"
GENERATED_DATASET = ROOT / "example_dataset" / "usa_generated"


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km."""
    radius_km = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius_km * math.asin(math.sqrt(a))


def read_cities(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    required = {"city_id", "latitude", "longitude", "risk_score"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must have columns: {', '.join(sorted(required))}")

    cities = []
    seen = set()
    for row in rows:
        name = row["city_id"].strip()
        if not name or name in seen:
            raise ValueError(f"City names must be nonempty and unique: {name!r}")
        seen.add(name)
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        risk = float(row["risk_score"])
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f"Invalid coordinates for {name}")
        if not (0 <= risk <= 100):
            raise ValueError(f"risk_score must be between 0 and 100 for {name}")
        cities.append((name, lat, lon, risk))
    return cities


def write_matrix(path, names, matrix):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["city_id", *names])
        for name, values in zip(names, matrix):
            writer.writerow([name, *[f"{v:.6f}" for v in values]])


def build_dataset(cities, destination, road_factor, n=None, seed=42):
    """
    Build a dataset using n randomly selected cities.

    Args:
        cities: List of (name, latitude, longitude, risk_score) tuples.
        destination: Directory where generated files are saved.
        road_factor: Multiplier applied to Haversine distances.
        n: Number of cities to select. None means use all cities.
        seed: Random seed for reproducible city selection.
    """
    import random

    if n is not None and not 3 <= n <= len(cities):
        raise ValueError(
            f"n must be between 3 and {len(cities)}, got {n}"
        )

    # Select cities reproducibly.
    if n is not None:
        rng = random.Random(seed)
        cities = rng.sample(cities, n)
    else:
        cities = list(cities)

    destination.mkdir(parents=True, exist_ok=True)
    names = [c[0] for c in cities]
    size = len(cities)

    print(f"Generating dataset with {size} cities:")
    print(", ".join(names))

    # Write coordinates.
    with (destination / "coordinates.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["city_id", "latitude", "longitude"])
        for name, lat, lon, _risk in cities:
            writer.writerow([name, lat, lon])

    # Generate distance and risk matrices.
    distances = [[0.0] * size for _ in range(size)]
    risks = [[0.0] * size for _ in range(size)]

    for i in range(size):
        name_i, lat1, lon1, risk1 = cities[i]

        for j in range(i + 1, size):
            name_j, lat2, lon2, risk2 = cities[j]

            # Approximate road distance.
            distance = (
                haversine_km(lat1, lon1, lat2, lon2) * road_factor
            )
            distances[i][j] = distances[j][i] = distance

            # Default edge risk based on endpoint city scores.
            risk = (risk1 + risk2) / 2.0
            risks[i][j] = risks[j][i] = risk

    # If a synthetic edge-risk matrix exists, use its matching subset.
    risk_source = (
        ROOT / "example_dataset" / "usa_cities_edge_risk_matrix.csv"
    )

    if risk_source.exists():
        with risk_source.open(
            newline="", encoding="utf-8-sig"
        ) as f:
            reader = csv.DictReader(f)
            risk_rows = {row["city_id"]: row for row in reader}

        missing = [
            name for name in names
            if name not in risk_rows
        ]
        if missing:
            raise ValueError(
                f"Cities missing from edge-risk matrix: {missing}"
            )

        risks = [
            [
                0.0 if i == j else float(risk_rows[name_i][name_j])
                for j, name_j in enumerate(names)
            ]
            for i, name_i in enumerate(names)
        ]

    write_matrix(
        destination / "distance_matrix.csv", names, distances
    )
    write_matrix(
        destination / "risk_matrix.csv", names, risks
    )

    return cities

def main():
    parser = argparse.ArgumentParser(description="Run MOTSP algorithms on the USA dataset.")
    parser.add_argument("--budget", type=int, default=4000, help="evaluations per algorithm per run")
    parser.add_argument("--runs", type=int, default=3, help="independent runs per algorithm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--road-factor", type=float, default=1.20,
                        help="Haversine-to-road distance multiplier (default: 1.20)")
    parser.add_argument("--out", default="results/usa", help="result output directory")
    args = parser.parse_args()

    if not SOURCE_CSV.exists():
        raise FileNotFoundError(f"Could not find {SOURCE_CSV}")
    if args.budget < 1 or args.runs < 1 or args.workers < 1:
        parser.error("--budget, --runs, and --workers must be positive")
    if args.road_factor <= 0:
        parser.error("--road-factor must be positive")

    cities = read_cities(SOURCE_CSV)

    if len(cities) < 3:
        parser.error("The dataset must contain at least three cities")

    build_dataset(cities, GENERATED_DATASET, args.road_factor, n=20)

    command = [
        sys.executable, str(ROOT / "main.py"),
        "--dataset", str(GENERATED_DATASET.relative_to(ROOT)),
        "--budget", str(args.budget),
        "--runs", str(args.runs),
        "--seed", str(args.seed),
        "--workers", str(args.workers),
        "--out", args.out,
    ]
    print(f"Loaded {len(cities)} cities from {SOURCE_CSV}")
    print(f"Generated matrices in {GENERATED_DATASET}")
    print("Running all five algorithms...")
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
