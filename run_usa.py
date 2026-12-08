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


def build_dataset(cities, destination, road_factor):
    destination.mkdir(parents=True, exist_ok=True)
    names = [c[0] for c in cities]

    with (destination / "coordinates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["city_id", "latitude", "longitude"])
        for name, lat, lon, _risk in cities:
            writer.writerow([name, lat, lon])

    n = len(cities)
    distances = [[0.0] * n for _ in range(n)]
    risks = [[0.0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            _, lat1, lon1, risk1 = cities[i]
            _, lat2, lon2, risk2 = cities[j]

            # Haversine distance multiplied by a detour factor as a rough
            # road-distance proxy. This is NOT a live routing-engine distance.
            d = haversine_km(lat1, lon1, lat2, lon2) * road_factor
            distances[i][j] = distances[j][i] = d

            # Fixed additive edge-risk cost, derived only from the input CSV.
            # The mean makes the edge cost symmetric and reproducible.
            r = (risk1 + risk2) / 2.0
            risks[i][j] = risks[j][i] = r

    write_matrix(destination / "distance_matrix.csv", names, distances)
    write_matrix(destination / "risk_matrix.csv", names, risks)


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

    build_dataset(cities, GENERATED_DATASET, args.road_factor)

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
