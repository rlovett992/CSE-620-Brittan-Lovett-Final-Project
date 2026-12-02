
"""Import symmetric TSP instances from readable CSV files."""

import csv
from pathlib import Path
import numpy as np


def load_dataset(folder, seed, risk_model):
    folder = Path(folder)

    with (folder / 'coordinates.csv').open(
        newline='',
        encoding='utf-8-sig'
    ) as f:
        rows = list(csv.DictReader(f))

    ids = [r['city_id'] for r in rows]

    if len(ids) < 3 or len(set(ids)) != len(ids):
        raise ValueError(
            'Require at least three unique city IDs'
        )

    geographic = (
        'latitude' in rows[0]
        and 'longitude' in rows[0]
    )

    xy = np.array([
        [float(r['longitude']), float(r['latitude'])]
        if geographic
        else [float(r['x']), float(r['y'])]
        for r in rows
    ])

    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite coordinates')

    if geographic:
        if (
            np.any(abs(xy[:, 0]) > 180)
            or np.any(abs(xy[:, 1]) > 90)
        ):
            raise ValueError(
                'Invalid longitude or latitude'
            )

        lon, lat = np.radians(xy).T

        a = (
            np.sin((lat[:, None] - lat) / 2) ** 2
            + np.cos(lat[:, None])
            * np.cos(lat)
            * np.sin((lon[:, None] - lon) / 2) ** 2
        )

        distance = (
            6371.0088
            * 2
            * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        )

    else:
        distance = np.linalg.norm(
            xy[:, None] - xy,
            axis=2
        )

    def matrix(name, fallback):
        path = folder / f'{name}_matrix.csv'

        if not path.exists():
            return fallback

        with path.open(
            newline='',
            encoding='utf-8-sig'
        ) as f:
            reader = csv.DictReader(f)

            if set(reader.fieldnames or []) != {
                'city_id',
                *ids
            }:
                raise ValueError(
                    f'Invalid {name} columns'
                )

            data = list(reader)

        if (
            len(data) != len(ids)
            or {r['city_id'] for r in data} != set(ids)
        ):
            raise ValueError(
                f'Invalid {name} rows'
            )

        by_id = {
            r['city_id']: r
            for r in data
        }

        m = np.array([
            [
                float(by_id[i][j])
                for j in ids
            ]
            for i in ids
        ])

        if (
            not np.isfinite(m).all()
            or (m < 0).any()
            or not np.allclose(m, m.T)
            or not np.allclose(m.diagonal(), 0)
        ):
            raise ValueError(
                f'{name} must be finite, nonnegative, '
                'symmetric, zero diagonal'
            )

        m = (m + m.T) / 2
        np.fill_diagonal(m, 0)

        return m

    distance = matrix('distance', distance)

    rng = np.random.default_rng(seed)

    risk = rng.random(distance.shape)
    risk = (risk + risk.T) / 2

    if risk_model != 'independent':
        signal = (
            distance / max(distance.max(), 1e-12)
        )

        risk = (
            .8 * (
                signal
                if risk_model == 'positive'
                else 1 - signal
            )
            + .2 * risk
        )

    np.fill_diagonal(risk, 0)

    return xy, np.stack([
        distance,
        matrix('risk', risk)
    ]), ids
