
import itertools
import math
import unittest

from unittest.mock import patch

import numpy as np
import main


class ValidationTests(unittest.TestCase):

    def setUp(self):
        self.xy, self.m = main.instance(6, 42)

    # ---------- OBJECTIVE EVALUATION ----------

    def test_objectives(self):
        route = np.arange(6)

        expected = [
            sum(
                matrix[i, (i + 1) % 6]
                for i in route
            )
            for matrix in self.m
        ]

        np.testing.assert_allclose(
            main.evaluate(route, self.m),
            expected
        )

        np.testing.assert_array_equal(
            main.evaluate(route, self.m),
            main.evaluate(route[::-1], self.m)
        )

    # ---------- GENETIC OPERATORS ----------

    def test_operators(self):
        rng = np.random.default_rng(5)

        for _ in range(100):
            a = rng.permutation(6)
            b = rng.permutation(6)

            for route in (
                main.cross(a, b, rng),
                main.mutate(a, rng)
            ):
                np.testing.assert_array_equal(
                    np.sort(route),
                    np.arange(6)
                )

    # ---------- PARETO FRONTS AND ARCHIVES ----------

    def test_fronts_archive(self):
        values = np.array([
            [1, 3],
            [2, 2],
            [3, 1],
            [3, 3],
            [1, 3]
        ])

        self.assertEqual(
            set(main.fronts(values)[0]),
            {0, 1, 2, 4}
        )

        _, result = main.archive(
            np.arange(5),
            values
        )

        np.testing.assert_array_equal(
            result,
            values[:3]
        )

    # ---------- CROWDING DISTANCE ----------

    def test_crowding(self):
        np.testing.assert_array_equal(
            main.crowd(np.array([
                [1, 3],
                [2, 2],
                [3, 1]
            ])),
            [np.inf, 2, np.inf]
        )

    # ---------- PERFORMANCE METRICS ----------

    def test_metrics(self):
        values = np.array([
            [1, 3],
            [2, 2],
            [3, 1]
        ])

        self.assertEqual(
            main.hv(
                values,
                np.array([4, 4])
            ),
            6
        )

        self.assertEqual(
            main.igd_plus(values, values),
            0
        )

        self.assertEqual(
            main.recovery_rate(
                values[:1],
                values
            ),
            1 / 3
        )

    # ---------- EXACT PARETO SOLVER ----------

    def test_exact_against_full_enumeration(self):
        routes, values, count = main.exact_pareto(
            self.m,
            batch_size=7
        )

        all_values = np.unique([
            main.evaluate(
                np.array(p),
                self.m
            )
            for p in itertools.permutations(range(6))
        ], axis=0)

        expected = all_values[
            main.fronts(all_values)[0]
        ]

        np.testing.assert_array_equal(
            values,
            expected
        )

        self.assertEqual(
            count,
            math.factorial(5) // 2
        )

        for route, value in zip(routes, values):
            np.testing.assert_array_equal(
                main.evaluate(route, self.m),
                value
            )

    # ---------- RISK MODELS ----------

    def test_risk_models(self):
        upper = np.triu_indices(50, 1)

        for model in (
            'positive',
            'negative',
            'independent'
        ):
            xy, matrices = main.instance(
                50,
                42,
                model
            )

            np.testing.assert_array_equal(
                matrices,
                matrices.transpose(0, 2, 1)
            )

            self.assertTrue(
                (matrices >= 0).all()
            )

            correlation = np.corrcoef(
                matrices[0][upper],
                matrices[1][upper]
            )[0, 1]

            if model == 'positive':
                self.assertGreater(
                    correlation,
                    0.8
                )

            elif model == 'negative':
                self.assertLess(
                    correlation,
                    -0.8
                )

            else:
                self.assertLess(
                    abs(correlation),
                    0.15
                )

    # ---------- EVALUATION BUDGETS AND QUALITY ----------

    def test_budgets_and_quality(self):
        _, exact, _ = main.exact_pareto(self.m)

        reference = np.array([1000, 10])

        for algorithm in (
            main.mosa,
            main.nsga,
            main.original_nsga,
            main.anneal,
            lambda m, b, r: main.anneal(
                m,
                b,
                r,
                True
            )
        ):
            for budget in (2, 83, 200):

                with patch(
                    'main.evaluate',
                    wraps=main.evaluate
                ) as evaluate:

                    routes, values = algorithm(
                        self.m,
                        budget,
                        np.random.default_rng(42)
                    )

                    self.assertEqual(
                        evaluate.call_count,
                        budget
                    )

                self.assertLessEqual(
                    main.hv(values, reference),
                    main.hv(exact, reference) + 1e-9
                )

                for route, value in zip(
                    routes,
                    values
                ):
                    np.testing.assert_array_equal(
                        np.sort(route),
                        np.arange(6)
                    )

                    np.testing.assert_array_equal(
                        main.evaluate(route, self.m),
                        value
                    )

    # ---------- NSGA FITNESS SHARING ----------

    def test_sharing_fitness(self):
        values = np.array([
            [1, 3],
            [1, 3],
            [3, 1],
            [4, 4]
        ])

        fitness = main.sharing_fitness(values)

        self.assertEqual(
            fitness[0],
            fitness[1]
        )

        self.assertGreater(
            fitness[2],
            fitness[0]
        )

        self.assertGreater(
            fitness[0],
            fitness[3]
        )

        self.assertTrue(
            np.isfinite(
                main.sharing_fitness(
                    np.ones((5, 2))
                )
            ).all()
        )

    # ---------- CONVERGENCE TRACKING ----------

    def test_convergence(self):
        for algorithm in (
            main.nsga,
            main.original_nsga,
            main.anneal,
            main.mosa,
            lambda m, b, r, tracker=None: main.anneal(
                m,
                b,
                r,
                True,
                tracker
            )
        ):
            tracker = main.ConvergenceTracker(
                83,
                12
            )

            routes, values = algorithm(
                self.m,
                83,
                np.random.default_rng(42),
                tracker=tracker
            )

            self.assertEqual(
                tracker.count,
                83
            )

            self.assertEqual(
                len(tracker.snapshots),
                12
            )

            self.assertEqual(
                tracker.snapshots[-1][0],
                83
            )

            np.testing.assert_array_equal(
                tracker.snapshots[-1][1],
                values
            )

            areas = [
                main.hv(
                    v,
                    np.array([1000, 10])
                )
                for _, v in tracker.snapshots
            ]

            self.assertTrue(
                (np.diff(areas) >= -1e-9).all()
            )


if __name__ == '__main__':
    unittest.main()
