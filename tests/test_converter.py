import unittest
import numpy as np
from problem.KnapsackProblem import KnapsackProblem
from problem.Converter import knapsack_to_qubo
from solver.classical_solver.Exhaustive_search import exhaustive_search

class TestConverter(unittest.TestCase):
    def test_knapsack_to_qubo_conversion(self):
        """
        Verify that the Knapsack to QUBO conversion perfectly preserves 
        the optimal solution using exhaustive search.
        """
        items = [(2, 10), (3, 15), (5, 20), (7, 25)]
        capacity = 10
        knapsack = KnapsackProblem(items, capacity)

        best_ks_sol, best_ks_cost = exhaustive_search(knapsack, maximize=True)

        qubo = knapsack_to_qubo(knapsack)
        best_qubo_sol, best_qubo_cost = exhaustive_search(qubo, maximize=False)

        # Extract the original x_i variables
        n = len(items)
        extracted_sol = {f'x{i}': best_qubo_sol.get(f'x{i}', 0) for i in range(n)}

        # The extracted solution must yield the identical profit on the original knapsack
        self.assertEqual(best_ks_cost, knapsack.eval(extracted_sol))

        # Check expected qubo cost math: -Profit - P * W_max^2
        W_max = int(np.ceil(capacity)) - 1
        penalty = sum(p for w, p in items) + 1.0
        expected_qubo_cost = -best_ks_cost - penalty * (W_max ** 2)
        
        self.assertEqual(best_qubo_cost, expected_qubo_cost)

if __name__ == '__main__':
    unittest.main()
