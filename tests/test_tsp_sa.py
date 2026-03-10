import numpy as np
import unittest
from problem.TspProblem import TspProblem
from solver.classical_solver.simulated_annealing import simulated_annealing

class TestTSPSimulatedAnnealing(unittest.TestCase):
    def test_tsp_simulated_annealing(self):
        # A simple 4-city TSP problem where a square configuration is optimal
        # Cities in a 1x1 square
        # Distance matrix:
        D = np.array([
            [0, 1, 1, np.sqrt(2)],
            [1, 0, np.sqrt(2), 1],
            [1, np.sqrt(2), 0, 1],
            [np.sqrt(2), 1, 1, 0]
        ])
        problem = TspProblem(D)
        
        # Test simulated_annealing with TSP
        best_x, best_cost = simulated_annealing(problem, seed=42)
        
        # Optimal tour is 0 -> 1 -> 3 -> 2 -> 0 or similar with cost 4
        # Just check if we get cost 4.0
        self.assertAlmostEqual(best_cost, 4.0)

if __name__ == '__main__':
    unittest.main()
