import unittest
import numpy as np
from solver.classical_solver.simulated_annealing import (
    simulated_annealing_qubo,
    evaluate_qubo,
    exponential_cooling,
    linear_cooling
)
from problem.QuboProblem import QuboProblem

class TestSimulatedAnnealing(unittest.TestCase):
    def test_evaluate_qubo(self):
        Q = np.array([[1, -2],
                      [0,  1]])
        x = np.array([1, 1])
        # cost = [1, 1] @ [[1, -2], [0, 1]] @ [1, 1]^T 
        # = [1, 1] @ [-1, 1]^T = 0
        self.assertEqual(evaluate_qubo(x, Q), 0)
        
        x = np.array([1, 0])
        # cost = [1, 0] @ [[1, -2], [0, 1]] @ [1, 0]^T = 1
        self.assertEqual(evaluate_qubo(x, Q), 1)

    def test_simulated_annealing_convergence(self):
        # A simple QUBO problem where minimum is known.
        # min x^T Q x
        # Let's use Q = [[-1, 2], [0, -1]]
        # Possible x:
        # x=[0,0] -> cost = 0
        # x=[1,0] -> cost = -1
        # x=[0,1] -> cost = -1
        # x=[1,1] -> cost = -1 + 2 - 1 = 0
        # So x=[1,0] or [0,1] are optimal, cost = -1
        Q = np.array([[-1, 2], [0, -1]])
        qubo_prob = QuboProblem(Q)
        
        best_x, best_cost = simulated_annealing_qubo(
            qubo_prob,
            initial_temp=10.0,
            decreasing_factor=0.9,
            num_fixed_steps=20,
            stopping_threshold=0.1,
            seed=42
        )
        self.assertEqual(best_cost, -1)
        self.assertTrue(np.array_equal(best_x, [1, 0]) or np.array_equal(best_x, [0, 1]))

    def test_simulated_annealing_larger_problem(self):
        # Q matrix designed such that the optimal solution is [1, 1, 1, 1, 1]
        n = 5
        Q = -np.eye(n) # Diagonal is -1
        qubo_prob = QuboProblem(Q)
        
        best_x, best_cost = simulated_annealing_qubo(
            qubo_prob,
            initial_temp=10.0,
            decreasing_factor=0.9,
            num_fixed_steps=50,
            stopping_threshold=0.01,
            seed=42
        )
        self.assertEqual(best_cost, -5)
        self.assertTrue(np.array_equal(best_x, np.ones(n)))
        
    def test_custom_cooling_law(self):
        Q = np.array([[-1, 0], [0, -1]])
        qubo_prob = QuboProblem(Q)
        
        best_x, best_cost = simulated_annealing_qubo(
            qubo_prob,
            initial_temp=10.0,
            decreasing_factor=0.5,
            num_fixed_steps=10,
            stopping_threshold=0.1,
            cooling_law=linear_cooling,
            seed=42
        )
        self.assertEqual(best_cost, -2)
        self.assertTrue(np.array_equal(best_x, [1, 1]))

if __name__ == '__main__':
    unittest.main()
