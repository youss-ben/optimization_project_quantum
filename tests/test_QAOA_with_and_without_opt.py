import unittest
import numpy as np
from qiskit_aer import AerSimulator
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..')))
from solver.quantum_solver.qaoa_solver.qaoa_optimizer import QAOALocalOptimizer
from problem.IsingProblem import IsingProblem

class TestQAOALocalOptimizer(unittest.TestCase):

    def setUp(self):
        """
        Set up the test environment before each test method runs.
        """
        self.simulator = AerSimulator()
        
        # Initialize the optimizer with p=1
        self.opt = QAOALocalOptimizer(
            simulator=self.simulator,
            gamma_bounds=(0, 2 * np.pi),
            beta_bounds=(0, np.pi),
            p=1,
            shots=512, # Slightly fewer shots to keep the test fast
            opt_method='COBYLA'
        )
        
        # Create a small test Ising problem (3 variables to be fast but meaningful)
        problem_str = "1.0*s0 - 1.0*s1 + 1.5*s0*s1 - 0.5*s2 + 1.0*s1*s2"
        self.test_problem = IsingProblem(problem_str)

    def test_run_without_optimization(self):
        """
        Test that run_without_optimization executes correctly.
        """
        test_angles = [0.5, 0.8]
        exp_val, best_sol, used_angles = self.opt.run_without_optimization(
            problem=self.test_problem, 
            p=1, 
            angles=test_angles
        )
        
        self.assertIsInstance(exp_val, float)
        self.assertIsInstance(best_sol, dict)
        self.assertEqual(test_angles, used_angles)

    def test_run_with_optimization(self):
        """
        Test that the SciPy optimizer correctly runs, respects bounds, 
        and returns formatted outputs.
        """
        p_depth = 1
        
        # Execute the full optimization routine
        last_exp_val, best_sol, opt_angles = self.opt.run_with_optimization(
            problem=self.test_problem, 
            p=p_depth
        )
        
        # 1. Check Expectation Value
        self.assertIsInstance(last_exp_val, float, "Optimized expectation value should be a float.")
        
        # 2. Check Best Solution Dictionary
        self.assertIsInstance(best_sol, dict, "Best solution should be a dictionary.")
        self.assertIn('s0', best_sol)
        self.assertIn('s1', best_sol)
        self.assertIn('s2', best_sol)
        
        for spin_value in best_sol.values():
            self.assertIn(spin_value, [1, -1], "Spin values must be strictly 1 or -1.")
            
        # 3. Check Optimized Angles
        self.assertEqual(len(opt_angles), 2 * p_depth, "Should return exactly 2*p angles.")
        
        # Check if SciPy respected the bounds (COBYLA usually does, but minor floating point rounding can happen)
        gamma_opt = opt_angles[0]
        beta_opt = opt_angles[1]
        
        self.assertGreaterEqual(gamma_opt, -0.01, "Gamma dropped below 0 bounds.")
        self.assertLessEqual(gamma_opt, 2 * np.pi + 0.01, "Gamma exceeded 2*pi bounds.")
        
        self.assertGreaterEqual(beta_opt, -0.01, "Beta dropped below 0 bounds.")
        self.assertLessEqual(beta_opt, np.pi + 0.01, "Beta exceeded pi bounds.")

# --- Run the tests ---
if __name__ == '__main__':
    unittest.main(argv=[''], exit=False)