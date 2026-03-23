import math
import unittest
from problem.KnapsackProblem import KnapsackProblem
from solver.classical_solver.branch_and_bound import BranchAndBound

class TestBranchAndBound(unittest.TestCase):
    def test_branch_and_bound_small_instances(self):
        """
        Test the Branch and Bound algorithm on small randomly generated Knapsack instances
        by comparing its optimal profit against an exhaustive search over the entire domain.
        """
        num_instances = 5
        n = 10
        
        for seed in range(num_instances):
            problem = KnapsackProblem.generate_random_instance(
                n=n, 
                weight_range=(10, 50), 
                profit_range=(10, 100), 
                correlation="uncorrelated", 
                capacity_ratio=0.5,
                seed=seed
            )
            
            best_profit_exhaustive = float('-inf')
            for selection in problem.generate_complete_search_space():
                profit = problem.eval(selection)
                if profit > best_profit_exhaustive:
                    best_profit_exhaustive = profit
            
            if best_profit_exhaustive == float('-inf'):
                best_profit_exhaustive = 0.0
                
            solver = BranchAndBound(problem)
            best_profit_bb, best_selection_bb = solver.solve()
            
            self.assertTrue(problem.is_feasible(best_selection_bb), f"B&B solution is not feasible for seed {seed}")
            
            eval_profit = problem.eval(best_selection_bb)
            self.assertEqual(eval_profit, best_profit_bb, f"B&B claimed profit {best_profit_bb} differs from evaluated profit {eval_profit}")
            
            self.assertTrue(math.isclose(best_profit_bb, best_profit_exhaustive), f"B&B failed to find optimal on seed {seed}. Expected {best_profit_exhaustive}, got {best_profit_bb}")
