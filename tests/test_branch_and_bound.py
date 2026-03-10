import pytest
from problem.KnapsackProblem import KnapsackProblem
from solver.classical_solver.branch_and_bound import BranchAndBound

def test_branch_and_bound_small_instances():
    """
    Test the Branch and Bound algorithm on small randomly generated Knapsack instances
    by comparing its optimal profit against an exhaustive search over the entire domain.
    """
    # We test on a few random instances of size 10, which are small enough 
    # to be exhaustively searched in a fraction of a second (2^10 = 1024 states).
    num_instances = 5
    n = 10
    
    for seed in range(num_instances):
        # Generate random knapsack problems
        problem = KnapsackProblem.generate_random_instance(
            n=n, 
            weight_range=(10, 50), 
            profit_range=(10, 100), 
            correlation="uncorrelated", 
            capacity_ratio=0.5,
            seed=seed
        )
        
        # --- 1. Solve using Exhaustive Search (Brute Force) ---
        best_profit_exhaustive = float('-inf')
        for selection in problem.generate_complete_search_space():
            profit = problem.eval(selection)
            if profit > best_profit_exhaustive:
                best_profit_exhaustive = profit
        
        # If no items can fit, exhaustive search remains -inf
        if best_profit_exhaustive == float('-inf'):
            best_profit_exhaustive = 0.0
            
        # --- 2. Solve using Branch and Bound ---
        solver = BranchAndBound(problem)
        best_profit_bb, best_selection_bb = solver.solve()
        
        # --- 3. Verify Constraints and Optimality ---
        
        # Check 1: The proposed solution must be feasible
        assert problem.is_feasible(best_selection_bb), \
            f"B&B solution is not feasible for seed {seed}"
        
        # Check 2: The claimed optimal value matched the actual evaluated value 
        # computed directly by the KnapsackProblem environment
        eval_profit = problem.eval(best_selection_bb)
        assert eval_profit == best_profit_bb, \
            f"B&B claimed profit {best_profit_bb} differs from evaluated profit {eval_profit}"
        
        # Check 3: The Branch & Bound solution matched the known optimal value from a brute force
        assert pytest.approx(best_profit_bb) == best_profit_exhaustive, \
            f"B&B failed to find optimal on seed {seed}. Expected {best_profit_exhaustive}, got {best_profit_bb}"
