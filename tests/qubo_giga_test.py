import sys
import os
import matplotlib.pyplot as plt
import numpy as np

# Adjust the path to import from the root level
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from problem.QuboProblem import QuboProblem
from solver.classical_solver.Exhaustive_search import exhaustive_search_parallel
from solver.classical_solver.Random_search import random_search
from solver.classical_solver.Local_search import local_search, iterated_local_search
from solver.classical_solver.simulated_annealing import simulated_annealing
from solver.classical_solver.branch_and_bound import BranchAndBoundQUBO

def main():
    print("==================================================")
    print("      GIGA TEST: ALL SOLVERS ON QUBO INSTANCE     ")
    print("==================================================\n")

    # 1. Create a random QUBO instance (small enough for exhaustive search)
    n_vars = 10
    seed = 42
    print(f"Generating Random QUBO Instance (N={n_vars}, Seed={seed})...")
    qubo = QuboProblem.generate_random_instance(n=n_vars, density=0.5, weight_range=(-10, 10), seed=seed)
    print("QUBO Generation Complete.\n")

    results = {}
    
    # We are minimizing the cost. For solvers that require a 'maximize' flag, set it to False.
    
    # 2. Exhaustive Search
    print("Running Exhaustive Search (Ground Truth) ...")
    # maximize=False to find the minimum cost
    best_sol_ex, best_cost_ex = exhaustive_search_parallel(qubo, maximize=False, workers=4)
    print(f"  Best Cost: {best_cost_ex}")
    print(f"  Solution:  {best_sol_ex}\n")
    results['Exhaustive (Exact)'] = best_cost_ex

    # 3. Branch and Bound (QUBO)
    print("Running Branch and Bound (QUBO) ...")
    bb_solver = BranchAndBoundQUBO(qubo)
    best_sol_bb, best_cost_bb = bb_solver.solve(maximize=False)
    print(f"  Best Cost: {best_cost_bb}")
    print(f"  Solution:  {best_sol_bb}\n")
    results['Branch & Bound'] = best_cost_bb

    # 4. Random Search
    print("Running Random Search (n_iter=500) ...")
    best_sol_rs, best_cost_rs = random_search(qubo, n_iter=500, maximize=False)
    print(f"  Best Cost: {best_cost_rs}")
    print(f"  Solution:  {best_sol_rs}\n")
    results['Random'] = best_cost_rs

    # 5. Local Search
    print("Running Local Search (max_iter=100) ...")
    best_sol_ls, best_cost_ls = local_search(qubo, max_iter=100)
    print(f"  Best Cost: {best_cost_ls}")
    print(f"  Solution:  {best_sol_ls}\n")
    results['Local'] = best_cost_ls

    # 6. Iterated Local Search
    print("Running Iterated Local Search (n_restarts=10, ls_iter=50) ...")
    best_sol_ils, best_cost_ils = iterated_local_search(qubo, n_restarts=10, ls_iter=50)
    print(f"  Best Cost: {best_cost_ils}")
    print(f"  Solution:  {best_sol_ils}\n")
    results['Iterated Local'] = best_cost_ils

    # 7. Simulated Annealing
    print("Running Simulated Annealing ...")
    # For SA QUBO, it returns the array of [0,1]. We convert it to a dict to match the others.
    best_sol_sa_arr, best_cost_sa = simulated_annealing(qubo, initial_temp=100, stopping_threshold=0.1, seed=seed)
    best_sol_sa = {f'x{i}': int(best_sol_sa_arr[i]) for i in range(len(best_sol_sa_arr))}
    print(f"  Best Cost: {best_cost_sa}")
    print(f"  Solution:  {best_sol_sa}\n")
    results['Simulated Annealing'] = best_cost_sa

    print("==================================================")
    print("                 TESTING COMPLETE                 ")
    print("==================================================\n")

    # 8. Plotting the results
    solver_names = list(results.keys())
    costs = list(results.values())

    plt.figure(figsize=(10, 6))
    
    # Highlight the exact solution from Exhaustive Search in green, others in blue
    colors = ['#2ca02c' if name in ['Exhaustive (Exact)', 'Branch & Bound'] else '#1f77b4' for name in solver_names]
    
    bars = plt.bar(solver_names, costs, color=colors, edgecolor='black')
    
    # Optional: Draw a horizontal line matching the exact minimum to visually see how close heuristic algorithms got
    plt.axhline(y=best_cost_ex, color='r', linestyle='--', label=f'True Minimum ({best_cost_ex})')

    plt.ylabel('Evaluated Minimum Cost', fontsize=12)
    plt.title(f'Performance of Classical Solvers on a QUBO Instance (N={n_vars})', fontsize=14)
    plt.xticks(rotation=15)
    plt.legend()
    
    # Add scalar text over the bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.1f}', ha='center', va='bottom' if yval > 0 else 'top', fontsize=10)

    # Make the 0 axis visible
    plt.axhline(0, color='black', linewidth=1.2)

    plt.tight_layout()
    # Save the figure locally
    plot_path = os.path.join(os.path.dirname(__file__), 'giga_test_results.png')
    plt.savefig(plot_path)
    print(f"Algorithm comparison plot saved successfully to: {plot_path}")
    plt.show()

if __name__ == "__main__":
    main()
