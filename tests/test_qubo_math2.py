import sys
import os
import math

# Ensure optimization_project_quantum is in path
sys.path.append(os.path.abspath('.'))

import numpy as np
from problem.KnapsackProblem import KnapsackProblem
from problem.QuboProblem import QuboProblem
from solver.classical_solver.Exhaustive_search import exhaustive_search

def knapsack_to_qubo(knapsack: KnapsackProblem, penalty: float = None) -> QuboProblem:
    weights = [int(np.round(w)) for w, p in knapsack.items]
    profits = [p for w, p in knapsack.items]
    
    # The original KnapsackProblem requires sum(weights) < capacity.
    # We find the maximum integer weight that strictly satisfies this.
    W_max = int(np.ceil(knapsack.capacity)) - 1
    
    # If even the smallest item doesn't fit, it's a trivial problem,
    # but we still proceed mathematically.
    if W_max < 0:
        W_max = 0
        
    n = len(weights)

    if penalty is None:
        penalty = sum(profits) + 1.0

    slack_coeffs = []
    if W_max > 0:
        power = 0
        current_sum = 0
        while current_sum + (1 << power) <= W_max:
            slack_coeffs.append(1 << power)
            current_sum += (1 << power)
            power += 1
        
        remainder = W_max - current_sum
        if remainder > 0:
            slack_coeffs.append(remainder)

    m = len(slack_coeffs)
    total_vars = n + m
    a = np.array(weights + slack_coeffs, dtype=float)
    Q = np.zeros((total_vars, total_vars))

    for i in range(total_vars):
        linear_penalty = penalty * (a[i]**2 - 2 * W_max * a[i])
        
        if i < n:
            Q[i, i] = -profits[i] + linear_penalty
        else:
            Q[i, i] = linear_penalty

        for j in range(i + 1, total_vars):
            Q[i, j] = 2 * penalty * a[i] * a[j]

    return QuboProblem(Q)

# Test instance
items = [(2, 10), (3, 15), (5, 20), (7, 25)]
capacity = 10
knapsack = KnapsackProblem(items, capacity)

best_ks_sol, best_ks_cost = exhaustive_search(knapsack, maximize=True)
qubo = knapsack_to_qubo(knapsack)
best_qubo_sol, best_qubo_cost = exhaustive_search(qubo, maximize=False)

extracted_sol = {f'x{i}': best_qubo_sol[f'x{i}'] for i in range(len(items))}
penalty = sum(p for w, p in items) + 1.0
W_max = int(np.ceil(capacity)) - 1

with open("test_out.txt", "w", encoding="utf-8") as f:
    f.write(f"KS cost: {best_ks_cost}\n")
    f.write(f"QUBO cost: {best_qubo_cost}\n")
    f.write(f"Matched ext: {knapsack.eval(extracted_sol)}\n")
    f.write(f"Expected QUBO: {-best_ks_cost - penalty * W_max**2}\n")
