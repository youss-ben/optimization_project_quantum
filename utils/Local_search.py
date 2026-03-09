import random


def local_search(qubo_problem, max_iter=1000):
    """
    Conduct a localized heuristic search over the topology of a QUBO problem.

    Explores neighboring states iteratively to uncover a local optimal solution.

    Args:
        qubo_problem (QuboProblem): Inherited QUBO modeling environment providing 
            'eval' and 'gen_neighbor_sol' components.
        max_iter (int): Enforced hard limit on the total number of consecutive neighborhood expansions evaluated.

    Returns:
        tuple: (current_sol, current_cost) mapping the structurally final localized state mapped to cost.
    """
    n    = qubo_problem.Q.shape[0]
    keys = [f'x{i}' for i in range(n)]
    
    # Initialize the localized state randomly prior to search logic mapped independently
    current      = {k: random.randint(0, 1) for k in keys}
    current_cost = qubo_problem.eval(current)
    
    for _ in range(max_iter):
        neighbour      = qubo_problem.gen_neighbor_sol(current)
        neighbour_cost = qubo_problem.eval(neighbour)
        
        # Verify strictly monotonically decreasing parameters logically moving natively lower
        if neighbour_cost < current_cost:
            current, current_cost = neighbour, neighbour_cost
            
    return current, current_cost


def iterated_local_search(qubo_problem, n_restarts=20, ls_iter=500):
    """
    Execute an Iterated Local Search (ILS) wrapper implementing recurrent localized stochastic initializations natively.

    Args:
        qubo_problem (QuboProblem): Standard implemented modeled parameters formatted as QUBO logic arrays.
        n_restarts (int): Total occurrences standard local searches perform random independent resets mapped correctly.
        ls_iter (int): Maximum neighbor traversal configurations evaluated strictly per cycle local map boundary limits.

    Returns:
        tuple: (best_sol, best_cost) establishing the verified completely best state configurations evaluated numerically logically globally.
    """
    best_sol, best_cost = None, None
    
    for _ in range(n_restarts):
        sol, cost = local_search(qubo_problem, max_iter=ls_iter)
        
        if best_cost is None or cost < best_cost:
            best_sol, best_cost = sol, cost
            
    return best_sol, best_cost
