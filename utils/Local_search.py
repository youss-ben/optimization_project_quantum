import random


def local_search(qubo_problem, max_iter=1000):
    n    = qubo_problem.Q.shape[0]
    keys = [f'x{i}' for i in range(n)]
    current      = {k: random.randint(0, 1) for k in keys}
    current_cost = qubo_problem.eval(current)
    for _ in range(max_iter):
        neighbour      = qubo_problem.gen_neighbor_sol(current)
        neighbour_cost = qubo_problem.eval(neighbour)
        if neighbour_cost < current_cost:
            current, current_cost = neighbour, neighbour_cost
    return current, current_cost


def iterated_local_search(qubo_problem, n_restarts=20, ls_iter=500):
    best_sol, best_cost = None, None
    for _ in range(n_restarts):
        sol, cost = local_search(qubo_problem, max_iter=ls_iter)
        if best_cost is None or cost < best_cost:
            best_sol, best_cost = sol, cost
    return best_sol, best_cost
