import random, operator


def random_search(problem, n_iter=1000, maximize=True):
    compare = operator.gt if maximize else operator.lt
    space   = list(problem.generate_complete_search_space())
    best_sol, best_cost = None, None
    for _ in range(n_iter):
        sol  = random.choice(space)
        cost = problem.eval(sol)
        if best_cost is None or compare(cost, best_cost):
            best_sol, best_cost = sol, cost
    return best_sol, best_cost
