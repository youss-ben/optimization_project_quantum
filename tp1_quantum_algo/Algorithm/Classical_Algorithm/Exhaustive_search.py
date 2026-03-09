import operator
from concurrent.futures import ProcessPoolExecutor


def exhaustive_search(problem, maximize=True):
    compare = operator.gt if maximize else operator.lt
    best_sol, best_cost = None, None
    for sol in problem.generate_complete_search_space():
        cost = problem.eval(sol)
        if best_cost is None or compare(cost, best_cost):
            best_sol, best_cost = sol, cost
    return best_sol, best_cost


def _eval_one(args):
    problem, sol = args
    return sol, problem.eval(sol)


def exhaustive_search_parallel(problem, maximize=True, workers=4):
    compare = operator.gt if maximize else operator.lt
    space   = list(problem.generate_complete_search_space())
    best_sol, best_cost = None, None
    with ProcessPoolExecutor(max_workers=workers) as exe:
        for sol, cost in exe.map(_eval_one, [(problem, s) for s in space]):
            if best_cost is None or compare(cost, best_cost):
                best_sol, best_cost = sol, cost
    return best_sol, best_cost
