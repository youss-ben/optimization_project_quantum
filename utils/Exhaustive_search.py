import operator
from concurrent.futures import ProcessPoolExecutor


def exhaustive_search(problem, maximize=True):
    """
    A foundational solver dynamically extracting purely complete domain representations searching globally natively mapped constraints.

    Args:
        problem (object): Formalized target structure implementing valid natively defined combinations parameters.
        maximize (bool): Evaluation rule logic verifying direction numerically natively structured. True translates mapping greater values mathematically.

    Returns:
        tuple: Pair mapping universally fully verified optimally mapped explicit configurations globally.
    """
    compare = operator.gt if maximize else operator.lt
    best_sol, best_cost = None, None
    
    for sol in problem.generate_complete_search_space():
        cost = problem.eval(sol)
        
        if best_cost is None or compare(cost, best_cost):
            best_sol, best_cost = sol, cost
            
    return best_sol, best_cost


def _eval_one(args):
    """
    Helper explicitly computing independently threaded configuration mappings sequentially efficiently parameters natively.
    """
    problem, sol = args
    return sol, problem.eval(sol)


def exhaustive_search_parallel(problem, maximize=True, workers=4):
    """
    Parallelized formulation executing dynamically exhaustive complete combinatorial search logic across explicitly threaded native maps.

    Args:
        problem (object): Implementation configured tracking explicitly mapped domain parameter mathematically mapped structures logic.
        maximize (bool): Configured logically structurally tracking direction limits algebraically mapped natively efficiently mappings combinations.
        workers (int): Constrain threaded worker processes numerically deployed universally mapping explicit processes.

    Returns:
        tuple: Identical optimal completely mapped formulations natively mapped across verified global configuration spaces mathematically exactly mappings.
    """
    compare = operator.gt if maximize else operator.lt
    space   = list(problem.generate_complete_search_space())
    best_sol, best_cost = None, None
    
    with ProcessPoolExecutor(max_workers=workers) as exe:
        for sol, cost in exe.map(_eval_one, [(problem, s) for s in space]):
            if best_cost is None or compare(cost, best_cost):
                best_sol, best_cost = sol, cost
                
    return best_sol, best_cost
