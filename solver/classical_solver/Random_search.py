import random, operator


def random_search(problem, n_iter=1000, maximize=True):
    """
    Perform a purely random search optimization over the entire discrete state space.

    Args:
        problem (object): The target problem instance containing 'generate_complete_search_space()' 
            and 'eval(solution)' methods.
        n_iter (int): The number of independent random samples to evaluate.
        maximize (bool): Determines the optimization direction. Maximize if True, minimize if False.

    Returns:
        tuple: A pair containing:
            - best_sol (dict or list): The optimal state configuration found.
            - best_cost (float): The objective cost evaluated at the optimal configuration.
    """
    compare = operator.gt if maximize else operator.lt
    space   = list(problem.generate_complete_search_space())
    best_sol, best_cost = None, None
    
    for _ in range(n_iter):
        sol  = random.choice(space)
        cost = problem.eval(sol)
        
        # Continuously track and update the best dynamically found cost
        if best_cost is None or compare(cost, best_cost):
            best_sol, best_cost = sol, cost
            
    return best_sol, best_cost
