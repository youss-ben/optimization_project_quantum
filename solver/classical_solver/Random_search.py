import random, operator

def get_random_state(problem):
    # Grab the first element from the search space to infer its structure
    iterator = problem.generate_complete_search_space()
    try:
        first_state = next(iterator)
    except StopIteration:
        return None

    if isinstance(first_state, dict):
        # If it contains -1, it's likely a spin system (Ising/MaxCut) otherwise binary (QUBO/Knapsack)
        is_spin = any(v == -1 for v in first_state.values())
        domain = [-1, 1] if is_spin else [0, 1]
        return {k: random.choice(domain) for k in first_state.keys()}
    elif isinstance(first_state, list):
        # TSP case: keep the anchor node, shuffle the rest
        rest = first_state[1:]
        random.shuffle(rest)
        return [first_state[0]] + rest
    else:
        # Fallback if unknown type
        return first_state

def random_search(problem, n_iter=1000, maximize=True):
    """
    Perform a purely random search optimization dynamically over the state space.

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
    best_sol, best_cost = None, None
    
    for _ in range(n_iter):
        sol  = get_random_state(problem)
        cost = problem.eval(sol)
        
        # Continuously track and update the best dynamically found cost
        if best_cost is None or compare(cost, best_cost):
            best_sol, best_cost = sol, cost
            
    return best_sol, best_cost
