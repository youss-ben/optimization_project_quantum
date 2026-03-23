import random, operator

def get_random_state(problem):
    # Backward compatibility: infer structure and return one random state.
    # Note: Highly inefficient if called in a loop for large N.
    iterator = problem.generate_complete_search_space()
    try:
        first_state = next(iterator)
    except StopIteration:
        return None

    if isinstance(first_state, dict):
        is_spin = any(v == -1 for v in first_state.values())
        domain = [-1, 1] if is_spin else [0, 1]
        return {k: random.choice(domain) for k in first_state.keys()}
    elif isinstance(first_state, list):
        rest = first_state[1:]
        random.shuffle(rest)
        return [first_state[0]] + rest
    else:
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
    
    # Infer structure ONCE to avoid generating the exponential O(2^N) iterator n_iter times!
    iterator = problem.generate_complete_search_space()
    try:
        first_state = next(iterator)
    except StopIteration:
        return None, None

    is_dict = isinstance(first_state, dict)
    is_list = isinstance(first_state, list)
    
    if is_dict:
        is_spin = any(v == -1 for v in first_state.values())
        domain = [-1, 1] if is_spin else [0, 1]
        keys = list(first_state.keys())
    elif is_list:
        anchor = first_state[0]
        rest_nodes = first_state[1:]
    
    for _ in range(n_iter):
        if is_dict:
            sol = {k: random.choice(domain) for k in keys}
        elif is_list:
            rest = list(rest_nodes)
            random.shuffle(rest)
            sol = [anchor] + rest
        else:
            sol = first_state
            
        cost = problem.eval(sol)
        
        # Continuously track and update the best dynamically found cost
        if best_cost is None or compare(cost, best_cost):
            best_sol, best_cost = sol, cost
            
    return best_sol, best_cost
