import numpy as np
from typing import Callable, Tuple, Any

def evaluate_qubo(x: np.ndarray, Q: np.ndarray) -> float:
    """Evaluates the QUBO objective function x^T Q x."""
    return float(x.T @ Q @ x)

def exponential_cooling(temperature: float, decreasing_factor: float) -> float:
    """Exponential cooling law."""
    return temperature * decreasing_factor

def linear_cooling(temperature: float, decreasing_factor: float) -> float:
    """Linear cooling law."""
    return temperature - decreasing_factor

def simulated_annealing_qubo(
    qubo: 'QuboProblem',
    initial_temp: float = 1000.0,
    decreasing_factor: float = 0.99,
    num_fixed_steps: int = 100,
    stopping_threshold: float = 0.01,
    cooling_law: Callable[[float, float], float] = exponential_cooling,
    seed: int = None
) -> Tuple[np.ndarray, float]:
    """
    Solves the QUBO problem using Simulated Annealing.
    
    Args:
        qubo: QuboProblem instance.
        initial_temp: Starting temperature for the annealing process.
        decreasing_factor: Parameter for the cooling law (e.g., cooling rate).
        num_fixed_steps: Number of iterations at a fixed temperature.
        stopping_threshold: Temperature at which to stop the algorithm.
        cooling_law: Function to update the temperature.
        seed: Random seed for reproducibility.
        
    Returns:
        best_x: Best binary vector found.
        best_cost: Cost of the best binary vector.
    """
    if seed is not None:
        np.random.seed(seed)
        
    Q = qubo.Q
    n = Q.shape[0]
    
    # Precompute Q + Q.T for efficient delta calculation
    # Instead of O(N^2) evaluation at each step, we evaluate cost difference in O(1)
    S = Q + Q.T
    
    # Initialize a random binary solution
    current_x = np.random.randint(2, size=n)
    
    # We use the QUBO problem's evaluate method to ensure consistency
    # The evaluation method expects a dictionary mapping 'x0', 'x1', etc. to 0/1.
    def get_sol_dict(x):
        return {f'x{i}': int(x[i]) for i in range(len(x))}
        
    current_cost = qubo.eval(get_sol_dict(current_x))
    
    # Maintain Sx = S @ current_x for O(1) cost difference calculation
    Sx = S @ current_x
    
    best_x = current_x.copy()
    best_cost = current_cost
    
    temperature = initial_temp
    
    while temperature > stopping_threshold:
        for _ in range(num_fixed_steps):
            flip_idx = np.random.randint(n)
            
            # --- OLD, O(N^2) TECHNIQUE (Commented out) ---
            #
            # neighbor_x = current_x.copy()
            # neighbor_x[flip_idx] = 1 - neighbor_x[flip_idx]
            # neighbor_cost = qubo.eval(get_sol_dict(neighbor_x))
            # delta_cost = neighbor_cost - current_cost
            #
            # The above method evaluates the entire objective function x^T Q x
            # for every neighbor, resulting in O(N^2) time complexity per iteration.
            # ---------------------------------------------
            
            # --- NEW, O(1) EXPEDITED EVALUATION ---
            # delta_x is +1 if current_x[flip_idx] is 0, -1 if it is 1
            delta_x = 1 - 2 * current_x[flip_idx]
            
            # We exploit the fact that f(x) = x^T Q x. When flipping bit `i`,
            # the change in cost simplifies to: (1 - 2x_i) * (S_i^T x) + Q_{ii}
            delta_cost = delta_x * Sx[flip_idx] + Q[flip_idx, flip_idx]
            
            # Accept if better, or with probability exp(-delta_cost / T)
            # We only evaluate exp() if delta_cost >= 0, preventing overflow errors
            if delta_cost < 0 or np.random.rand() < np.exp(-delta_cost / temperature):
                current_x[flip_idx] = 1 - current_x[flip_idx]
                current_cost += delta_cost
                # Update Sx in O(N) only when a move is accepted
                Sx += delta_x * S[:, flip_idx]
                    
            # Update best solution found so far
            if current_cost < best_cost:
                best_x = current_x.copy()
                best_cost = current_cost
                
        # Cool down the temperature
        temperature = cooling_law(temperature, decreasing_factor)
        
    return best_x, best_cost

def simulated_annealing_tsp(
    tsp: 'TspProblem',
    initial_temp: float = 1000.0,
    decreasing_factor: float = 0.99,
    num_fixed_steps: int = 100,
    stopping_threshold: float = 0.01,
    cooling_law: Callable[[float, float], float] = exponential_cooling,
    seed: int = None
) -> Tuple[list, float]:
    """
    Solves the TSP problem using Simulated Annealing.
    
    Args:
        tsp: TspProblem instance.
        initial_temp: Starting temperature for the annealing process.
        decreasing_factor: Parameter for the cooling law (e.g., cooling rate).
        num_fixed_steps: Number of iterations at a fixed temperature.
        stopping_threshold: Temperature at which to stop the algorithm.
        cooling_law: Function to update the temperature.
        seed: Random seed for reproducibility.
        
    Returns:
        best_x: Best tour found (list of city indices).
        best_cost: Cost of the best tour.
    """
    if seed is not None:
        np.random.seed(seed)
        
    n = tsp.n
    
    if n <= 1:
        return [0], tsp.eval([0] if n == 1 else [])
        
    # Initialize a random tour starting with city 0
    cities = list(range(1, n))
    np.random.shuffle(cities)
    current_x = [0] + cities
    current_cost = tsp.eval(current_x)
    
    best_x = current_x.copy()
    best_cost = current_cost
    
    temperature = initial_temp
    
    while temperature > stopping_threshold:
        for _ in range(num_fixed_steps):
            if n <= 3:
                if n == 3:
                    i, j = 1, 2
                else:
                    break
            else:
                # Pick two distinct indices to swap (excluding 0)
                i, j = np.random.choice(range(1, n), size=2, replace=False)
                
            neighbor_x = current_x.copy()
            # Swap two cities
            neighbor_x[i], neighbor_x[j] = neighbor_x[j], neighbor_x[i]
            
            neighbor_cost = tsp.eval(neighbor_x)
            delta_cost = neighbor_cost - current_cost
            
            # Accept if better, or with probability exp(-delta_cost / T)
            if delta_cost < 0 or np.random.rand() < np.exp(-delta_cost / temperature):
                current_x = neighbor_x
                current_cost = neighbor_cost
                
            # Update best solution found so far
            if current_cost < best_cost:
                best_x = current_x.copy()
                best_cost = current_cost
                
        # Cool down the temperature
        temperature = cooling_law(temperature, decreasing_factor)
        
    return best_x, best_cost

def simulated_annealing(
    problem,
    initial_temp: float = 1000.0,
    decreasing_factor: float = 0.99,
    num_fixed_steps: int = 100,
    stopping_threshold: float = 0.01,
    cooling_law: Callable[[float, float], float] = exponential_cooling,
    seed: int = None
) -> Tuple[Any, float]:
    """
    Solves an optimization problem (QUBO or TSP) using Simulated Annealing.
    Dynamically routes to the appropriate specific implementation based on problem type.
    """
    problem_type = type(problem).__name__
    if problem_type == 'QuboProblem' or hasattr(problem, 'Q'):
        return simulated_annealing_qubo(
            problem, initial_temp, decreasing_factor, num_fixed_steps,
            stopping_threshold, cooling_law, seed
        )
    elif problem_type == 'TspProblem' or hasattr(problem, 'D'):
        return simulated_annealing_tsp(
            problem, initial_temp, decreasing_factor, num_fixed_steps,
            stopping_threshold, cooling_law, seed
        )
    else:
        raise ValueError(f"Unsupported problem type for simulated annealing: {problem_type}")

