import numpy as np
from sympy import Symbol, Poly, expand, sympify
from .QuboProblem  import QuboProblem
from .IsingProblem import IsingProblem
from .KnapsackProblem import KnapsackProblem


def qubo_to_ising(qubo: QuboProblem) -> IsingProblem:
    """
    Transform a formulated QUBO into an equivalent Ising model representation.

    Mathematically constructs the mapping given by the condition:
    x_i = (1 - s_i) / 2 for boolean logic translation.

    Args:
        qubo (QuboProblem): A modeled QUBO instance configured around variables 'x_i'.

    Returns:
        IsingProblem: The completely parameterized discrete interaction state corresponding
            to the variables transposed algebraically to 's_i'.
    """
    n  = qubo.Q.shape[0]
    xs = [Symbol(f'x{i}') for i in range(n)]
    ss = [Symbol(f's{i}') for i in range(n)]
    
    # Establish binary to spin structural substitution
    subs = {xs[i]: (1 - ss[i]) / 2 for i in range(n)}
    
    # Generate an expanded equation polynomial from the algebraic substitution matrix
    ising_expr = expand(qubo.to_sympy_expr().subs(subs))
    return IsingProblem(str(ising_expr))


def ising_to_qubo(ising: IsingProblem) -> QuboProblem:
    """
    Convert an encoded Ising problem mapping efficiently back into a QUBO format.

    Reconstructs boolean parameters implementing exactly the dynamic constraint:
    s_i = 1 - 2*x_i.

    Args:
        ising (IsingProblem): Target constructed Ising implementation map parameterizing over 's_i'.

    Returns:
        QuboProblem: Initialized formulation tracking structural logic equivalently leveraging 'x_i' boolean values.
    """
    expr = ising.to_sympy_expr()
    ising_syms = sorted(expr.free_symbols, key=str)
    n  = len(ising_syms)
    
    xs = [Symbol(f'x{i}') for i in range(n)]
    
    # Formulate numerical parameters mapping translations between spin and binary domains natively
    subs = {ising_syms[i]: 1 - 2*xs[i] for i in range(n)}
    qubo_expr = expand(expr.subs(subs))
    
    Q = np.zeros((n, n))
    poly = Poly(qubo_expr, *xs)
    
    # Intelligently identify corresponding indexes linking dynamically to populate standard coefficients mapping mathematical array formats
    for monom, coeff in zip(poly.monoms(), poly.coeffs()):
        idx = [i for i, e in enumerate(monom) if e > 0]
        if len(idx) == 1:
            Q[idx[0], idx[0]] += float(coeff)
        elif len(idx) == 2:
            Q[idx[0], idx[1]] += float(coeff)
            
    return QuboProblem(Q)


def knapsack_to_qubo(knapsack: KnapsackProblem, penalty: float = None) -> QuboProblem:
    """
    Convert a 0-1 Knapsack problem into a QUBO problem using penalty functions.

    The original problem formulation:
        Maximize: sum(p_i * x_i)
        Subject to: sum(w_i * x_i) < W, x_i in {0, 1}

    Simulated Annealing minimizes the cost function. Thus, we transform the 
    maximization problem into a minimization one by negating the profits.
    
    To handle the inequality constraint, we introduce slack variables to transform 
    it into an equality constraint: sum(w_i * x_i) + sum(c_j * s_j) = W_max.
    We represent the slack capacity using integer powers of 2 (1, 2, 4...) and 
    a remainder to ensure that the sum of the slack variables' upper bound is exactly W_max.
    
    Warning: This formulation assumes weights and capacity are integers. 
    Floats will be rounded to the nearest integer.
    
    Args:
        knapsack (KnapsackProblem): The knapsack problem instance to convert.
        penalty (float, optional): The penalty coefficient for the constraint violation.
            If None, it defaults to the sum of all profits + 1 to ensure that any 
            violation of the capacity constraint is never worth the profit gained.

    Returns:
        QuboProblem: The equivalent QUBO problem.
    """
    import math
    
    # Extract weights and profits, rounding weights to nearest integers 
    # as the slack variable method requires discrete values for exact equality.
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
        # A safe penalty ensures that the constraint violation cost outweighs 
        # any potential spurious profit gain.
        penalty = sum(profits) + 1.0

    # Determine slack variables' coefficients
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

    # Create the combined vector of coefficients for the equality constraint
    # sum(a_i * v_i) = W_max
    a = np.array(weights + slack_coeffs, dtype=float)

    # Initialize QUBO matrix
    Q = np.zeros((total_vars, total_vars))

    # Fill the Q matrix
    # The objective to minimize is: -sum(p_i * x_i) + penalty * (sum(a_i * v_i) - W_max)^2
    # Expanding the penalty term: penalty * (sum(a_i^2 * v_i) + 2 * sum_{i<j}(a_i * a_j * v_i * v_j) - 2 * W_max * sum(a_i * v_i) + W_max^2)
    
    for i in range(total_vars):
        # Diagonal elements (linear terms)
        # v_i^2 = v_i for binary variables
        linear_penalty = penalty * (a[i]**2 - 2 * W_max * a[i])
        
        if i < n:
            # For the original x_i variables, add the negative profit
            Q[i, i] = -profits[i] + linear_penalty
        else:
            # For slack variables
            Q[i, i] = linear_penalty

        # Off-diagonal elements (quadratic terms)
        for j in range(i + 1, total_vars):
            Q[i, j] = 2 * penalty * a[i] * a[j]

    return QuboProblem(Q)
