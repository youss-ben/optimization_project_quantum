import numpy as np
from sympy import Symbol, Poly, expand, sympify
from .QuboProblem  import QuboProblem
from .IsingProblem import IsingProblem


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
