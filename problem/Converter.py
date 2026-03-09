import numpy as np
from sympy import Symbol, Poly, expand, sympify
from .QuboProblem  import QuboProblem
from .IsingProblem import IsingProblem


def qubo_to_ising(qubo: QuboProblem) -> IsingProblem:
    """x_i = (1 - s_i) / 2"""
    n  = qubo.Q.shape[0]
    xs = [Symbol(f'x{i}') for i in range(n)]
    ss = [Symbol(f's{i}') for i in range(n)]
    subs = {xs[i]: (1 - ss[i]) / 2 for i in range(n)}
    ising_expr = expand(qubo.to_sympy_expr().subs(subs))
    return IsingProblem(str(ising_expr))


def ising_to_qubo(ising: IsingProblem) -> QuboProblem:
    """s_i = 1 - 2*x_i"""
    expr = ising.to_sympy_expr()
    ising_syms = sorted(expr.free_symbols, key=str)
    n  = len(ising_syms)
    xs = [Symbol(f'x{i}') for i in range(n)]
    subs = {ising_syms[i]: 1 - 2*xs[i] for i in range(n)}
    qubo_expr = expand(expr.subs(subs))
    Q = np.zeros((n, n))
    poly = Poly(qubo_expr, *xs)
    for monom, coeff in zip(poly.monoms(), poly.coeffs()):
        idx = [i for i, e in enumerate(monom) if e > 0]
        if len(idx) == 1:
            Q[idx[0], idx[0]] += float(coeff)
        elif len(idx) == 2:
            Q[idx[0], idx[1]] += float(coeff)
    return QuboProblem(Q)
