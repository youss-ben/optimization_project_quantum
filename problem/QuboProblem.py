import numpy as np
import random
from sympy import Symbol, sympify
from itertools import product
from scipy.sparse import issparse


class QuboProblem:
    """QUBO: min x^T Q x,  x∈{0,1}^n."""

    def __init__(self, Q):
        if issparse(Q):
            self.Q = Q.toarray().astype(float)
        else:
            self.Q = np.array(Q, dtype=float)
        self._validate()
        self._sympy_expr = None

    def _validate(self):
        Q = self.Q
        n = Q.shape[0]
        assert Q.ndim == 2 and Q.shape[1] == n
        is_upper = np.allclose(Q, np.triu(Q))
        is_sym   = np.allclose(Q, Q.T)
        if not (is_upper or is_sym):
            raise ValueError("Q must be upper-triangular or symmetric.")
        if is_sym and not is_upper:
            self.Q = np.triu(Q)

    def to_sympy_expr(self):
        if self._sympy_expr is not None:
            return self._sympy_expr
        n  = self.Q.shape[0]
        xs = [Symbol(f'x{i}') for i in range(n)]
        expr = sympify(0)
        for i in range(n):
            for j in range(i, n):
                if self.Q[i, j] != 0:
                    expr += self.Q[i, j] * xs[i] * xs[j]
        self._sympy_expr = expr
        return expr

    def eval(self, solution: dict):
        n = self.Q.shape[0]
        x = np.array([solution[f'x{i}'] for i in range(n)], dtype=float)
        return float(x @ self.Q @ x)

    def generate_complete_search_space(self):
        n    = self.Q.shape[0]
        keys = [f'x{i}' for i in range(n)]
        for vals in product([0, 1], repeat=n):
            yield dict(zip(keys, vals))

    def gen_neighbor_sol(self, solution: dict):
        sol = dict(solution)
        key = random.choice(list(sol.keys()))
        sol[key] = 1 - sol[key]
        return sol
