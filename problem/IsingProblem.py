import networkx as nx
from sympy import Symbol, sympify
from itertools import product


class IsingProblem:
    """Ising: min sum_i w_i s_i + sum_{i<j} w_ij s_i s_j,  s∈{-1,+1}."""

    def __init__(self, source):
        if isinstance(source, str):
            self._expr = sympify(source)
        elif isinstance(source, nx.Graph):
            self._graph = source
            self._expr  = None
        else:
            raise TypeError("source must be str or nx.Graph")
        self._sympy_cache = None

    def to_sympy_expr(self):
        if self._sympy_cache is not None:
            return self._sympy_cache
        if self._expr is not None:
            self._sympy_cache = self._expr
        else:
            expr = sympify(0)
            for n, data in self._graph.nodes(data=True):
                b = data.get('bias', 0)
                if b:
                    expr += b * Symbol(f's{n}')
            for u, v, data in self._graph.edges(data=True):
                w = data.get('weight', 1)
                expr += w * Symbol(f's{u}') * Symbol(f's{v}')
            self._sympy_cache = expr
        return self._sympy_cache

    def get_cost(self, solution: dict):
        subs = {Symbol(k): v for k, v in solution.items()}
        return float(self.to_sympy_expr().subs(subs))

    def eval(self, solution: dict):
        return self.get_cost(solution)

    def generate_complete_search_space(self):
        syms = sorted(self.to_sympy_expr().free_symbols, key=str)
        keys = [str(s) for s in syms]
        for vals in product([-1, 1], repeat=len(keys)):
            yield dict(zip(keys, vals))
