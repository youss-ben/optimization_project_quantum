import networkx as nx
import matplotlib.pyplot as plt
from sympy import Symbol, sympify
from itertools import product


class MaxCutProblem:
    """Max-Cut: maximise -sum_{(i,j)∈E} J_ij·s_i·s_j,  s∈{-1,+1}."""

    def __init__(self, graph: nx.Graph):
        self.graph = graph
        self._sympy_expr = None

    def to_sympy_expr(self):
        if self._sympy_expr is not None:
            return self._sympy_expr
        expr = sympify(0)
        for u, v, data in self.graph.edges(data=True):
            w = data.get('weight', 1)
            expr += w * Symbol(f's{u}') * Symbol(f's{v}')
        self._sympy_expr = -expr
        return self._sympy_expr

    def eval(self, solution: dict):
        subs = {Symbol(k): v for k, v in solution.items()}
        return float(self.to_sympy_expr().subs(subs))

    def display_graph(self):
        pos = nx.spring_layout(self.graph, seed=42)
        plt.figure()
        nx.draw(self.graph, pos, with_labels=True, node_color='lightblue',
                edge_color='gray', node_size=600, font_weight='bold')
        el = nx.get_edge_attributes(self.graph, 'weight')
        if el:
            nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=el)
        plt.title('MaxCut Graph')
        plt.show()

    def display_solution(self, solution: dict):
        pos = nx.spring_layout(self.graph, seed=42)
        colors = ['lightcoral' if solution.get(f's{n}', 1) == 1 else 'lightgreen'
                  for n in self.graph.nodes()]
        plt.figure()
        nx.draw(self.graph, pos, with_labels=True, node_color=colors,
                edge_color='gray', node_size=600, font_weight='bold')
        el = nx.get_edge_attributes(self.graph, 'weight')
        if el:
            nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=el)
        plt.title('MaxCut Solution  (red=+1, green=−1)')
        plt.show()

    def generate_complete_search_space(self):
        nodes = list(self.graph.nodes())
        keys  = [f's{n}' for n in nodes]
        for vals in product([-1, 1], repeat=len(nodes)):
            yield dict(zip(keys, vals))
