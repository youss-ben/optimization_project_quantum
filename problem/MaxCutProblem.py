import networkx as nx
import matplotlib.pyplot as plt
from sympy import Symbol, sympify
from itertools import product


class MaxCutProblem:
    """
    Representation of the Maximum Cut (Max-Cut) Problem.

    The goal is to partition the vertices of a graph into two disjoint sets 
    such that the total weight of the edges crossing the partition is maximized.
    This formulation minimizes the cost: -sum_{(i,j)∈E} J_ij * s_i * s_j, where s ∈ {-1,+1}.
    """

    def __init__(self, graph: nx.Graph):
        """
        Initialize the Max-Cut problem.

        Args:
            graph (networkx.Graph): The undirectional graph mapping the configuration.
        """
        self.graph = graph
        self._sympy_expr = None

    def to_sympy_expr(self):
        """
        Derive the symbolic Ising-like representation from the graph.

        Returns:
            sympy.Expr: The symbolic representation constructed to be minimized.
        """
        if self._sympy_expr is not None:
            return self._sympy_expr
            
        expr = sympify(0)
        # Iterate over all edges to accumulate the quadratic weights
        for u, v, data in self.graph.edges(data=True):
            w = data.get('weight', 1)
            expr += w * Symbol(f's{u}') * Symbol(f's{v}')
            
        # We negate the expression because optimizing tools generally minimize by default
        self._sympy_expr = -expr
        return self._sympy_expr

    def eval(self, solution: dict):
        """
        Evaluate the cost associated with a cut configuration.

        Args:
            solution (dict): A mapping of vertices 's{i}' to their partition (-1 or 1).

        Returns:
            float: The resulting mathematical cost evaluated.
        """
        subs = {Symbol(k): v for k, v in solution.items()}
        return float(self.to_sympy_expr().subs(subs))

    def display_graph(self):
        """
        Visualize the foundational topology of the provided graph.
        
        Nodes are displayed with labels, and edge weights are shown alongside.
        """
        pos = nx.spring_layout(self.graph, seed=42)
        plt.figure()
        nx.draw(self.graph, pos, with_labels=True, node_color='lightblue',
                edge_color='gray', node_size=600, font_weight='bold')
                
        el = nx.get_edge_attributes(self.graph, 'weight')
        if el:
            nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=el)
            
        plt.title('MaxCut Graph Topology')
        plt.show()

    def display_solution(self, solution: dict):
        """
        Draw the final graph displaying standard node categorization mapping to cuts.

        Nodes in one set are drawn in 'lightcoral' (+1) and the others in 'lightgreen' (-1).
        
        Args:
            solution (dict): The computed partition assigning nodes to groups.
        """
        pos = nx.spring_layout(self.graph, seed=42)
        # Segregate nodes into designated color bins representing their cut set (-1 or +1)
        colors = ['lightcoral' if solution.get(f's{n}', 1) == 1 else 'lightgreen'
                  for n in self.graph.nodes()]
                  
        plt.figure()
        nx.draw(self.graph, pos, with_labels=True, node_color=colors,
                edge_color='gray', node_size=600, font_weight='bold')
                
        el = nx.get_edge_attributes(self.graph, 'weight')
        if el:
            nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=el)
            
        plt.title('MaxCut Solution (Red = +1, Green = -1)')
        plt.show()

    def generate_complete_search_space(self):
        """
        Iterate over the entirety of the {-1, 1}^n binary configuration domain.
        
        Yields:
            dict: The discrete state dictating the configuration of variables.
        """
        nodes = list(self.graph.nodes())
        keys  = [f's{n}' for n in nodes]
        
        for vals in product([-1, 1], repeat=len(nodes)):
            yield dict(zip(keys, vals))
