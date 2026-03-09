import numpy as np
import random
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

    @classmethod
    def generate_random_instance(cls, n=6, edge_density=0.5,
                                  topology="random", weight_range=(1, 10),
                                  distribution="uniform", seed=None):
        """
        Generate a random Max-Cut problem instance with configurable parameters.

        Args:
            n (int): Number of vertices in the graph. More nodes → larger
                search space (2^n partitions) and harder instances.
            edge_density (float): Probability that any pair of nodes is connected,
                in (0, 1]. Used only for "random" topology. Sparse graphs
                (density ≈ 0.1–0.3) tend to have easier cuts because fewer edges
                constrain the partition. Dense graphs (≈ 0.7–1.0) produce harder
                instances where nearly every edge must be considered.
            topology (str): Graph structure family:
                - "random": Erdős–Rényi G(n, p) model; the canonical random graph,
                  widely used in combinatorial optimization benchmarks.
                - "complete": Every pair of nodes is connected (K_n). Provides a
                  worst-case density scenario; useful as an upper-bound benchmark.
                - "regular": Each node has the same degree k = max(2, n//3). Regular
                  graphs are interesting because local symmetry makes greedy
                  heuristics perform poorly.
                - "small_world": Watts–Strogatz model (k=4, rewire p=0.3). Mimics
                  real-world networks (social, biological) with high clustering
                  and short path lengths; relevant for practical applications.
            weight_range (tuple): (min, max) bounds for edge weights.
                Unweighted graphs (weight_range=(1,1)) reduce Max-Cut to its
                classical unweighted form; varied weights add complexity.
            distribution (str): How edge weights are sampled:
                - "uniform": weights spread evenly across the range.
                - "normal": Gaussian centered at midpoint (σ = range/6, clipped).
                - "integer": discrete uniform integers; standard in benchmarks.
            seed (int or None): RNG seed for reproducibility.

        Returns:
            MaxCutProblem: A new randomly generated Max-Cut instance.

        Raises:
            ValueError: If topology or distribution is not recognized.
        """
        rng = np.random.default_rng(seed)
        # Also seed Python's random and networkx via an integer seed
        py_seed = int(rng.integers(0, 2**31))

        # --- Generate the graph topology ---
        if topology == "random":
            # Erdős–Rényi model: each edge exists independently with probability
            # edge_density. This is the most studied random graph model in
            # combinatorial optimization.
            G = nx.erdos_renyi_graph(n, edge_density, seed=py_seed)

        elif topology == "complete":
            # Complete graph K_n: maximum number of edges n(n-1)/2.
            # Every partition cuts exactly the edges between the two sets,
            # so the problem reduces to balancing weighted sums.
            G = nx.complete_graph(n)

        elif topology == "regular":
            # Random regular graph: every node has the same degree k.
            # k is set to max(2, n//3) to ensure a connected, non-trivial graph.
            # The symmetry in node degrees makes local search methods struggle
            # because no node is obviously "more important".
            k = max(2, n // 3)
            # k*n must be even for a regular graph to exist
            if (k * n) % 2 != 0:
                k += 1
            G = nx.random_regular_graph(k, n, seed=py_seed)

        elif topology == "small_world":
            # Watts–Strogatz small-world graph: starts from a ring lattice with
            # k=4 nearest neighbors, then rewires each edge with probability 0.3.
            # Produces high clustering + short path lengths, characteristic of
            # real-world networks (social, neural, infrastructure).
            k = min(4, n - 1)
            if k % 2 != 0:
                k -= 1
            k = max(2, k)
            G = nx.watts_strogatz_graph(n, k, 0.3, seed=py_seed)

        else:
            raise ValueError(
                f"Unknown topology '{topology}'. "
                "Choose from 'random', 'complete', 'regular', or 'small_world'."
            )

        lo, hi = weight_range

        # --- Assign edge weights based on the chosen distribution ---
        for u, v in G.edges():
            if distribution == "uniform":
                w = rng.uniform(lo, hi)
            elif distribution == "normal":
                mu = (lo + hi) / 2
                sigma = (hi - lo) / 6
                w = float(np.clip(rng.normal(mu, sigma), lo, hi))
            elif distribution == "integer":
                w = int(rng.integers(int(lo), int(hi) + 1))
            else:
                raise ValueError(
                    f"Unknown distribution '{distribution}'. "
                    "Choose from 'uniform', 'normal', or 'integer'."
                )
            G[u][v]['weight'] = w

        return cls(G)
