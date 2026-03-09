import numpy as np
import networkx as nx
from sympy import Symbol, sympify
from itertools import product


class IsingProblem:
    """
    Representation of the Ising Model logic.

    The model addresses optimization by minimizing the Hamiltonian function:
    min sum_i w_i s_i + sum_{i<j} w_ij s_i s_j, where configuration states s_i ∈ {-1,+1}.
    """

    def __init__(self, source):
        """
        Initialize the Ising Model representation.

        Args:
            source (str or networkx.Graph): The source data formulation. Provided either
                as an explicit string containing the SymPy polynomial expression, or a
                NetworkX graph characterizing the nodes (bias) and edges (weights).
                
        Raises:
            TypeError: Exception caught during failure verifying correct source type definition.
        """
        if isinstance(source, str):
            self._expr = sympify(source)
        elif isinstance(source, nx.Graph):
            self._graph = source
            self._expr  = None
        else:
            raise TypeError("Source must be strictly provided as a str or nx.Graph.")
            
        self._sympy_cache = None

    def to_sympy_expr(self):
        """
        Convert the topological graph setup or internal string into a SymPy symbolic expression.

        Returns:
            sympy.Expr: Expanded mathematical representation correlating to the generated Ising expression.
        """
        if self._sympy_cache is not None:
            return self._sympy_cache
            
        if self._expr is not None:
            self._sympy_cache = self._expr
        else:
            expr = sympify(0)
            
            # Map and apply numerical biases corresponding sequentially to local nodes
            for n, data in self._graph.nodes(data=True):
                b = data.get('bias', 0)
                if b:
                    expr += b * Symbol(f's{n}')
                    
            # Map weighted pairwise connection factors
            for u, v, data in self._graph.edges(data=True):
                w = data.get('weight', 1)
                expr += w * Symbol(f's{u}') * Symbol(f's{v}')
                
            self._sympy_cache = expr
            
        return self._sympy_cache

    def get_cost(self, solution: dict):
        """
        Evaluate variables mapping statically to expressions natively computing the state's global cost metric.

        Args:
            solution (dict): Assignments substituting explicit symbols 's_{i}' to equivalent states (1 or -1).

        Returns:
            float: Computation cost interpreted over the entire discrete state space.
        """
        subs = {Symbol(k): v for k, v in solution.items()}
        return float(self.to_sympy_expr().subs(subs))

    def eval(self, solution: dict):
        """
        Map a commonly configured interface call resolving natively to computing the cost representation metric.

        Args:
            solution (dict): Standard dictionary encoding spin solutions format parameters.

        Returns:
            float: Cost directly derived through expression expansion rules mappings.
        """
        return self.get_cost(solution)

    def generate_complete_search_space(self):
        """
        Method dynamically exhaustively sweeping over independent symbolic variables iteratively.

        Yields:
            dict: Permuted symbolic dictionary tracking combinations over limits mapped universally for values from domain {-1, 1}.
        """
        syms = sorted(self.to_sympy_expr().free_symbols, key=str)
        keys = [str(s) for s in syms]
        
        for vals in product([-1, 1], repeat=len(keys)):
            yield dict(zip(keys, vals))

    @classmethod
    def generate_random_instance(cls, n=5, edge_density=0.5,
                                  topology="random",
                                  coupling_range=(-5, 5),
                                  bias_range=(-3, 3),
                                  bias_probability=0.5,
                                  distribution="uniform", seed=None):
        """
        Generate a random Ising model instance with configurable parameters.

        The Ising Hamiltonian is H = Σ_i h_i s_i + Σ_{i<j} J_ij s_i s_j.
        This method generates the graph representation with node biases (h_i)
        and edge couplings (J_ij).

        Args:
            n (int): Number of spin variables. Larger n → exponentially larger
                search space (2^n configurations), making exact optimization
                intractable for n > ~20.
            edge_density (float): Probability of an edge between any two nodes,
                in (0, 1]. Used only for "random" topology. Sparse Ising models
                (low density) resemble physical systems on lattice-like graphs;
                dense models have more frustration and are generally harder.
            topology (str): Graph structure for spin interactions:
                - "random": Erdős–Rényi G(n, p); canonical benchmark model.
                - "complete": All-to-all coupling (SK model in physics). Every
                  spin interacts with every other, maximizing frustration.
                - "lattice_2d": 2D grid/lattice (rows ≈ cols ≈ √n). The
                  classical Ising model on a square lattice is a cornerstone of
                  statistical mechanics and undergoes a phase transition.
                - "regular": Random regular graph with degree k = max(2, n//3).
                  Uniform connectivity creates symmetric energy landscapes.
            coupling_range (tuple): (min, max) for edge coupling constants J_ij.
                When the range spans both positive and negative values (e.g.
                (-5, 5)), the system exhibits frustration — it is impossible to
                simultaneously satisfy all pair interactions, making optimization
                NP-hard (spin glass behavior).
            bias_range (tuple): (min, max) for local bias fields h_i.
                Non-zero biases break the spin-flip symmetry of the Hamiltonian,
                modeling external magnetic fields in physics or linear terms in
                optimization.
            bias_probability (float): Fraction of nodes that receive a non-zero
                bias, in [0, 1]. Setting this to 0 removes all linear terms
                (pure quadratic Ising model). A value of 1.0 means every spin
                has an external field. Intermediate values model partially
                biased systems.
            distribution (str): How coupling and bias values are sampled:
                - "uniform": even spread across ranges.
                - "normal": Gaussian centered at midpoint (σ = range/6, clipped).
                  Common in spin-glass theory (Sherrington–Kirkpatrick model).
                - "integer": discrete uniform integers; standard for benchmarks
                  (e.g. ±J model when coupling_range=(-1, 1)).
            seed (int or None): RNG seed for reproducibility.

        Returns:
            IsingProblem: A new randomly generated Ising model instance.

        Raises:
            ValueError: If topology or distribution is not recognized.
        """
        rng = np.random.default_rng(seed)
        py_seed = int(rng.integers(0, 2**31))

        def _sample_value(lo, hi):
            """Sample a single value from the chosen distribution."""
            if distribution == "uniform":
                return float(rng.uniform(lo, hi))
            elif distribution == "normal":
                mu = (lo + hi) / 2
                sigma = (hi - lo) / 6
                return float(np.clip(rng.normal(mu, sigma), lo, hi))
            elif distribution == "integer":
                return int(rng.integers(int(lo), int(hi) + 1))
            else:
                raise ValueError(
                    f"Unknown distribution '{distribution}'. "
                    "Choose from 'uniform', 'normal', or 'integer'."
                )

        # --- Generate the graph topology ---
        if topology == "random":
            # Erdős–Rényi: standard random graph, each edge with probability p.
            G = nx.erdos_renyi_graph(n, edge_density, seed=py_seed)

        elif topology == "complete":
            # Complete graph: all-to-all coupling. In physics this is the
            # Sherrington–Kirkpatrick (SK) spin glass model, a canonical
            # mean-field model for studying disorder and frustration.
            G = nx.complete_graph(n)

        elif topology == "lattice_2d":
            # 2D square lattice: rows × cols ≈ n. The 2D Ising model is
            # one of the most studied problems in statistical mechanics.
            # On a square lattice, it has an exact solution (Onsager, 1944)
            # for uniform couplings, serving as an important reference.
            rows = max(1, int(np.sqrt(n)))
            cols = max(1, (n + rows - 1) // rows)
            G = nx.grid_2d_graph(rows, cols)
            # Relabel nodes from (row, col) tuples to simple integers
            mapping = {node: i for i, node in enumerate(G.nodes())}
            G = nx.relabel_nodes(G, mapping)

        elif topology == "regular":
            # Random regular graph: uniform degree k across all nodes.
            k = max(2, n // 3)
            if (k * n) % 2 != 0:
                k += 1
            G = nx.random_regular_graph(k, n, seed=py_seed)

        else:
            raise ValueError(
                f"Unknown topology '{topology}'. "
                "Choose from 'random', 'complete', 'lattice_2d', or 'regular'."
            )

        # --- Assign node biases (local fields h_i) ---
        # Only a fraction (bias_probability) of nodes receive a bias, allowing
        # control over the balance between linear and quadratic terms.
        b_lo, b_hi = bias_range
        for node in G.nodes():
            if rng.random() < bias_probability:
                G.nodes[node]['bias'] = _sample_value(b_lo, b_hi)
            else:
                G.nodes[node]['bias'] = 0

        # --- Assign edge couplings (interaction strengths J_ij) ---
        c_lo, c_hi = coupling_range
        for u, v in G.edges():
            G[u][v]['weight'] = _sample_value(c_lo, c_hi)

        return cls(G)
