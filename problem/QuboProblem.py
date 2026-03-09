import numpy as np
import random
from sympy import Symbol, sympify
from itertools import product
from scipy.sparse import issparse


class QuboProblem:
    """
    Representation of the Quadratic Unconstrained Binary Optimization (QUBO) problem.

    The goal is to find a binary vector x ∈ {0,1}^n that minimizes the quadratic 
    objective function: f(x) = x^T Q x.
    """

    def __init__(self, Q):
        """
        Initialize the QUBO problem with a cost matrix Q.

        Args:
            Q (numpy.ndarray or scipy.sparse matrix): The quadratic coefficient matrix.
                It must be a generic square matrix, typically upper-triangular or symmetric.
        """
        if issparse(Q):
            self.Q = Q.toarray().astype(float)
        else:
            self.Q = np.array(Q, dtype=float)
            
        self._validate()
        self._sympy_expr = None

    def _validate(self):
        """
        Validate the structural integrity of the Q matrix.
        
        Ensures the matrix is 2-dimensional, square, and either upper-triangular 
        or symmetric. Symmetric matrices are automatically converted to upper-triangular.
        
        Raises:
            ValueError: If Q is strictly neither upper-triangular nor symmetric.
        """
        Q = self.Q
        n = Q.shape[0]
        assert Q.ndim == 2 and Q.shape[1] == n, "Q must be a 2D square matrix."
        
        is_upper = np.allclose(Q, np.triu(Q))
        is_sym   = np.allclose(Q, Q.T)
        
        if not (is_upper or is_sym):
            raise ValueError("Q must be upper-triangular or symmetric.")
            
        # Convert symmetric matrix to upper-triangular to avoid double-counting
        if is_sym and not is_upper:
            self.Q = np.triu(Q)

    def to_sympy_expr(self):
        """
        Convert the QUBO cost matrix into a symbolic SymPy mathematical expression.

        Returns:
            sympy.Expr: The parsed algebraic representation of the QUBO problem.
        """
        if self._sympy_expr is not None:
            return self._sympy_expr
            
        n = self.Q.shape[0]
        xs = [Symbol(f'x{i}') for i in range(n)]
        expr = sympify(0)
        
        # Build the mathematical expression iteratively
        for i in range(n):
            for j in range(i, n):
                if self.Q[i, j] != 0:
                    expr += self.Q[i, j] * xs[i] * xs[j]
                    
        self._sympy_expr = expr
        return expr

    def eval(self, solution: dict):
        """
        Evaluate the scalar cost of a given binary solution vector.

        Args:
            solution (dict): A dictionary mapping variable names (e.g., 'x0')
                to binary values (0 or 1).

        Returns:
            float: The evaluated cost (x^T Q x).
        """
        n = self.Q.shape[0]
        x = np.array([solution[f'x{i}'] for i in range(n)], dtype=float)
        return float(x @ self.Q @ x)

    def generate_complete_search_space(self):
        """
        Generator spanning the full state space of {0, 1}^n.

        Yields:
            dict: The assigned bitstring for variables 'x0', ..., 'x_{n-1}'.
        """
        n = self.Q.shape[0]
        keys = [f'x{i}' for i in range(n)]
        
        for vals in product([0, 1], repeat=n):
            yield dict(zip(keys, vals))

    def gen_neighbor_sol(self, solution: dict):
        """
        Generate a neighbor solution by randomly flipping exactly one bit.

        Args:
            solution (dict): The base solution dictionary.

        Returns:
            dict: The dynamically generated adjacent solution in the search space.
        """
        sol = dict(solution)
        # Select a random variable and flip its binary status
        key = random.choice(list(sol.keys()))
        sol[key] = 1 - sol[key]
        return sol

    @classmethod
    def generate_random_instance(cls, n=5, weight_range=(-10, 10),
                                  density=1.0, distribution="uniform",
                                  seed=None):
        """
        Generate a random QUBO problem instance with configurable parameters.

        Args:
            n (int): Number of binary variables (Q will be n×n).
                Larger n → exponentially larger search space (2^n states),
                making the problem significantly harder to solve exactly.
            weight_range (tuple): (min, max) bounds for matrix coefficients.
                Controls the magnitude of interactions between variables.
                Wider ranges produce more varied energy landscapes.
            density (float): Fraction of non-zero upper-triangular entries,
                in [0, 1]. Real-world QUBO instances are often sparse
                (e.g. density ≈ 0.1–0.3). A dense matrix (1.0) means every
                pair of variables interacts, yielding a harder landscape.
            distribution (str): Statistical distribution for coefficients.
                - "uniform": values spread evenly across weight_range;
                  good for general benchmarking.
                - "normal": Gaussian centered at midpoint of weight_range,
                  σ = (max-min)/6 (99.7% within range); concentrates values
                  near zero, useful for studying sensitivity to perturbations.
                - "integer": discrete uniform integers in weight_range;
                  common in combinatorial optimization benchmarks.
            seed (int or None): RNG seed for reproducibility.

        Returns:
            QuboProblem: A new randomly generated QUBO instance.

        Raises:
            ValueError: If distribution is not one of the accepted values.
        """
        rng = np.random.default_rng(seed)

        # Number of entries in the upper-triangular part (including diagonal)
        num_entries = n * (n + 1) // 2
        lo, hi = weight_range

        # --- Generate raw coefficient values based on the chosen distribution ---
        if distribution == "uniform":
            # Uniform gives equal probability across the entire weight range,
            # producing evenly spread interaction strengths.
            values = rng.uniform(lo, hi, size=num_entries)

        elif distribution == "normal":
            # Normal distribution concentrates coefficients around the midpoint.
            # σ is set so that ~99.7% of values fall within weight_range (3σ rule),
            # then clipped to guarantee strict bounds.
            mu = (lo + hi) / 2
            sigma = (hi - lo) / 6
            values = rng.normal(mu, sigma, size=num_entries)
            values = np.clip(values, lo, hi)

        elif distribution == "integer":
            # Integer weights are standard in many combinatorial benchmarks
            # (e.g. MAX-CUT on unweighted graphs ⇒ coefficients ∈ {0, 1}).
            values = rng.integers(int(lo), int(hi) + 1, size=num_entries).astype(float)

        else:
            raise ValueError(
                f"Unknown distribution '{distribution}'. "
                "Choose from 'uniform', 'normal', or 'integer'."
            )

        # --- Apply sparsity mask ---
        # A density < 1.0 zeroes out a random subset of entries, mimicking
        # real-world sparse interaction graphs (e.g. Chimera or Pegasus topologies
        # on quantum annealers, where not all qubits are connected).
        if density < 1.0:
            mask = rng.random(size=num_entries) < density
            values *= mask

        # --- Fill the upper-triangular Q matrix ---
        # We store only the upper triangle to avoid double-counting: the class
        # convention is Q upper-triangular so that f(x) = x^T Q x counts each
        # pair (i, j) exactly once.
        Q = np.zeros((n, n))
        idx = 0
        for i in range(n):
            for j in range(i, n):
                Q[i, j] = values[idx]
                idx += 1

        return cls(Q)
