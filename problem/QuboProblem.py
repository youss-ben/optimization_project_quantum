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
