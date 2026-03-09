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
