import numpy as np


class DwaveSimulator:
    """Simulator for a quantum annealer's time evolution.

    This class models the behaviour of a D-Wave-style quantum annealer by
    defining a linear annealing schedule and (in future extensions) computing
    the full unitary evolution of the system Hamiltonian.
    """

    def __init__(self):
        # Normalised annealing parameter s ∈ [0, 1] sampled at 101 points.
        s_values = np.linspace(0, 1, 101)

        # A(s): driver strength, decreases linearly from 1 → 0.
        a_s = np.linspace(1, 0, 101)

        # B(s): problem strength, increases linearly from 0 → 1.
        b_s = np.linspace(0, 1, 101)

        self.annealing_schedule = {
            "s": s_values,
            "A(s)": a_s,
            "B(s)": b_s,
        }

    def build_Hfinal(self, ising_problem):
        """Build the final Problem Hamiltonian matrix for an IsingProblem.

        Args:
            ising_problem (IsingProblem): The Ising problem formulation.

        Returns:
            np.ndarray: A 2^n x 2^n matrix representing H_final.
        """
        expr = ising_problem.to_sympy_expr()
        symbols = expr.free_symbols
        # Determine the number of qubits based on the maximum variable index
        n_qubits = max([int(str(sym)[1:]) for sym in symbols]) + 1 if symbols else 1
        
        I = np.array([[1, 0], [0, 1]], dtype=np.float64)
        Z = np.array([[1, 0], [0, -1]], dtype=np.float64)
        
        def make_Z(target_idx):
            """Constructs the Z operator applied to the target qubit."""
            res = np.array([[1]])
            for idx in range(n_qubits):
                if idx == target_idx:
                    res = np.kron(res, Z)
                else:
                    res = np.kron(res, I)
            return res

        # Precompute Z operators for each qubit
        Z_ops = [make_Z(i) for i in range(n_qubits)]
        
        # Initialize the final Hamiltonian matrix
        H_final = np.zeros((2**n_qubits, 2**n_qubits), dtype=np.float64)
        
        # Iterate over the terms in the SymPy expression to apply sums
        for term, coeff in expr.as_coefficients_dict().items():
            if len(term.free_symbols) == 0:
                # Constant term
                H_final += float(coeff) * np.eye(2**n_qubits)
            elif len(term.free_symbols) == 1:
                # Linear term (h_i * Z_i)
                var_str = str(list(term.free_symbols)[0])
                idx = int(var_str[1:])
                H_final += float(coeff) * Z_ops[idx]
            elif len(term.free_symbols) == 2:
                # Quadratic term (J_ij * Z_i * Z_j)
                var_strs = [str(sym) for sym in term.free_symbols]
                idx1 = int(var_strs[0][1:])
                idx2 = int(var_strs[1][1:])
                H_final += float(coeff) * Z_ops[idx1] @ Z_ops[idx2]
            else:
                raise ValueError("Expression contains terms with degree greater than 2.")
                
        return H_final

    def build_Hinit(self, n):
        """Build the initial transverse-field Hamiltonian matrix.

        The initial Hamiltonian is essentially the sum of single-qubit X operators
        H_init = - sum_{i} X_i representing a uniform transverse magnetic field.

        Args:
            n (int): The number of qubits (spins) in the system.

        Returns:
            np.ndarray: A 2^n x 2^n matrix representing H_init.
        """
        I = np.array([[1, 0], [0, 1]], dtype=np.float64)
        X = np.array([[0, 1], [1, 0]], dtype=np.float64)

        H_init = np.zeros((2**n, 2**n), dtype=np.float64)

        for target_idx in range(n):
            term = np.array([[1]])
            for idx in range(n):
                if idx == target_idx:
                    term = np.kron(term, X)
                else:
                    term = np.kron(term, I)
            # The initial Hamiltonian is the negative sum of Paulis
            H_init -= term

        return H_init
