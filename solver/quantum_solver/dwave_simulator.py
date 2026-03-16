import numpy as np
import copy
from scipy.linalg import eigh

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

    def simulate_evolution(self, ising_problem, nb_eigenvalues):
        """Simulates the D-Wave evolution process.
        
        Builds the initial and final Hamiltonians once, creates and diagonalizes 
        the Hamiltonian H(s) for each time step specified in the annealing_schedule:
            H(s) = A(s)H_init + B(s)H_final
        
        Args:
            ising_problem (IsingProblem): The Ising problem to solve.
            nb_eigenvalues (int): Number of lowest eigenvalues to record at each step.
            
        Returns:
            list: A list containing arrays of the lowest eigenvalues for each time step.
        """
        import scipy.linalg as la

        H_final = self.build_Hfinal(ising_problem)
        n_qubits = int(np.log2(H_final.shape[0]))
        H_init = self.build_Hinit(n_qubits)

        s_values = self.annealing_schedule["s"]
        a_s = self.annealing_schedule["A(s)"]
        b_s = self.annealing_schedule["B(s)"]

        eigenvalues_history = []
        last_evals = None
        last_evecs = None

        for i in range(len(s_values)):
            H_s = a_s[i] * H_init + b_s[i] * H_final
            
            # Diagonalize the Hermitian matrix H(s)
            evals, evecs = la.eigh(H_s)
            
            # Record lowest eigenvalues
            eigenvalues_history.append(evals[:nb_eigenvalues].tolist())
            
            if i == len(s_values) - 1:
                last_evals = evals
                last_evecs = evecs

        # Verify the final state
        ground_energy = last_evals[0]
        # The ground state is the eigenvector corresponding to the lowest eigenvalue.
        ground_state_vec = last_evecs[:, 0]
        
        # The system settles into one of the computational basis states.
        # We find the basis state with the highest probability magnitude.
        best_idx = np.argmax(np.abs(ground_state_vec))
        binary_state = format(best_idx, f'0{n_qubits}b')
        
        # In our Pauli Z basis mapping, '0' maps to spin +1, '1' maps to spin -1
        s_opt = [1 if bit == '0' else -1 for bit in binary_state]
        
        # Prepare variable dictionary for evaluation
        symbols = ising_problem.to_sympy_expr().free_symbols
        solution_dict = {}
        for sym in symbols:
            idx = int(str(sym)[1:])
            solution_dict[str(sym)] = s_opt[idx]
            
        if solution_dict:
            eval_energy = ising_problem.eval(solution_dict)
            if not np.isclose(ground_energy, eval_energy, atol=1e-5):
                print(f"Warning: Energy mismatch. Eigenvalue: {ground_energy}, Evaluated: {eval_energy}")
            else:
                print(f"Check passed: Lowest eigenvalue {ground_energy:.4f} matches optimal solution.")
                print(f"Optimal affectation of variables s = {tuple(s_opt)}")

        return eigenvalues_history

    def simulate_noisy_evolution(self, ising_problem, n, nb_eigenvalues, std_dev_final, std_dev_init=0.0):
        """
        Simulates the quantum evolution with dynamic noise at each step.
        """
        import sympy 
        H_init_base = self.build_Hinit(n)
        eigenvalues_history = []
        
        A_s_list = self.annealing_schedule["A(s)"]
        B_s_list = self.annealing_schedule["B(s)"]
        
        # Extract the base symbolic expression once before the loop
        base_expr = ising_problem.to_sympy_expr()

        # A tiny wrapper class so build_Hfinal can still call .to_sympy_expr()
        class NoisyWrapper:
            def __init__(self, expr):
                self._expr = expr
            def to_sympy_expr(self):
                return self._expr

        for s_idx in range(len(A_s_list)):
            A_s = A_s_list[s_idx]
            B_s = B_s_list[s_idx]
            
            # 1. Inject noise directly into the SymPy polynomial coefficients
            noisy_expr = sympy.sympify(0)
            for term, coeff in base_expr.as_coefficients_dict().items():
                if len(term.free_symbols) > 0:  
                    # Add noise to the linear (h_i) and quadratic (J_ij) weights
                    noisy_coeff = float(coeff) + np.random.normal(0, std_dev_final)
                    noisy_expr += noisy_coeff * term
                else: 
                    # Keep any constant terms as they are
                    noisy_expr += float(coeff) * term
            
            # Wrap the new noisy expression and build the matrix
            noisy_problem = NoisyWrapper(noisy_expr)
            H_final_noisy = self.build_Hfinal(noisy_problem)
            
            # 2. Optional noise on H_init 
            H_init_noisy = H_init_base
            if std_dev_init > 0:
                noise_matrix = np.random.normal(0, std_dev_init, H_init_base.shape)
                noise_matrix = (noise_matrix + noise_matrix.T) / 2 # Make it Hermitian
                H_init_noisy = H_init_base + noise_matrix
                
            # 3. Construction of the total Hamiltonian at time s
            H_s = A_s * H_init_noisy + B_s * H_final_noisy
            
            # 4. Diagonalization
            eigenvalues = eigh(H_s, eigvals_only=True, subset_by_index=[0, nb_eigenvalues - 1])
            eigenvalues_history.append(eigenvalues)
            
        return np.array(eigenvalues_history)