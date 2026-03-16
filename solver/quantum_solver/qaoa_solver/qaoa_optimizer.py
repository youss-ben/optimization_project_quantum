import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

class QAOALocalOptimizer:
    """
    Class responsible for the creation, simulation, and optimization 
    of the QAOA algorithm for a fixed number of layers p.
    """

    def __init__(self, simulator, gamma_bounds, beta_bounds, p, shots, opt_method):
        """
        Initializes the local QAOA optimizer.

        Args:
            simulator: The quantum simulator (here the Qiskit's AerSimulator) that will run the circuits.
            gamma_bounds (tuple or list): The bounds for the gamma angles of the problem Hamiltonian.
            beta_bounds (tuple or list): The bounds for the beta angles of the mixing Hamiltonian.
            p (int): The number of QAOA layers (depth of the circuit).
            shots (int): The number of shots used for each run of the QAOA circuit.
            opt_method (str): The optimization method available in scipy.optimize.minimize (here 'COBYLA').
        """
        self.simulator = simulator
        self.gamma_bounds = gamma_bounds
        self.beta_bounds = beta_bounds
        self.p = p
        self.shots = shots
        self.opt_method = opt_method
        
        # Initialize a list to store the history of energy evaluations (useful for plotting later)
        self.energy_history = []

    def _run_circuit(self, angles, qc):
        """
        Private method to execute the parameterized quantum circuit.
        """
        job = self.simulator.run(qc, shots=self.shots, parameter_binds=[angles])
        result = job.result()
        counts = result.get_counts()
        
        # Qiskit returns a list of dicts when using the batch format for parameter_binds
        if isinstance(counts, list):
            counts = counts[0]
            
        return counts

    def get_expectation_value(self, angles, qc, problem):
        """
        Computes the expectation value (average energy) associated with the problem 
        for a given set of angles.

        Args:
            angles (list or dict): The angles to bind to the circuit parameters.
            qc (QuantumCircuit): The parameterized QAOA circuit.
            problem (IsingProblem): The Ising problem instance to evaluate.

        Returns:
            float: The calculated expectation value (average cost).
        """
        # 1. Run the circuit to get the measurement counts
        counts = self._run_circuit(angles, qc)
        
        total_cost = 0.0
        total_shots = 0
        
        # 2. Iterate over all measured bitstrings and their frequencies
        for bitstring, count in counts.items():
            # Qiskit outputs bitstrings in reverse order (q_{n-1} ... q_1 q_0)
            # We reverse it so index i corresponds to physical qubit i
            reversed_bitstring = bitstring[::-1]
            
            solution_dict = {}
            for i, bit in enumerate(reversed_bitstring):
                # Convert binary (0, 1) to Ising spins (+1, -1)
                # Conventionally in quantum computing: |0> maps to +1, and |1> maps to -1
                spin = 1 if bit == '0' else -1
                
                # Your IsingProblem class expects keys like 's0', 's1', etc.
                solution_dict[f's{i}'] = spin
                
            # 3. Evaluate the cost of this specific bitstring state using your IsingProblem class
            cost = problem.eval(solution_dict)
            
            # Add to the total cost weighted by how many times this state was measured
            total_cost += cost * count
            total_shots += count
            
        # 4. Calculate the average cost (Expectation Value)
        expectation_value = total_cost / total_shots
        
        return expectation_value
    
    def run_without_optimization(self, problem, p, angles):
        """
        Creates a p-layer QAOA circuit for the given problem, executes it with the 
        provided angles, and evaluates the results.
        """
        if len(angles) != 2 * p:
            raise ValueError(f"Expected {2*p} angles for p={p} layers, but got {len(angles)}.")

        expr = problem.to_sympy_expr()
        symbols = expr.free_symbols
        n_qubits = max([int(str(sym)[1:]) for sym in symbols]) + 1 if symbols else 1

        qc = QuantumCircuit(n_qubits, n_qubits)
        qc.h(range(n_qubits))

        gamma_params = [Parameter(f'gamma_{i}') for i in range(p)]
        beta_params = [Parameter(f'beta_{i}') for i in range(p)]

        for layer in range(p):
            gamma = gamma_params[layer]
            beta = beta_params[layer]

            for term, coeff in expr.as_coefficients_dict().items():
                if len(term.free_symbols) == 1:
                    idx = int(str(list(term.free_symbols)[0])[1:])
                    qc.rz(2 * float(coeff) * gamma, idx)
                elif len(term.free_symbols) == 2:
                    var_strs = [str(sym) for sym in term.free_symbols]
                    idx1 = int(var_strs[0][1:])
                    idx2 = int(var_strs[1][1:])
                    qc.rzz(2 * float(coeff) * gamma, idx1, idx2)

            for idx in range(n_qubits):
                qc.rx(2 * beta, idx)

        qc.measure(range(n_qubits), range(n_qubits))

        bind_dict = {}
        for i in range(p):
            # We wrap the angles in lists for Qiskit Aer
            bind_dict[gamma_params[i]] = [angles[i]]
            bind_dict[beta_params[i]] = [angles[p + i]]

        counts = self._run_circuit(bind_dict, qc)

        total_cost = 0.0
        total_shots = 0
        best_cost = float('inf')
        best_solution = None

        for bitstring, count in counts.items():
            reversed_bitstring = bitstring[::-1]
            solution_dict = {f's{i}': 1 if bit == '0' else -1 for i, bit in enumerate(reversed_bitstring)}
            
            cost = problem.eval(solution_dict)
            
            total_cost += cost * count
            total_shots += count
            
            if cost < best_cost:
                best_cost = cost
                best_solution = solution_dict

        expectation_value = total_cost / total_shots

        return expectation_value, best_solution, angles

    def optimize(self, problem, p):
        """
        Core optimization method using scipy.optimize.minimize.
        
        Args:
            problem (IsingProblem): The problem instance.
            p (int): The depth of the QAOA circuit.
            
        Returns:
            scipy.optimize.OptimizeResult: The raw result object from SciPy.
        """
        # Define bounds for gamma and beta
        bounds = [self.gamma_bounds] * p + [self.beta_bounds] * p
        
        # Generate initial random angles within the bounds
        initial_angles = [np.random.uniform(b[0], b[1]) for b in bounds]
        
        # Trackers for the absolute best solution found
        self.best_overall_cost = float('inf')
        self.best_overall_solution = None
        self.energy_history = [] 
        
        def objective_function(angles):
            # Run the circuit with current angles
            exp_val, best_sol, _ = self.run_without_optimization(problem, p, angles)
            
            # Evaluate cost
            current_best_cost = problem.eval(best_sol)
            if current_best_cost < self.best_overall_cost:
                self.best_overall_cost = current_best_cost
                self.best_overall_solution = best_sol
                
            self.energy_history.append(exp_val)
            return exp_val

        # Run the classical optimizer
        result = minimize(
            objective_function, 
            x0=initial_angles, 
            method=self.opt_method, 
            bounds=bounds
        )
        
        return result

    def run_with_optimization(self, problem, p):
        """
        Executes the QAOA optimization and returns the formatted results.
        
        Args:
            problem (IsingProblem): The problem instance to solve.
            p (int): The depth of the QAOA circuit.
            
        Returns:
            tuple: (last_expectation_value, best_solution_found, optimized_angles)
        """
        # Call the optimize method we just defined
        result = self.optimize(problem, p)
        
        # Extract the required outputs
        last_expectation_value = result.fun
        optimized_angles = result.x
        best_solution_found = self.best_overall_solution
        
        return last_expectation_value, best_solution_found, optimized_angles
    