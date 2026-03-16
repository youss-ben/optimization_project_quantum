from qiskit.circuit import Parameter

def add_ising_mixer_ham(qc, ising_problem, n):
    """
    Adds the mixing Hamiltonian to the QAOA quantum circuit.
    """
    # Create the beta parameter for the mixer
    beta = Parameter('β')
    
    # Apply Rx gates (the mixing operator) to all n qubits
    for i in range(n):
        # We apply an Rx rotation by 2 * beta 
        qc.rx(2 * beta, i)
        
    # Return the circuit and the list of added parameters
    return qc, [beta]

def add_ising_problem_ham(qc, ising_problem, n):
    """
    Adds the problem Hamiltonian to the QAOA quantum circuit based on the Ising problem.
    """
    # Create the gamma parameter for the problem Hamiltonian
    gamma = Parameter('γ')
    
    # Get the mathematical expression of the Ising problem
    expr = ising_problem.to_sympy_expr()
    
    # Extract all terms and their corresponding weights
    coeffs = expr.as_coefficients_dict()
    
    for term, weight in coeffs.items():
        # Skip the constant term if it exists (it just adds a global phase)
        if term == 1:
            continue
            
        # Convert the term to a string and split by '*' to isolate the variables
        str_term = str(term)
        vars_involved = str_term.split('*')
        
        if len(vars_involved) == 1:
            # Linear term (e.g., 's0') -> Apply Rz rotation
            # Extract the qubit index by stripping out the 's'
            q_idx = int(vars_involved[0].replace('s', '').strip())
            qc.rz(2 * float(weight) * gamma, q_idx)
            
        elif len(vars_involved) == 2:
            # Quadratic term (e.g., 's0*s1') -> Apply Rzz rotation
            q_idx1 = int(vars_involved[0].replace('s', '').strip())
            q_idx2 = int(vars_involved[1].replace('s', '').strip())
            qc.rzz(2 * float(weight) * gamma, q_idx1, q_idx2)

    # Return the circuit and the list of added parameters
    return qc, [gamma]