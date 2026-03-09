import pickle
import os
import scipy.io

def save_problem(problem, filepath: str):
    """
    Save an optimization problem instance to a file.
    
    Choices justified:
    1. We support '.mat' extension specifically for matrix-based problems (like QUBO or TSP).
       Using '.mat' (MATLAB format) is highly efficient for storing numerical matrices and 
       allows interoperability with other scientific computing tools. For QUBO, we store 
       the 'Q' matrix. For TSP, we store the distance matrix 'D'.
    2. We default to '.pkl' (Pickle) for any other problem or if the user requests it. 
       Pickle is a native Python serialization format that can store complex class structures 
       and arbitrarily nested data without needing to write custom parsers for each new 
       problem type (like Knapsack, MaxCut, etc.).
       
    Args:
        problem: The optimization problem instance (e.g., QuboProblem, TspProblem).
        filepath (str): The destination file path.
    """
    _, ext = os.path.splitext(filepath)
    ext = ext.lower()
    
    if ext == '.mat':
        # Extract the underlying data structure depending on the problem type
        # QUBO uses Q, TSP uses D. 
        data_dict = {}
        if hasattr(problem, 'Q'):
            data_dict['Q'] = problem.Q
            data_dict['problem_type'] = 'QUBO'
        elif hasattr(problem, 'D'):
            data_dict['D'] = problem.D
            data_dict['problem_type'] = 'TSP'
        else:
            raise ValueError(f"The problem provided does not have a recognizable matrix (Q or D) "
                             f"to save as {ext}. Please use .pkl instead.")
        
        scipy.io.savemat(filepath, data_dict)
    else:
        # Fallback to general pickle serialization for arbitrary Python objects
        with open(filepath, 'wb') as f:
            pickle.dump(problem, f)

def load_problem(filepath: str, problem_class=None):
    """
    Load an optimization problem instance from a file.
    
    Choices justified:
    1. For '.mat', we read the matrix and use the provided `problem_class` to reconstruct 
       the object. Without the class, we wouldn't know which problem wrapper to instantiate.
       This keeps data decoupled from the logic.
    2. For '.pkl', we just unpickle the object directly. This restores the exact Python 
       object state, including its class methods and properties, making it extremely convenient
       for generic Python workflows.
       
    Args:
        filepath (str): The source file path.
        problem_class (class, optional): The class constructor (e.g., QuboProblem) needed 
            if loading from a '.mat' file. Ignored for '.pkl'.
            
    Returns:
        The instantiated problem object.
    """
    _, ext = os.path.splitext(filepath)
    ext = ext.lower()
    
    if ext == '.mat':
        if problem_class is None:
            raise ValueError("Loading a .mat file requires providing the problem_class "
                             "(e.g., QuboProblem or TspProblem) to instantiate the object.")
        data_dict = scipy.io.loadmat(filepath)
        
        # We attempt to dynamically pass the reconstructed matrix to the problem class.
        # Check which key was saved
        if 'Q' in data_dict:
            return problem_class(data_dict['Q'])
        elif 'D' in data_dict:
            return problem_class(data_dict['D'])
        else:
            raise ValueError("The .mat file does not contain a recognized matrix ('Q' or 'D').")
    else:
        with open(filepath, 'rb') as f:
            return pickle.load(f)
