import os
import pickle

from utils.data_backup import save_problem, load_problem  # noqa: uses absolute import to match project convention


def save_qubo_pool(pool, directory):
    """
    Save a list of QuboProblem instances as individual .pkl files.

    Args:
        pool (list): List of QuboProblem instances.
        directory (str): Target directory (created if it doesn't exist).
    """
    os.makedirs(directory, exist_ok=True)
    for i, problem in enumerate(pool):
        filepath = os.path.join(directory, f"qubo_instance_{i}.pkl")
        save_problem(problem, filepath)


def load_qubo_pool(directory):
    """
    Load all QuboProblem .pkl files from a directory, sorted by filename.

    Args:
        directory (str): Source directory containing .pkl files.

    Returns:
        list: List of QuboProblem instances.
    """
    files = sorted([f for f in os.listdir(directory) if f.endswith('.pkl')])
    pool = []
    for f in files:
        filepath = os.path.join(directory, f)
        pool.append(load_problem(filepath))
    return pool


def save_benchmark_results(results_dict, filepath):
    """
    Persist the full benchmark results dictionary as a pickle file.

    Args:
        results_dict (dict): Arbitrary results dictionary.
        filepath (str): Destination .pkl path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(results_dict, f)


def load_benchmark_results(filepath):
    """
    Load a previously saved benchmark results dictionary.

    Args:
        filepath (str): Source .pkl path.

    Returns:
        dict: The restored results dictionary.
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)
