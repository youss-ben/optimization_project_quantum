# Optimization Project Quantum

**Authors:**
- BENADDI Youssef
- BENDAVID Maxime

## Project Structure

This project is organized into the following directories and files to separate problems, solvers, utilities, data, and tests effectively:

* **`problem/`**: Stores optimization problems in dedicated files.
  * Problems: `IsingProblem.py`, `KnapsackProblem.py`, `MaxCutProblem.py`, `QuboProblem.py`, `TspProblem.py`.
  * `Converter.py`: Used to convert problems between different formats (e.g., QUBO to Ising).
* **`solver/`**: Contains implementations for classical and quantum solvers.
  * **`classical_solver/`**:
    * `Exhaustive_search.py`: Brute-force approach for ground truth.
    * `Local_search.py` & `Random_search.py`: Heuristic approaches.
    * `branch_and_bound.py`: Efficiently explores the search space.
    * `gradient_descent.py`: Optimization using derivatives.
    * `simulated_annealing.py`: Probabilistic technique for global optimization.
  * **`quantum_solver/`**:
    * `dwave_simulator.py`: Interface for D-Wave quantum annealers.
    * `qaoa_solver/`: Quantum Approximate Optimization Algorithm implementations, including `qaoa_mixers.py`.
* **`utils/`**: Shared utility functions.
  * `data_loaders/`: Methods for importing problem instances.
  * `data_backup/`: Tools for saving and versioning data.
  * `display_methods/`: Visualization tools for results and graphs.
* **`notebooks/`**: Jupyter notebooks for experimentation and analysis (e.g., Lab sessions).
* **`data/`**: Storage for problem instances and saved results.
* **`tests/`**: Unit tests to ensure code reliability and correctness.
* **`requirements.txt`**: Lists all Python dependencies required for the project.

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd optimization_project_quantum
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   Make sure you have Python installed. Then, run the following command to install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
