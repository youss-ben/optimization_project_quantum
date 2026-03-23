# Quantum Solutions for Optimization Problems

**Authors:**
- BENADDI Youssef
- BENDAVID Maxime

## Project Overview

This project explores various approaches to solving NP-hard optimization problems, specifically focusing on comparing classical heuristic methods with quantum optimization algorithms. The repository contains implementations of classic NP-hard problems (like Knapsack, TSP, MaxCut) and maps them to QUBO (Quadratic Unconstrained Binary Optimization) or Ising formulations, which can then be solved using classical techniques (Simulated Annealing, Branch and Bound) or simulated quantum techniques (QAOA, Quantum Annealing).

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
* **`notebooks/`**: Jupyter notebooks for experimentation, benchmark analysis, and quantum noise simulations.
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

## Usage Example

Below is a brief example of how to formulate a Knapsack problem and solve it using Branch and Bound:

```python
from problem.KnapsackProblem import KnapsackProblem
from solver.classical_solver.branch_and_bound import BranchAndBound

# Generate a random instance of the Knapsack problem
knapsack = KnapsackProblem.generate_random_instance(
    n=10, 
    weight_range=(10, 50), 
    profit_range=(10, 100), 
    capacity_ratio=0.5
)

# Solve using the exact Branch and Bound method
solver = BranchAndBound(knapsack)
best_profit, best_selection = solver.solve()

print(f"Optimal Profit: {best_profit}")
print(f"Items Selected (binary mask): {best_selection}")
```

To solve it using Simulated Annealing, you must map it to a QUBO/Ising formulation first:

```python
from problem.Converter import Converter
from solver.classical_solver.simulated_annealing import SimulatedAnnealing

# Convert Knapsack to QUBO problem
qubo_problem = Converter.knapsack_to_qubo(knapsack, penalty=100)

# Solve using simulated annealing
sa_solver = SimulatedAnnealing(qubo_problem, t_initial=100.0, cooling_rate=0.99, n_iter=1000)
best_state, best_energy = sa_solver.solve()
```

## Key Findings

Through our benchmarking and simulations available in the `notebooks/` directory, we established the following key insights:

### Simulated Annealing (SA) Benchmarks
- We evaluated SA performance on QUBO instances up to size $N=200$. We verified that our simulated annealing parameters are solid and converge reliably in these spaces.
- When comparing a **single long run** versus **multiple short runs** under a fixed total iteration budget, we found that executing multiple short runs with diverse starting points generally provides more robust performance and avoids local minima traps better than a single continuous cooling schedule.

### Noiseless Quantum Annealing Simulation
- Our study on the **spectral gap** across problem sizes ($N=3$ to $12$) revealed significant volatility driven by the specific energy landscape of the randomly generated instances, alongside the general macroscopic shrinking dictated by quantum complexity theory.
- We computationally demonstrated that **rescaling weights** to compress them into finite hardware programming limits ($\alpha < 1$) strictly **decreases** the spectral gap. This makes the requisite adiabatic evolution exponentially slower and renders the physical system far more vulnerable to thermal noise and non-adiabatic transitions.

## Testing

To run the full suite of unit tests, ensure the virtual environment is activated and use the built-in `unittest` discover module:

```bash
python -m unittest discover tests/
```
