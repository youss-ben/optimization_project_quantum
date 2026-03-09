# Optimization Project Quantum

**Authors:**
- BENADDI Youssef
- BENDAVID Maxime

## Project Structure

This project is organized into the following directories and files to separate problems, solvers, utilities, data, and tests effectively:

* **`problems/`**: Stores each optimization problem in a dedicated file (e.g., `problem_name.py`). It also contains `converter.py`, which is used to convert problems from one format or type to another.
* **`solvers/`**: Contains the implementations for both classical and quantum solvers. The classical solvers include Exhaustive Search, Local Search, and Random Search.
* **`utils/`**: Used for utility functions that are shared across the project. 
  * `data_loaders/`: For loading data from files.
  * `data_backups/`: For saving and backing up data.
  * `display_methods/`: For displaying results or complex graphs.
* **`notebooks/`**: Stores Jupyter notebooks used to generate, comment, and analyze results during lab sessions. `Lab-session1` is located here.
* **`data/`**: Stores the data you want to save, such as instances that will be used during the project.
* **`tests/`**: Contains unit tests to test the most critical parts of the code to ensure functionality and robustness. [More info on unit tests](https://docs.python.org/3/library/unittest.html).
* **`requirements.txt`**: Lists the Python packages used during the project. You can install all dependencies easily using `pip install -r requirements.txt`. [More info on requirements files](https://pip.pypa.io/en/stable/reference/requirements-file-format/).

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
