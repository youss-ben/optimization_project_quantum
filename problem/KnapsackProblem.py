from itertools import product


class KnapsackProblem:
    """
    Representation of the 0-1 Knapsack Problem.

    The objective is to maximize the cumulative profit: sum(x_i * p_i)
    subject to the weight constraint: sum(x_i * w_i) < W, where x_i ∈ {0,1}.
    """

    def __init__(self, items: list, capacity: float):
        """
        Initialize the 0-1 Knapsack instance.

        Args:
            items (list of tuple): A list of tuples, where each element is
                formatted as (weight, profit) for the respective item.
            capacity (float): The maximum allowed weight capacity of the knapsack.
        """
        self.items    = items      # [(weight, profit), ...]
        self.capacity = capacity

    def is_feasible(self, solution: dict) -> bool:
        """
        Check if a given selection of items respects the knapsack capacity limit.

        Args:
            solution (dict): A mapping of variable names (e.g., 'x0') to a binary
                selection status (1 if included, 0 if excluded).

        Returns:
            bool: True if the total weight is strictly below the capacity, False otherwise.
        """
        return sum(solution.get(f'x{i}', 0) * w
                   for i, (w, _) in enumerate(self.items)) < self.capacity

    def eval(self, solution: dict):
        """
        Evaluate the total profit derived from a selected subset of items.

        Calculates the profit if the solution is feasible. If the solution
        exceeds the maximum capacity, it is severely penalized.

        Args:
            solution (dict): A mapping of item variables to their inclusion binary state.

        Returns:
            float: Total aggregated profit, or float('-inf') if constraints are violated.
        """
        if not self.is_feasible(solution):
            return float('-inf')
        return sum(solution.get(f'x{i}', 0) * p
                   for i, (_, p) in enumerate(self.items))

    def generate_complete_search_space(self):
        """
        Generator yielding the entire configuration domain for all item selections.

        Iterates over the hypercube {0, 1}^n, where n is the total number of items.

        Yields:
            dict: The dictionary evaluating 'x0', ..., 'x_{n-1}' to a binary state.
        """
        n    = len(self.items)
        keys = [f'x{i}' for i in range(n)]
        
        for vals in product([0, 1], repeat=n):
            yield dict(zip(keys, vals))
