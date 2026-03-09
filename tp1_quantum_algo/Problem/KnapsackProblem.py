from itertools import product


class KnapsackProblem:
    """0-1 Knapsack: max sum(x_i * p_i)  s.t.  sum(x_i * w_i) < W."""

    def __init__(self, items: list, capacity: float):
        self.items    = items      # [(weight, profit), ...]
        self.capacity = capacity

    def is_feasible(self, solution: dict) -> bool:
        return sum(solution.get(f'x{i}', 0) * w
                   for i, (w, _) in enumerate(self.items)) < self.capacity

    def eval(self, solution: dict):
        if not self.is_feasible(solution):
            return float('-inf')
        return sum(solution.get(f'x{i}', 0) * p
                   for i, (_, p) in enumerate(self.items))

    def generate_complete_search_space(self):
        n    = len(self.items)
        keys = [f'x{i}' for i in range(n)]
        for vals in product([0, 1], repeat=n):
            yield dict(zip(keys, vals))
