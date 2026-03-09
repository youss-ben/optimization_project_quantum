import numpy as np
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

    @classmethod
    def generate_random_instance(cls, n=10, weight_range=(1, 20),
                                  profit_range=(1, 50), capacity_ratio=0.5,
                                  correlation="uncorrelated",
                                  distribution="uniform", seed=None):
        """
        Generate a random 0-1 Knapsack instance with configurable parameters.

        Args:
            n (int): Number of items. More items → larger search space (2^n)
                and harder instances.
            weight_range (tuple): (min, max) bounds for item weights.
                Controls the heterogeneity of items; a wider range produces
                items with very different "sizes", affecting packing difficulty.
            profit_range (tuple): (min, max) bounds for item profits (used only
                in "uncorrelated" mode; ignored when correlation is active,
                since profits are derived from weights).
            capacity_ratio (float): Knapsack capacity as a fraction of total
                item weight, in (0, 1). A ratio of ~0.5 forces roughly half the
                items to fit, which is known to produce the hardest instances
                (Pisinger, 2005). Ratios near 0 or 1 are trivially easy.
            correlation (str): Relationship between weights and profits,
                following classical knapsack benchmark families:
                - "uncorrelated": weights and profits are independent random
                  variables → easiest for greedy / branch-and-bound.
                - "weakly_correlated": profit = weight + noise (±20% of weight
                  range). Introduces mild weight-profit dependency, making
                  greedy heuristics less effective.
                - "strongly_correlated": profit = weight + constant (= range/10).
                  This is the hardest family for dynamic programming because
                  all items have a similar profit-to-weight ratio, neutralizing
                  the greedy criterion.
            distribution (str): How raw weight values are sampled.
                - "uniform": even spread across weight_range.
                - "normal": Gaussian centered at midpoint with σ = range/6,
                  clipped to bounds; yields items clustered around average size.
            seed (int or None): RNG seed for reproducibility.

        Returns:
            KnapsackProblem: A new randomly generated knapsack instance.

        Raises:
            ValueError: If distribution or correlation is invalid.
        """
        rng = np.random.default_rng(seed)

        w_lo, w_hi = weight_range
        p_lo, p_hi = profit_range

        # --- Generate item weights based on the chosen distribution ---
        if distribution == "uniform":
            # Uniform: all weight values equally likely within the range
            weights = rng.uniform(w_lo, w_hi, size=n)

        elif distribution == "normal":
            # Normal: items cluster around the average weight.
            # σ = range/6 ensures ~99.7% of raw values lie within bounds (3σ rule);
            # clipping guarantees strict adherence.
            mu = (w_lo + w_hi) / 2
            sigma = (w_hi - w_lo) / 6
            weights = rng.normal(mu, sigma, size=n)
            weights = np.clip(weights, w_lo, w_hi)

        else:
            raise ValueError(
                f"Unknown distribution '{distribution}'. "
                "Choose from 'uniform' or 'normal'."
            )

        # --- Derive profits based on correlation type ---
        if correlation == "uncorrelated":
            # Profits are independent of weights: standard random benchmark.
            if distribution == "uniform":
                profits = rng.uniform(p_lo, p_hi, size=n)
            else:
                mu_p = (p_lo + p_hi) / 2
                sigma_p = (p_hi - p_lo) / 6
                profits = rng.normal(mu_p, sigma_p, size=n)
                profits = np.clip(profits, p_lo, p_hi)

        elif correlation == "weakly_correlated":
            # profit ≈ weight + noise.  The noise amplitude is ±20% of the
            # weight range, enough to break a perfect linear relationship
            # while keeping a moderate trend.  This makes ratio-based greedy
            # heuristics partially effective but not optimal.
            noise_amp = 0.2 * (w_hi - w_lo)
            noise = rng.uniform(-noise_amp, noise_amp, size=n)
            profits = weights + noise
            # Ensure all profits are strictly positive (negative profit is meaningless)
            profits = np.maximum(profits, 1.0)

        elif correlation == "strongly_correlated":
            # profit = weight + constant.  The constant is range/10, a standard
            # choice (Martello & Toth, 1990). Because all items have nearly the
            # same profit-to-weight ratio, the greedy ordering gives almost no
            # useful guidance, making these instances particularly challenging
            # for both exact and heuristic solvers.
            constant = (w_hi - w_lo) / 10
            profits = weights + constant

        else:
            raise ValueError(
                f"Unknown correlation '{correlation}'. "
                "Choose from 'uncorrelated', 'weakly_correlated', or 'strongly_correlated'."
            )

        # --- Set the knapsack capacity ---
        # Capacity = capacity_ratio × total_weight.  A ratio of 0.5 yields the
        # most constrained (and typically hardest) instances, since roughly half
        # of the items can fit and the solver must choose carefully.
        total_weight = float(np.sum(weights))
        capacity = capacity_ratio * total_weight

        # Build the items list as (weight, profit) tuples
        items = [(float(w), float(p)) for w, p in zip(weights, profits)]

        return cls(items, capacity)
