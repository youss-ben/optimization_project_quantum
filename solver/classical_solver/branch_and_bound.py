class Node:
    """
    Represents a state in the Branch and Bound search tree.
    
    Attributes:
        level (int): The current depth in the search tree. This corresponds to the index of the item
                     being considered (after sorting by profit-to-weight ratio). 
                     Level -1 is the root node (no items considered yet).
        profit (float): Total accumulated profit from items selected so far in this branch.
        weight (float): Total accumulated weight of items selected so far.
        bound (float): The optimistic upper bound on the maximum profit achievable from this node.
                       If this bound is worse than or equal to the best known solution (max_profit),
                       the branch is pruned.
        selection (dict): A dictionary recording the decisions made so far. It maps the original item
                          index (e.g., 'x0', 'x3') to its inclusion status (1 for taken, 0 for not taken).
    """
    def __init__(self, level: int, profit: float, weight: float, bound: float, selection: dict):
        self.level = level
        self.profit = profit
        self.weight = weight
        self.bound = bound
        self.selection = selection


class BranchAndBound:
    """
    A deterministic Branch and Bound solver for the 0-1 Knapsack Problem.
    
    Design Process & Strategy:
    --------------------------
    1. Preprocessing (Sorting):
       To make the upper bound calculation as tight and efficient as possible, items are sorted
       in descending order of their profit-to-weight ratio. This aligns with the Greedy fractional
       knapsack approach, which guarantees the optimal continuous (relaxed) upper bound.

    2. Bounding Function (_calculate_upper_bound):
       At any given node, we evaluate its potential by calculating a continuous upper bound.
       We take the actual profit accumulated so far, and greedily add remaining items strictly
       by their sorted order. If an item fits entirely, its full profit is added. If it doesn't,
       we take a fractional part of it to exactly fill the remaining capacity. Since items are
       indivisible in the 0-1 Knapsack, this fractional profit is strictly greater than or equal
       to any valid integer completion, making it a valid and optimistic upper bound.

    3. Search Strategy (Depth-First Search):
       A Depth-First Search (DFS) is used, facilitated by a stack (LIFO).
       - We start with a dummy root node at level -1.
       - At each level, we branch into two possibilities for the current item: 
         a) exclude it (0), b) include it (1).
       - DFS quickly plunges into the tree to find valid, full solutions. Finding a good solution
         early (incumbent) allows later branches to be ruthlessly pruned if their upper bound
         isn't strictly better than this incumbent.
       - A node is only expanded if its calculated upper bound > the best known profit. Let's prune
         suboptimal or infeasible branches early.
    """

    def __init__(self, problem):
        """
        Initialize the Branch and Bound solver with a KnapsackProblem instance.
        
        Args:
            problem (KnapsackProblem): The knapsack problem instance containing items and capacity.
        """
        self.problem = problem
        self.capacity = problem.capacity
        # We need to map sorted items back to their original 'x{i}' variable names.
        # self.sorted_items will store: (original_index, (weight, profit))
        self.sorted_items = self._sort_items_by_ratio()
        
    def _sort_items_by_ratio(self) -> list:
        """
        Sort items by their profit-to-weight ratio in descending order.
        
        This ordering gives the greedy relaxation the best configuration to yield a tight bound.
        We preserve the original index so that the final solution dictionary has the correct keys.

        Returns:
            list: A list of tuples (original_index, (weight, profit)) sorted by profit/weight.
        """
        # items are assumed to be [(w0, p0), (w1, p1), ...]
        indexed_items = list(enumerate(self.problem.items))
        
        # Sort by profit / weight, descending.
        # Handling edge case where weight might be 0 to avoid division by zero
        # If weight is 0, its ratio is effectively infinite.
        indexed_items.sort(
            key=lambda x: (x[1][1] / x[1][0] if x[1][0] > 0 else float('inf')),
            reverse=True
        )
        return indexed_items

    def _calculate_upper_bound(self, node_profit: float, node_weight: float, next_level: int) -> float:
        """
        Compute the fractional over-estimation (upper bound) of profit for a subtree.
        
        Args:
            node_profit (float): Accumulated actual profit up to the current node.
            node_weight (float): Accumulated actual weight up to the current node.
            next_level (int): The index in `self.sorted_items` of the first item yet to be decided.
            
        Returns:
            float: The optimistic upper bound. If the node weight exceeds capacity, it returns 0.
        """
        # Base case: if the node is already overweight, it's infeasible. Bound is 0.
        if node_weight >= self.capacity:
            return 0.0

        bound_profit = node_profit
        current_weight = node_weight
        n = len(self.sorted_items)

        # Greedily add remaining items by full value until one doesn't fit
        i = next_level
        while i < n and current_weight + self.sorted_items[i][1][0] <= self.capacity:
            current_weight += self.sorted_items[i][1][0]
            bound_profit += self.sorted_items[i][1][1] # Add full profit
            i += 1

        # If there's still capacity left and we haven't reached the end of items,
        # add the fractional part of the current item.
        if i < n:
            remaining_capacity = self.capacity - current_weight
            fractional_profit = self.sorted_items[i][1][1] * (remaining_capacity / self.sorted_items[i][1][0])
            bound_profit += fractional_profit

        return bound_profit

    def solve(self):
        """
        Execute the Branch and Bound algorithm to find the optimal item selection.

        Returns:
            tuple: (best_profit, best_selection_dict)
                   best_profit: Float, the max profit achievable.
                   best_selection_dict: A dictionary mapping all 'x{i}' to 0 or 1.
        """
        # Start timer or initialization
        n = len(self.problem.items)
        if n == 0:
            return 0.0, {}

        # The stack will hold nodes to be explored.
        # Start with a dummy root node at level -1 with 0 profit and weight.
        stack = []
        root = Node(level=-1, profit=0.0, weight=0.0, bound=0.0, selection={})
        root.bound = self._calculate_upper_bound(0.0, 0.0, 0)
        stack.append(root)

        max_profit = 0.0
        best_solution = {f'x{i}': 0 for i in range(n)} # Default is all zeroes

        while stack:
            current_node = stack.pop()

            # Optional early pruning: if this node's bound is worse than our best known profit, discard.
            if current_node.bound <= max_profit:
                continue

            # The next item to consider is at current.level + 1 in the sorted array
            next_level = current_node.level + 1
            if next_level == n:
                continue # Reached leaf node

            orig_idx, (item_weight, item_profit) = self.sorted_items[next_level]

            # --- Branch 1: Include the next item (x_i = 1) ---
            inc_weight = current_node.weight + item_weight
            inc_profit = current_node.profit + item_profit
            
            # Check feasibility for the inclusion branch
            if inc_weight <= self.capacity:
                inc_selection = current_node.selection.copy()
                inc_selection[f'x{orig_idx}'] = 1

                # Update the incumbent best solution if we found a strictly better valid state
                if inc_profit > max_profit:
                    max_profit = inc_profit
                    # Update best_solution
                    best_solution = inc_selection.copy()

                # Calculate optimistic bound for the subtree
                inc_bound = self._calculate_upper_bound(inc_profit, inc_weight, next_level + 1)
                
                # Only explore this branch further if the bound is promising
                if inc_bound > max_profit:
                    stack.append(Node(next_level, inc_profit, inc_weight, inc_bound, inc_selection))

            # --- Branch 2: Exclude the next item (x_i = 0) ---
            exc_weight = current_node.weight
            exc_profit = current_node.profit
            exc_selection = current_node.selection.copy()
            exc_selection[f'x{orig_idx}'] = 0
            
            # Calculate optimistic bound for the exclusion branch
            exc_bound = self._calculate_upper_bound(exc_profit, exc_weight, next_level + 1)
            
            # Only explore if the bound is strictly better than the incumbent
            if exc_bound > max_profit:
                stack.append(Node(next_level, exc_profit, exc_weight, exc_bound, exc_selection))

        # We need to guarantee that the final returned dictionary contains ALL items (x0, ..., xn-1).
        final_solution = {f'x{i}': best_solution.get(f'x{i}', 0) for i in range(n)}
        
        return max_profit, final_solution


class BranchAndBoundQUBO:
    """
    Branch and Bound solver for the Quadratic Unconstrained Binary Optimization (QUBO) problem.
    """
    def __init__(self, problem):
        self.problem = problem
        self.Q = problem.Q
        self.n = self.Q.shape[0]

    def _lower_bound(self, current_idx, current_selection):
        """
        Calculates an optimistic lower bound for minimization.
        """
        bound = 0.0
        # fixed part
        for i in range(current_idx):
            if current_selection[f'x{i}'] == 1:
                bound += self.Q[i, i]
                for j in range(i + 1, current_idx):
                    if current_selection[f'x{j}'] == 1:
                        bound += self.Q[i, j]
                        
        # unfixed part linear contribution
        for i in range(current_idx, self.n):
            c_i = self.Q[i, i]
            for j in range(current_idx):
                if current_selection[f'x{j}'] == 1:
                    c_i += self.Q[j, i] if j < i else self.Q[i, j]
            if c_i < 0:
                bound += c_i
                
        # unfixed part quadratic contribution
        for i in range(current_idx, self.n):
            for j in range(i + 1, self.n):
                if self.Q[i, j] < 0:
                    bound += self.Q[i, j]
                    
        return bound

    def solve(self, maximize=False):
        # We assume minimization for QUBO
        best_cost = float('inf')
        best_solution = None
        
        stack = []
        stack.append({'level': -1, 'selection': {}})
        
        while stack:
            node = stack.pop()
            next_level = node['level'] + 1
            
            if next_level == self.n:
                cost = self.problem.eval(node['selection'])
                if cost < best_cost:
                    best_cost = cost
                    best_solution = node['selection'].copy()
                continue
                
            # Compute bounds for both branches
            sel_0 = node['selection'].copy()
            sel_0[f'x{next_level}'] = 0
            bound_0 = self._lower_bound(next_level + 1, sel_0)
            
            sel_1 = node['selection'].copy()
            sel_1[f'x{next_level}'] = 1
            bound_1 = self._lower_bound(next_level + 1, sel_1)
            
            # Since DFS uses a stack, we push the worse branch first
            if bound_0 < bound_1:
                if bound_1 < best_cost:
                    stack.append({'level': next_level, 'selection': sel_1})
                if bound_0 < best_cost:
                    stack.append({'level': next_level, 'selection': sel_0})
            else:
                if bound_0 < best_cost:
                    stack.append({'level': next_level, 'selection': sel_0})
                if bound_1 < best_cost:
                    stack.append({'level': next_level, 'selection': sel_1})
                    
        return best_solution, best_cost
