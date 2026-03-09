import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from itertools import permutations


class TspProblem:
    """
    Representation of the Traveling Salesperson Problem (TSP).

    The objective is to find the shortest possible route that visits each
    node (city) exactly once and returns to the origin node.
    """

    def __init__(self, dist_matrix):
        """
        Initialize the TSP problem instance.

        Args:
            dist_matrix (list or numpy.ndarray): A 2D square matrix where 
                the element at [i, j] represents the distance from city i to city j.
        """
        self.D = np.array(dist_matrix, dtype=float)
        self.n = self.D.shape[0]

    def eval(self, solution: list) -> float:
        """
        Evaluate the total distance of a given tour.

        Args:
            solution (list): A list of integer indices representing the sequence
                of visited cities.

        Returns:
            float: The aggregate distance of the specified tour.
        """
        tour = list(solution)
        
        # Calculate the path distance between consecutive cities
        total = sum(self.D[tour[i], tour[i+1]] for i in range(len(tour)-1))
        
        # Add the cost to return to the starting city
        total += self.D[tour[-1], tour[0]]
        
        return total

    def display_solution(self, solution: list, pos=None):
        """
        Visualize the given TSP tour using a directed graph.

        Args:
            solution (list): A valid route of city indices.
            pos (dict, optional): Precomputed positions for the nodes. 
                Defaults to a spring layout if not provided.
        """
        G_tour = nx.DiGraph()
        G_tour.add_nodes_from(range(self.n))
        tour = list(solution)
        
        # Add edges corresponding to the tour path
        for i in range(len(tour)-1):
            G_tour.add_edge(tour[i], tour[i+1], weight=round(self.D[tour[i], tour[i+1]], 2))
        G_tour.add_edge(tour[-1], tour[0], weight=round(self.D[tour[-1], tour[0]], 2))
        
        # Generate layout if not provided
        if pos is None:
            pos = nx.spring_layout(G_tour, seed=42)
            
        plt.figure()
        nx.draw(G_tour, pos, with_labels=True, node_color='lightyellow',
                edge_color='steelblue', node_size=600, arrows=True, arrowsize=20)
        nx.draw_networkx_edge_labels(
            G_tour, pos, edge_labels=nx.get_edge_attributes(G_tour, 'weight'))
        plt.title(f'TSP Tour (total={self.eval(solution):.2f})')
        plt.show()

    def generate_complete_search_space(self):
        """
        Generator for all possible valid TSP tours.

        Fixes the starting node at 0 to eliminate circular permutations, 
        and yields permutations for the remaining nodes.

        Yields:
            list: A valid tour starting with the first node (0).
        """
        for perm in permutations(range(1, self.n)):
            yield [0] + list(perm)
