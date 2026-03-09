import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from itertools import permutations


class TspProblem:
    """TSP: min total tour distance."""

    def __init__(self, dist_matrix):
        self.D = np.array(dist_matrix, dtype=float)
        self.n = self.D.shape[0]

    def eval(self, solution: list) -> float:
        tour  = list(solution)
        total = sum(self.D[tour[i], tour[i+1]] for i in range(len(tour)-1))
        total += self.D[tour[-1], tour[0]]
        return total

    def display_solution(self, solution: list, pos=None):
        G_tour = nx.DiGraph()
        G_tour.add_nodes_from(range(self.n))
        tour = list(solution)
        for i in range(len(tour)-1):
            G_tour.add_edge(tour[i], tour[i+1],
                            weight=round(self.D[tour[i], tour[i+1]], 2))
        G_tour.add_edge(tour[-1], tour[0],
                        weight=round(self.D[tour[-1], tour[0]], 2))
        if pos is None:
            pos = nx.spring_layout(G_tour, seed=42)
        plt.figure()
        nx.draw(G_tour, pos, with_labels=True, node_color='lightyellow',
                edge_color='steelblue', node_size=600,
                arrows=True, arrowsize=20)
        nx.draw_networkx_edge_labels(
            G_tour, pos, edge_labels=nx.get_edge_attributes(G_tour, 'weight'))
        plt.title(f'TSP Tour  (total={self.eval(solution):.2f})')
        plt.show()

    def generate_complete_search_space(self):
        for perm in permutations(range(1, self.n)):
            yield [0] + list(perm)
