import unittest
from qiskit import QuantumCircuit
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from problem.IsingProblem import IsingProblem
from solver.quantum_solver.qaoa_solver.qaoa_mixers import add_ising_mixer_ham, add_ising_problem_ham

class TestQAOAMixers(unittest.TestCase):
    def test_add_ising_mixer_ham(self):
        # Initialize test variables
        n = 3
        qc = QuantumCircuit(n)
        ising_problem = None  # The standard mixer doesn't strictly depend on the problem instance
        
        # Call the function
        qc_returned, params = add_ising_mixer_ham(qc, ising_problem, n)
        
        # Check that exactly one parameter (beta) was returned
        self.assertEqual(len(params), 1)
        self.assertEqual(params[0].name, 'β')
        
        # Check that exactly n gates were added to the circuit
        self.assertEqual(len(qc_returned.data), n)
        
        # Check that the added gates are indeed 'rx' gates
        for instruction in qc_returned.data:
            self.assertEqual(instruction.operation.name, 'rx')

    def test_add_ising_problem_ham(self):    
        # Create a simple 2-qubit Ising problem: 1.5*s0 - 2.0*s0*s1
        problem = IsingProblem("1.5*s0 - 2.0*s0*s1")
        n = 2
        qc = QuantumCircuit(n)
        
        # Call the function
        qc_returned, params = add_ising_problem_ham(qc, problem, n)
        
        # Check that exactly one parameter (gamma) was returned
        self.assertEqual(len(params), 1)
        self.assertEqual(params[0].name, 'γ')
        
        # Check the types of gates added to the circuit
        gate_names = [instruction.operation.name for instruction in qc_returned.data]
        
        # We expect one 'rz' gate for the linear term and one 'rzz' gate for the quadratic term
        self.assertIn('rz', gate_names)
        self.assertIn('rzz', gate_names)
        self.assertEqual(len(gate_names), 2)

if __name__ == '__main__':
    unittest.main()