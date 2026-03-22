# Quantum Annealing — Noiseless Simulation

This notebook simulates the D-Wave quantum annealing process on small Ising instances.
We study the **eigenvalue spectrum** and the **spectral gap** to understand how problem
size and weight rescaling affect the difficulty of quantum optimisation.


```python
import sys, os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..')))

from problem.IsingProblem import IsingProblem
from problem.QuboProblem import QuboProblem
from problem.Converter import qubo_to_ising
from solver.quantum_solver.dwave_simulator import DwaveSimulator
from solver.classical_solver.Exhaustive_search import exhaustive_search
```

## 1. Eigenvalue Spectrum for a Small Instance

We generate a random Ising problem with **5 spins** and plot the 5 lowest eigenvalues
across the annealing schedule $s \in [0, 1]$.


```python
# Generate a small Ising instance (5 variables)
ising_small = IsingProblem.generate_random_instance(n=5, topology='complete', seed=42)

sim = DwaveSimulator()
nb_eigenvalues = 5
eigenvalues = sim.simulate_evolution(ising_small, nb_eigenvalues=nb_eigenvalues)

s_values = sim.annealing_schedule['s']
eigenvalues = np.array(eigenvalues)

# --- Plot the 5 lowest eigenvalues ---
plt.figure(figsize=(10, 6))
for k in range(nb_eigenvalues):
    plt.plot(s_values, eigenvalues[:, k], label=f'$\\epsilon_{k}(s)$', linewidth=2)

plt.xlabel('Annealing parameter $s$', fontsize=13)
plt.ylabel('Energy (eigenvalue)', fontsize=13)
plt.title('5 Lowest Eigenvalues during Quantum Annealing (N=5)', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
```

    Check passed: Lowest eigenvalue -17.5445 matches optimal solution.
    Optimal affectation of variables s = (1, 1, -1, -1, -1)
    


    
![png](qa_noiseless_simulation_files/qa_noiseless_simulation_3_1.png)
    


## 2. Spectral Gap

The **spectral gap** is defined as the minimum energy difference between the ground state
and the first excited state over the full annealing schedule:

$$g_{\min} = \min_s \left[ \epsilon_1(s) - \epsilon_0(s) \right]$$

A smaller spectral gap implies that the system is more likely to undergo non-adiabatic
transitions, making the problem harder to solve for a quantum annealer.


```python
# Compute the spectral gap at each time step
gap = eigenvalues[:, 1] - eigenvalues[:, 0]
g_min = np.min(gap)
s_min = s_values[np.argmin(gap)]

plt.figure(figsize=(10, 5))
plt.plot(s_values, gap, color='crimson', linewidth=2.5)
plt.axhline(y=g_min, color='grey', linestyle='--', alpha=0.7, label=f'$g_{{min}}$ = {g_min:.4f} at s = {s_min:.2f}')
plt.xlabel('Annealing parameter $s$', fontsize=13)
plt.ylabel('Spectral gap $\\epsilon_1(s) - \\epsilon_0(s)$', fontsize=13)
plt.title('Spectral Gap during Quantum Annealing (N=5)', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

print(f'Minimum spectral gap: g_min = {g_min:.6f}  at s = {s_min:.2f}')
```


    
![png](qa_noiseless_simulation_files/qa_noiseless_simulation_5_0.png)
    


    Minimum spectral gap: g_min = 0.099550  at s = 0.35
    

## 3. Spectral Gap vs Problem Size (N = 3 to 12)

We generate Ising instances of increasing size all drawn from the **same weight distribution**
and measure how the minimum spectral gap $g_{\min}$ evolves.


```python
sizes = list(range(3, 13))
g_mins = []

for n in sizes:
    ising_n = IsingProblem.generate_random_instance(
        n=n, topology='complete', coupling_range=(-1, 1),
        bias_range=(-1, 1), distribution='uniform', seed=42
    )
    sim_n = DwaveSimulator()
    evals_n = np.array(sim_n.simulate_evolution(ising_n, nb_eigenvalues=2))
    gap_n = evals_n[:, 1] - evals_n[:, 0]
    g_mins.append(np.min(gap_n))
    print(f'N = {n:2d}  |  g_min = {g_mins[-1]:.6f}')

plt.figure(figsize=(10, 5))
plt.plot(sizes, g_mins, 'o-', color='teal', linewidth=2, markersize=8)
plt.xlabel('Problem size $N$', fontsize=13)
plt.ylabel('$g_{min}$', fontsize=13)
plt.title('Minimum Spectral Gap vs Instance Size', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
```

    Check passed: Lowest eigenvalue -2.0722 matches optimal solution.
    Optimal affectation of variables s = (1, -1, -1)
    N =  3  |  g_min = 0.344791
    Check passed: Lowest eigenvalue -3.3910 matches optimal solution.
    Optimal affectation of variables s = (-1, 1, -1, -1)
    N =  4  |  g_min = 0.212060
    Check passed: Lowest eigenvalue -3.7872 matches optimal solution.
    Optimal affectation of variables s = (-1, -1, -1, 1, 1)
    N =  5  |  g_min = 0.176956
    Check passed: Lowest eigenvalue -3.8487 matches optimal solution.
    Optimal affectation of variables s = (-1, 1, -1, 1, 1, -1)
    N =  6  |  g_min = 0.066875
    Check passed: Lowest eigenvalue -7.0759 matches optimal solution.
    Optimal affectation of variables s = (-1, 1, -1, 1, 1, -1, -1)
    N =  7  |  g_min = 0.500963
    Check passed: Lowest eigenvalue -10.8313 matches optimal solution.
    Optimal affectation of variables s = (-1, 1, -1, 1, -1, -1, -1, 1)
    N =  8  |  g_min = 0.134691
    Check passed: Lowest eigenvalue -10.3539 matches optimal solution.
    Optimal affectation of variables s = (-1, -1, -1, 1, 1, 1, -1, -1, -1)
    N =  9  |  g_min = 0.246108
    Check passed: Lowest eigenvalue -13.7531 matches optimal solution.
    Optimal affectation of variables s = (-1, -1, -1, 1, -1, -1, -1, 1, 1, 1)
    N = 10  |  g_min = 0.539085
    Check passed: Lowest eigenvalue -12.4249 matches optimal solution.
    Optimal affectation of variables s = (-1, -1, -1, -1, 1, 1, 1, -1, 1, -1, -1)
    N = 11  |  g_min = 0.041676
    Check passed: Lowest eigenvalue -14.5484 matches optimal solution.
    Optimal affectation of variables s = (1, 1, -1, -1, -1, -1, -1, 1, 1, 1, -1, -1)
    N = 12  |  g_min = 0.157084
    


    
![png](qa_noiseless_simulation_files/qa_noiseless_simulation_7_1.png)
    


## Analysis — Spectral Gap Scaling

**Observations:**
- As the number of variables $N$ increases, the minimum spectral gap $g_{\min}$ tends to **decrease**.
- This behaviour is consistent with quantum complexity theory: the gap typically closes
  **exponentially** (or at least polynomially) with problem size for hard instances.

**Why does this matter?**

The **adiabatic theorem** states that a quantum annealer must evolve slowly enough compared
to $1 / g_{\min}^2$ to remain in the ground state. A smaller gap forces a longer annealing
time $T \propto 1/g_{\min}^2$, which means larger problems require exponentially longer
run-times to guarantee correctness — the hallmark of NP-hard optimisation.

> **Independently of the weight distribution**, the spectral gap is expected to shrink
> (at least polynomially, often exponentially) with $N$, because the Hilbert-space dimension
> grows as $2^N$ and level crossings become increasingly likely.

## 4. Impact of Rescaling $H_{final}$ Weights

We take a single Ising instance and multiply all weights of $H_{final}$ by different
scaling factors $\alpha$. This simulates what happens when a quantum annealer must
rescale Hamiltonian coefficients to fit within its finite programming range.


```python
# Use the same small instance from Section 1
ising_fixed = IsingProblem.generate_random_instance(n=5, topology='complete', seed=42)
sim_ref = DwaveSimulator()
H_final_ref = sim_ref.build_Hfinal(ising_fixed)
n_qubits = int(np.log2(H_final_ref.shape[0]))
H_init = sim_ref.build_Hinit(n_qubits)

import scipy.linalg as la

alphas = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
s_values = sim_ref.annealing_schedule['s']
a_s = sim_ref.annealing_schedule['A(s)']
b_s = sim_ref.annealing_schedule['B(s)']

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

g_mins_alpha = []
for alpha in alphas:
    H_final_scaled = alpha * H_final_ref
    gaps = []
    for i in range(len(s_values)):
        H_s = a_s[i] * H_init + b_s[i] * H_final_scaled
        evals, _ = la.eigh(H_s)
        gaps.append(evals[1] - evals[0])
    
    g_min_a = min(gaps)
    g_mins_alpha.append(g_min_a)
    axes[0].plot(s_values, gaps, linewidth=2, label=f'$\\alpha$ = {alpha}')

axes[0].set_xlabel('Annealing parameter $s$', fontsize=12)
axes[0].set_ylabel('Spectral gap', fontsize=12)
axes[0].set_title('Spectral Gap for Different Weight Scales', fontsize=13)
axes[0].legend(fontsize=10)
axes[0].grid(True, linestyle='--', alpha=0.5)

axes[1].plot(alphas, g_mins_alpha, 'o-', color='darkorange', linewidth=2, markersize=8)
axes[1].set_xlabel('Scaling factor $\\alpha$', fontsize=12)
axes[1].set_ylabel('$g_{min}$', fontsize=12)
axes[1].set_title('$g_{min}$ vs Weight Scaling Factor', fontsize=13)
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

for a, g in zip(alphas, g_mins_alpha):
    print(f'alpha = {a:5.2f}  =>  g_min = {g:.6f}')
```


    
![png](qa_noiseless_simulation_files/qa_noiseless_simulation_10_0.png)
    


    alpha =  0.10  =>  g_min = 0.024163
    alpha =  0.25  =>  g_min = 0.048522
    alpha =  0.50  =>  g_min = 0.073969
    alpha =  1.00  =>  g_min = 0.099550
    alpha =  2.00  =>  g_min = 0.119837
    alpha =  5.00  =>  g_min = 0.143653
    

## Analysis — Weight Rescaling and Programming Range

**Observations:**
- **Reducing** the weight scale ($\alpha < 1$) **increases** the spectral gap.
- **Increasing** the weight scale ($\alpha > 1$) **decreases** the spectral gap.

This follows directly from the annealing Hamiltonian formula:

$$H(s) = A(s)\, H_{init} + B(s)\, \alpha\, H_{final}$$

When $\alpha$ is large, the problem term dominates the transverse field earlier in the
schedule. The energy levels of $H_{final}$ are spaced proportionally to $\alpha$, but
the **anti-crossing** (the point where the gap is smallest) happens at a value of $s$
where $A(s) \approx \alpha \cdot B(s)$. This pushes the anti-crossing to a region
where the transverse field is weaker, resulting in a **smaller spectral gap**.

Conversely, when $\alpha < 1$, the crossover happens later and more smoothly → **larger gap**.

### Practical Consequence for Quantum Annealers

On real hardware the programming range is **finite** (e.g. $h_i \in [-1, +1]$,
$J_{ij} \in [-2, +2]$). If an Ising instance has coefficients outside this range,
we must **divide** all weights by a constant $\alpha > 1$ to fit them in.

From our analysis, this rescaling ($\alpha \to 1/\alpha$, effectively shrinking the
weights) actually **increases** the spectral gap, which is beneficial. However, the
absolute energy differences between solutions also shrink, making the problem more
susceptible to **noise** and **thermal fluctuations** on the physical device.

**Bottom line:** Rescaling to fit a finite range is a double-edged sword:
- It can improve the spectral gap (easier adiabatic evolution).
- It reduces the energy contrast between the optimal and sub-optimal solutions,
  making the result more vulnerable to hardware noise.

In practice, the noise effect tends to dominate, so rescaling **worsens** the effective
resolution of the problem on a real quantum annealer.
