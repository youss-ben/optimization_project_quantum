# Simulated Annealing Benchmark: Single Long Run vs. Multiple Short Runs

## Research Question
Given a **fixed total computational budget** (total number of SA inner-loop iterations), is it more resource-efficient to:
- **Strategy A**: Run SA **once** with all iterations concentrated in a single long run?
- **Strategy B**: Run SA **multiple times** with fewer iterations per run, and keep the global best?

We build a rigorous benchmarking protocol with 5 challenging QUBO instances and draw statistically-grounded conclusions.


```python
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), '..')))

from problem.QuboProblem import QuboProblem
from solver.classical_solver.simulated_annealing import (
    simulated_annealing_qubo, exponential_cooling
)
from utils.display_methods import (
    plot_convergence_check,
    plot_single_vs_multi_comparison,
    plot_budget_scaling
)
from utils.data_loaders import (
    save_qubo_pool, load_qubo_pool,
    save_benchmark_results, load_benchmark_results
)

print("All imports successful.")
```

    All imports successful.
    

## 1. Creating the Instance Pool

We generate a pool of **5 different QUBO instances** with size $N = 200$ and density $= 0.8$.

**Why N=200?** From the `sa_parameters_analysis` notebook we know that N=250 with density=0.8 already challenges the SA algorithm. N=200 is large enough to prevent convergence with moderate parameters, while keeping execution time manageable for repeated benchmarking.

Each instance uses a **different random seed** so they represent distinct optimization landscapes.


```python
# Parameters for instance generation
N = 200                  # Problem size (large enough to prevent SA convergence)
DENSITY = 0.8            # Dense interaction graph
WEIGHT_RANGE = (-10, 10) # Coefficient bounds
NUM_INSTANCES = 5        # Pool size
INSTANCE_SEEDS = [42, 123, 256, 789, 1024]  # Reproducible, distinct landscapes

# Generate the pool
qubo_pool = []
instance_labels = []

for i, seed in enumerate(INSTANCE_SEEDS):
    qubo = QuboProblem.generate_random_instance(
        n=N, weight_range=WEIGHT_RANGE, density=DENSITY,
        distribution="uniform", seed=seed
    )
    qubo_pool.append(qubo)
    instance_labels.append(f"Instance {i+1}\n(seed={seed})")
    print(f"Generated Instance {i+1}: N={N}, density={DENSITY}, seed={seed}")

# Save the pool for reproducibility
save_qubo_pool(qubo_pool, os.path.join('..', 'data', 'benchmark_pool'))
print(f"\nPool of {NUM_INSTANCES} QUBO instances saved.")
```

    Generated Instance 1: N=200, density=0.8, seed=42
    Generated Instance 2: N=200, density=0.8, seed=123
    Generated Instance 3: N=200, density=0.8, seed=256
    Generated Instance 4: N=200, density=0.8, seed=789
    Generated Instance 5: N=200, density=0.8, seed=1024
    
    Pool of 5 QUBO instances saved.
    

## 2. Convergence Check — Proving SA Does Not Converge

Before benchmarking, we verify that SA with moderate parameters **does not consistently converge** to the same solution. We run SA 20 times per instance (each with a different random seed) using fixed moderate parameters, and plot the distribution of the best costs found.

**If the algorithm had converged**, all runs would yield nearly identical costs (very low standard deviation). **High variance** proves the heuristic has not converged, making the benchmark question meaningful.


```python
# Convergence check parameters — deliberately moderate to show non-convergence
CONVERGENCE_RUNS = 20
CONV_INITIAL_TEMP = 100.0
CONV_DECREASING_FACTOR = 0.95
CONV_NUM_FIXED_STEPS = N * 2   # 400 steps per temperature plateau
CONV_STOPPING_THRESHOLD = 0.1

convergence_results = {}

for i, (qubo, label) in enumerate(zip(qubo_pool, instance_labels)):
    costs = []
    for run in range(CONVERGENCE_RUNS):
        _, best_cost = simulated_annealing_qubo(
            qubo,
            initial_temp=CONV_INITIAL_TEMP,
            decreasing_factor=CONV_DECREASING_FACTOR,
            num_fixed_steps=CONV_NUM_FIXED_STEPS,
            stopping_threshold=CONV_STOPPING_THRESHOLD,
            seed=None  # Different random initialization each run
        )
        costs.append(best_cost)
    convergence_results[label] = costs
    std = np.std(costs)
    print(f"{label.replace(chr(10), ' ')}: mean={np.mean(costs):.2f}, std={std:.2f}")

# Visualize with box-plots
plot_convergence_check(
    convergence_results,
    title=f"SA Convergence Check — {CONVERGENCE_RUNS} runs per instance (N={N})"
)

print("\n→ The non-zero standard deviations confirm that SA does NOT converge ")
print("  with these parameters, validating our benchmark setup.")
```

    Instance 1 (seed=42): mean=-4484.13, std=6.23
    Instance 2 (seed=123): mean=-4372.52, std=12.81
    Instance 3 (seed=256): mean=-4511.05, std=7.23
    Instance 4 (seed=789): mean=-4192.54, std=14.23
    Instance 5 (seed=1024): mean=-3615.96, std=10.42
    


    
![png](benchmark_sa_files/benchmark_sa_5_1.png)
    


    
    → The non-zero standard deviations confirm that SA does NOT converge 
      with these parameters, validating our benchmark setup.
    

## 3. Benchmark Protocol

### Fair comparison via fixed total iteration budget

The total number of SA inner-loop iterations is approximately:
$$\text{Total iterations} \approx \text{num\_fixed\_steps} \times \text{num\_cooling\_steps}$$

where `num_cooling_steps` depends on `initial_temp`, `decreasing_factor`, and `stopping_threshold`.

To ensure fairness, we **fix the SA parameters** (`initial_temp`, `decreasing_factor`, `stopping_threshold`) and vary only `num_fixed_steps`:

| Strategy | `num_fixed_steps` | Number of runs | Comment |
|----------|------------------|----------------|----------|
| **A** (Single Long Run) | `B` | 1 | One long annealing |
| **B** (Multiple Short Runs) | `B / K` | `K` | K shorter annealings, keep global best |

Both strategies perform the same total number of inner-loop iterations.

We test budgets `B ∈ {500, 1000, 2000, 5000}` and `K ∈ {1, 5, 10, 20}`, repeating each configuration **10 times** to compute statistics.


```python
# Benchmark parameters
SA_INITIAL_TEMP = 100.0
SA_DECREASING_FACTOR = 0.95
SA_STOPPING_THRESHOLD = 0.1
NUM_TRIALS = 10           # Repetitions for statistical robustness

BUDGETS = [500, 1000, 2000, 5000]  # Total num_fixed_steps budget
K_VALUES = [1, 5, 10, 20]          # K=1 is Strategy A (single run)

def run_strategy(qubo, budget, K, num_trials):
    """
    Run Strategy A (K=1) or Strategy B (K>1).

    Returns a list of `num_trials` best costs and a list of wall-clock times.
    """
    steps_per_run = max(1, budget // K)
    trial_costs = []
    trial_times = []

    for _ in range(num_trials):
        start = time.time()
        global_best_cost = float('inf')

        for _ in range(K):
            _, cost = simulated_annealing_qubo(
                qubo,
                initial_temp=SA_INITIAL_TEMP,
                decreasing_factor=SA_DECREASING_FACTOR,
                num_fixed_steps=steps_per_run,
                stopping_threshold=SA_STOPPING_THRESHOLD,
                seed=None
            )
            if cost < global_best_cost:
                global_best_cost = cost

        elapsed = time.time() - start
        trial_costs.append(global_best_cost)
        trial_times.append(elapsed)

    return trial_costs, trial_times

print("Benchmark function defined.")
```

    Benchmark function defined.
    


```python
# Execute the full benchmark
all_results = {}  # {budget: {K: {label: {'costs': [...], 'times': [...]}}}}

total_configs = len(BUDGETS) * len(K_VALUES) * NUM_INSTANCES
current = 0

for budget in BUDGETS:
    all_results[budget] = {}
    for K in K_VALUES:
        all_results[budget][K] = {}
        for label, qubo in zip(instance_labels, qubo_pool):
            current += 1
            print(f"[{current}/{total_configs}] Budget={budget}, K={K}, {label.replace(chr(10), ' ')}...",
                  end=' ', flush=True)

            costs, times = run_strategy(qubo, budget, K, NUM_TRIALS)
            all_results[budget][K][label] = {
                'costs': costs,
                'times': times
            }
            print(f"mean_cost={np.mean(costs):.2f}, std={np.std(costs):.2f}, "
                  f"mean_time={np.mean(times):.4f}s")

# Save results
save_benchmark_results(all_results, os.path.join('..', 'data', 'benchmark_results.pkl'))
print("\nBenchmark complete. Results saved.")
```

    [1/80] Budget=500, K=1, Instance 1 (seed=42)... mean_cost=-4488.08, std=4.98, mean_time=0.2285s
    [2/80] Budget=500, K=1, Instance 2 (seed=123)... mean_cost=-4374.02, std=12.46, mean_time=0.2436s
    [3/80] Budget=500, K=1, Instance 3 (seed=256)... mean_cost=-4509.61, std=8.51, mean_time=0.2508s
    [4/80] Budget=500, K=1, Instance 4 (seed=789)... mean_cost=-4189.49, std=12.87, mean_time=0.2278s
    [5/80] Budget=500, K=1, Instance 5 (seed=1024)... mean_cost=-3622.04, std=7.49, mean_time=0.2226s
    [6/80] Budget=500, K=5, Instance 1 (seed=42)... mean_cost=-4488.20, std=4.89, mean_time=0.3915s
    [7/80] Budget=500, K=5, Instance 2 (seed=123)... mean_cost=-4376.36, std=6.44, mean_time=0.2582s
    [8/80] Budget=500, K=5, Instance 3 (seed=256)... mean_cost=-4516.24, std=3.50, mean_time=0.8782s
    [9/80] Budget=500, K=5, Instance 4 (seed=789)... mean_cost=-4204.26, std=8.65, mean_time=0.2452s
    [10/80] Budget=500, K=5, Instance 5 (seed=1024)... mean_cost=-3621.44, std=6.06, mean_time=0.2332s
    [11/80] Budget=500, K=10, Instance 1 (seed=42)... mean_cost=-4489.09, std=1.82, mean_time=0.2332s
    [12/80] Budget=500, K=10, Instance 2 (seed=123)... mean_cost=-4379.68, std=3.52, mean_time=0.2354s
    [13/80] Budget=500, K=10, Instance 3 (seed=256)... mean_cost=-4514.01, std=7.04, mean_time=0.2450s
    [14/80] Budget=500, K=10, Instance 4 (seed=789)... mean_cost=-4201.07, std=7.26, mean_time=0.3711s
    [15/80] Budget=500, K=10, Instance 5 (seed=1024)... mean_cost=-3621.36, std=4.61, mean_time=0.2329s
    [16/80] Budget=500, K=20, Instance 1 (seed=42)... mean_cost=-4488.69, std=4.58, mean_time=0.6253s
    [17/80] Budget=500, K=20, Instance 2 (seed=123)... mean_cost=-4374.40, std=6.92, mean_time=0.5738s
    [18/80] Budget=500, K=20, Instance 3 (seed=256)... mean_cost=-4514.95, std=6.02, mean_time=0.3078s
    [19/80] Budget=500, K=20, Instance 4 (seed=789)... mean_cost=-4191.20, std=10.64, mean_time=0.2385s
    [20/80] Budget=500, K=20, Instance 5 (seed=1024)... mean_cost=-3621.33, std=4.90, mean_time=0.2568s
    [21/80] Budget=1000, K=1, Instance 1 (seed=42)... mean_cost=-4488.86, std=2.49, mean_time=0.4929s
    [22/80] Budget=1000, K=1, Instance 2 (seed=123)... mean_cost=-4376.75, std=10.14, mean_time=0.4544s
    [23/80] Budget=1000, K=1, Instance 3 (seed=256)... mean_cost=-4516.22, std=4.17, mean_time=0.4495s
    [24/80] Budget=1000, K=1, Instance 4 (seed=789)... mean_cost=-4198.44, std=11.27, mean_time=0.4808s
    [25/80] Budget=1000, K=1, Instance 5 (seed=1024)... mean_cost=-3623.23, std=5.46, mean_time=0.5012s
    [26/80] Budget=1000, K=5, Instance 1 (seed=42)... mean_cost=-4490.91, std=1.83, mean_time=0.4459s
    [27/80] Budget=1000, K=5, Instance 2 (seed=123)... mean_cost=-4381.82, std=0.00, mean_time=0.5039s
    [28/80] Budget=1000, K=5, Instance 3 (seed=256)... mean_cost=-4516.80, std=3.21, mean_time=0.5174s
    [29/80] Budget=1000, K=5, Instance 4 (seed=789)... mean_cost=-4207.79, std=8.83, mean_time=0.4798s
    [30/80] Budget=1000, K=5, Instance 5 (seed=1024)... mean_cost=-3621.10, std=3.78, mean_time=0.4594s
    [31/80] Budget=1000, K=10, Instance 1 (seed=42)... mean_cost=-4489.91, std=2.83, mean_time=0.4436s
    [32/80] Budget=1000, K=10, Instance 2 (seed=123)... mean_cost=-4380.67, std=3.45, mean_time=0.4379s
    [33/80] Budget=1000, K=10, Instance 3 (seed=256)... mean_cost=-4516.50, std=3.18, mean_time=0.4890s
    [34/80] Budget=1000, K=10, Instance 4 (seed=789)... mean_cost=-4206.05, std=9.65, mean_time=0.5005s
    [35/80] Budget=1000, K=10, Instance 5 (seed=1024)... mean_cost=-3626.09, std=3.69, mean_time=0.4728s
    [36/80] Budget=1000, K=20, Instance 1 (seed=42)... mean_cost=-4490.53, std=1.39, mean_time=0.4759s
    [37/80] Budget=1000, K=20, Instance 2 (seed=123)... mean_cost=-4381.61, std=0.64, mean_time=0.4802s
    [38/80] Budget=1000, K=20, Instance 3 (seed=256)... mean_cost=-4517.61, std=4.08, mean_time=0.4701s
    [39/80] Budget=1000, K=20, Instance 4 (seed=789)... mean_cost=-4209.13, std=5.57, mean_time=0.4622s
    [40/80] Budget=1000, K=20, Instance 5 (seed=1024)... mean_cost=-3621.03, std=5.57, mean_time=0.4524s
    [41/80] Budget=2000, K=1, Instance 1 (seed=42)... mean_cost=-4489.35, std=2.58, mean_time=0.8679s
    [42/80] Budget=2000, K=1, Instance 2 (seed=123)... mean_cost=-4381.82, std=0.00, mean_time=0.9212s
    [43/80] Budget=2000, K=1, Instance 3 (seed=256)... mean_cost=-4515.45, std=2.98, mean_time=0.8774s
    [44/80] Budget=2000, K=1, Instance 4 (seed=789)... mean_cost=-4198.79, std=11.25, mean_time=0.9590s
    [45/80] Budget=2000, K=1, Instance 5 (seed=1024)... mean_cost=-3626.76, std=4.20, mean_time=0.9597s
    [46/80] Budget=2000, K=5, Instance 1 (seed=42)... mean_cost=-4491.80, std=0.46, mean_time=0.9423s
    [47/80] Budget=2000, K=5, Instance 2 (seed=123)... mean_cost=-4381.82, std=0.00, mean_time=0.9889s
    [48/80] Budget=2000, K=5, Instance 3 (seed=256)... mean_cost=-4518.99, std=4.34, mean_time=1.0158s
    [49/80] Budget=2000, K=5, Instance 4 (seed=789)... mean_cost=-4212.16, std=0.59, mean_time=0.9376s
    [50/80] Budget=2000, K=5, Instance 5 (seed=1024)... mean_cost=-3626.45, std=4.40, mean_time=0.9616s
    [51/80] Budget=2000, K=10, Instance 1 (seed=42)... mean_cost=-4491.23, std=1.40, mean_time=0.9817s
    [52/80] Budget=2000, K=10, Instance 2 (seed=123)... mean_cost=-4381.82, std=0.00, mean_time=0.9075s
    [53/80] Budget=2000, K=10, Instance 3 (seed=256)... mean_cost=-4523.62, std=3.45, mean_time=0.9063s
    [54/80] Budget=2000, K=10, Instance 4 (seed=789)... mean_cost=-4212.16, std=0.59, mean_time=0.9166s
    [55/80] Budget=2000, K=10, Instance 5 (seed=1024)... mean_cost=-3627.42, std=3.97, mean_time=0.9396s
    [56/80] Budget=2000, K=20, Instance 1 (seed=42)... mean_cost=-4491.62, std=0.67, mean_time=0.9108s
    [57/80] Budget=2000, K=20, Instance 2 (seed=123)... mean_cost=-4381.82, std=0.00, mean_time=0.8927s
    [58/80] Budget=2000, K=20, Instance 3 (seed=256)... mean_cost=-4518.81, std=4.38, mean_time=0.9421s
    [59/80] Budget=2000, K=20, Instance 4 (seed=789)... mean_cost=-4211.77, std=0.90, mean_time=0.9721s
    [60/80] Budget=2000, K=20, Instance 5 (seed=1024)... mean_cost=-3629.12, std=3.74, mean_time=0.9297s
    [61/80] Budget=5000, K=1, Instance 1 (seed=42)... mean_cost=-4490.25, std=2.26, mean_time=4.2791s
    [62/80] Budget=5000, K=1, Instance 2 (seed=123)... mean_cost=-4381.82, std=0.00, mean_time=3.7657s
    [63/80] Budget=5000, K=1, Instance 3 (seed=256)... mean_cost=-4519.32, std=3.70, mean_time=3.4951s
    [64/80] Budget=5000, K=1, Instance 4 (seed=789)... mean_cost=-4206.39, std=9.23, mean_time=2.8358s
    [65/80] Budget=5000, K=1, Instance 5 (seed=1024)... mean_cost=-3627.81, std=3.20, mean_time=2.1942s
    [66/80] Budget=5000, K=5, Instance 1 (seed=42)... mean_cost=-4491.85, std=0.48, mean_time=2.1594s
    [67/80] Budget=5000, K=5, Instance 2 (seed=123)... mean_cost=-4381.82, std=0.00, mean_time=2.5023s
    [68/80] Budget=5000, K=5, Instance 3 (seed=256)... mean_cost=-4522.05, std=4.02, mean_time=2.1696s
    [69/80] Budget=5000, K=5, Instance 4 (seed=789)... mean_cost=-4212.36, std=0.00, mean_time=2.1789s
    [70/80] Budget=5000, K=5, Instance 5 (seed=1024)... mean_cost=-3630.15, std=3.09, mean_time=2.1929s
    [71/80] Budget=5000, K=10, Instance 1 (seed=42)... mean_cost=-4492.01, std=0.27, mean_time=2.1540s
    [72/80] Budget=5000, K=10, Instance 2 (seed=123)... mean_cost=-4381.82, std=0.00, mean_time=2.1712s
    [73/80] Budget=5000, K=10, Instance 3 (seed=256)... mean_cost=-4522.05, std=4.03, mean_time=2.1342s
    [74/80] Budget=5000, K=10, Instance 4 (seed=789)... mean_cost=-4212.36, std=0.00, mean_time=2.1466s
    [75/80] Budget=5000, K=10, Instance 5 (seed=1024)... mean_cost=-3628.00, std=3.90, mean_time=2.1586s
    [76/80] Budget=5000, K=20, Instance 1 (seed=42)... mean_cost=-4492.01, std=0.27, mean_time=2.1411s
    [77/80] Budget=5000, K=20, Instance 2 (seed=123)... mean_cost=-4381.82, std=0.00, mean_time=2.1466s
    [78/80] Budget=5000, K=20, Instance 3 (seed=256)... mean_cost=-4522.88, std=3.77, mean_time=2.2720s
    [79/80] Budget=5000, K=20, Instance 4 (seed=789)... mean_cost=-4212.36, std=0.00, mean_time=2.2101s
    [80/80] Budget=5000, K=20, Instance 5 (seed=1024)... mean_cost=-3628.33, std=3.61, mean_time=2.2527s
    
    Benchmark complete. Results saved.
    

## 4. Results Analysis


```python
# Build a summary table
rows = []
for budget in BUDGETS:
    for K in K_VALUES:
        for label in instance_labels:
            data = all_results[budget][K][label]
            costs = data['costs']
            times = data['times']
            rows.append({
                'Budget (B)': budget,
                'Num Runs (K)': K,
                'Steps/Run': max(1, budget // K),
                'Instance': label.replace('\n', ' '),
                'Mean Cost': np.mean(costs),
                'Std Cost': np.std(costs),
                'Mean Time (s)': np.mean(times),
            })

df_results = pd.DataFrame(rows)
display(df_results.style.format({
    'Mean Cost': '{:.2f}',
    'Std Cost': '{:.2f}',
    'Mean Time (s)': '{:.4f}'
}).background_gradient(subset=['Mean Cost'], cmap='RdYlGn'))
```


<style type="text/css">
#T_ab57c_row0_col4, #T_ab57c_row5_col4 {
  background-color: #b91326;
  color: #f1f1f1;
}
#T_ab57c_row1_col4, #T_ab57c_row16_col4 {
  background-color: #ea5739;
  color: #f1f1f1;
}
#T_ab57c_row2_col4 {
  background-color: #ab0626;
  color: #f1f1f1;
}
#T_ab57c_row3_col4, #T_ab57c_row18_col4 {
  background-color: #fed07e;
  color: #000000;
}
#T_ab57c_row4_col4, #T_ab57c_row9_col4, #T_ab57c_row14_col4, #T_ab57c_row19_col4, #T_ab57c_row24_col4, #T_ab57c_row29_col4, #T_ab57c_row39_col4 {
  background-color: #006837;
  color: #f1f1f1;
}
#T_ab57c_row6_col4, #T_ab57c_row21_col4 {
  background-color: #e95538;
  color: #f1f1f1;
}
#T_ab57c_row7_col4, #T_ab57c_row12_col4, #T_ab57c_row17_col4, #T_ab57c_row22_col4, #T_ab57c_row32_col4, #T_ab57c_row42_col4 {
  background-color: #a90426;
  color: #f1f1f1;
}
#T_ab57c_row8_col4, #T_ab57c_row33_col4 {
  background-color: #fec877;
  color: #000000;
}
#T_ab57c_row10_col4, #T_ab57c_row15_col4, #T_ab57c_row20_col4, #T_ab57c_row25_col4, #T_ab57c_row30_col4, #T_ab57c_row35_col4, #T_ab57c_row40_col4, #T_ab57c_row45_col4, #T_ab57c_row50_col4, #T_ab57c_row55_col4, #T_ab57c_row60_col4, #T_ab57c_row65_col4 {
  background-color: #b71126;
  color: #f1f1f1;
}
#T_ab57c_row11_col4, #T_ab57c_row26_col4, #T_ab57c_row31_col4, #T_ab57c_row36_col4, #T_ab57c_row41_col4, #T_ab57c_row46_col4, #T_ab57c_row51_col4, #T_ab57c_row56_col4, #T_ab57c_row61_col4, #T_ab57c_row66_col4, #T_ab57c_row71_col4, #T_ab57c_row76_col4 {
  background-color: #e75337;
  color: #f1f1f1;
}
#T_ab57c_row13_col4 {
  background-color: #feca79;
  color: #000000;
}
#T_ab57c_row23_col4, #T_ab57c_row43_col4 {
  background-color: #fecc7b;
  color: #000000;
}
#T_ab57c_row27_col4, #T_ab57c_row37_col4, #T_ab57c_row47_col4, #T_ab57c_row57_col4, #T_ab57c_row62_col4 {
  background-color: #a70226;
  color: #f1f1f1;
}
#T_ab57c_row28_col4, #T_ab57c_row38_col4, #T_ab57c_row63_col4 {
  background-color: #fdc776;
  color: #000000;
}
#T_ab57c_row34_col4, #T_ab57c_row44_col4, #T_ab57c_row49_col4, #T_ab57c_row54_col4, #T_ab57c_row64_col4, #T_ab57c_row74_col4 {
  background-color: #016a38;
  color: #f1f1f1;
}
#T_ab57c_row48_col4, #T_ab57c_row53_col4, #T_ab57c_row58_col4, #T_ab57c_row68_col4, #T_ab57c_row73_col4, #T_ab57c_row78_col4 {
  background-color: #fdc574;
  color: #000000;
}
#T_ab57c_row52_col4, #T_ab57c_row67_col4, #T_ab57c_row72_col4, #T_ab57c_row77_col4 {
  background-color: #a50026;
  color: #f1f1f1;
}
#T_ab57c_row59_col4, #T_ab57c_row69_col4, #T_ab57c_row79_col4 {
  background-color: #026c39;
  color: #f1f1f1;
}
#T_ab57c_row70_col4, #T_ab57c_row75_col4 {
  background-color: #b50f26;
  color: #f1f1f1;
}
</style>
<table id="T_ab57c">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_ab57c_level0_col0" class="col_heading level0 col0" >Budget (B)</th>
      <th id="T_ab57c_level0_col1" class="col_heading level0 col1" >Num Runs (K)</th>
      <th id="T_ab57c_level0_col2" class="col_heading level0 col2" >Steps/Run</th>
      <th id="T_ab57c_level0_col3" class="col_heading level0 col3" >Instance</th>
      <th id="T_ab57c_level0_col4" class="col_heading level0 col4" >Mean Cost</th>
      <th id="T_ab57c_level0_col5" class="col_heading level0 col5" >Std Cost</th>
      <th id="T_ab57c_level0_col6" class="col_heading level0 col6" >Mean Time (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_ab57c_level0_row0" class="row_heading level0 row0" >0</th>
      <td id="T_ab57c_row0_col0" class="data row0 col0" >500</td>
      <td id="T_ab57c_row0_col1" class="data row0 col1" >1</td>
      <td id="T_ab57c_row0_col2" class="data row0 col2" >500</td>
      <td id="T_ab57c_row0_col3" class="data row0 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row0_col4" class="data row0 col4" >-4488.08</td>
      <td id="T_ab57c_row0_col5" class="data row0 col5" >4.98</td>
      <td id="T_ab57c_row0_col6" class="data row0 col6" >0.2285</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row1" class="row_heading level0 row1" >1</th>
      <td id="T_ab57c_row1_col0" class="data row1 col0" >500</td>
      <td id="T_ab57c_row1_col1" class="data row1 col1" >1</td>
      <td id="T_ab57c_row1_col2" class="data row1 col2" >500</td>
      <td id="T_ab57c_row1_col3" class="data row1 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row1_col4" class="data row1 col4" >-4374.02</td>
      <td id="T_ab57c_row1_col5" class="data row1 col5" >12.46</td>
      <td id="T_ab57c_row1_col6" class="data row1 col6" >0.2436</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row2" class="row_heading level0 row2" >2</th>
      <td id="T_ab57c_row2_col0" class="data row2 col0" >500</td>
      <td id="T_ab57c_row2_col1" class="data row2 col1" >1</td>
      <td id="T_ab57c_row2_col2" class="data row2 col2" >500</td>
      <td id="T_ab57c_row2_col3" class="data row2 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row2_col4" class="data row2 col4" >-4509.61</td>
      <td id="T_ab57c_row2_col5" class="data row2 col5" >8.51</td>
      <td id="T_ab57c_row2_col6" class="data row2 col6" >0.2508</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row3" class="row_heading level0 row3" >3</th>
      <td id="T_ab57c_row3_col0" class="data row3 col0" >500</td>
      <td id="T_ab57c_row3_col1" class="data row3 col1" >1</td>
      <td id="T_ab57c_row3_col2" class="data row3 col2" >500</td>
      <td id="T_ab57c_row3_col3" class="data row3 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row3_col4" class="data row3 col4" >-4189.49</td>
      <td id="T_ab57c_row3_col5" class="data row3 col5" >12.87</td>
      <td id="T_ab57c_row3_col6" class="data row3 col6" >0.2278</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row4" class="row_heading level0 row4" >4</th>
      <td id="T_ab57c_row4_col0" class="data row4 col0" >500</td>
      <td id="T_ab57c_row4_col1" class="data row4 col1" >1</td>
      <td id="T_ab57c_row4_col2" class="data row4 col2" >500</td>
      <td id="T_ab57c_row4_col3" class="data row4 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row4_col4" class="data row4 col4" >-3622.04</td>
      <td id="T_ab57c_row4_col5" class="data row4 col5" >7.49</td>
      <td id="T_ab57c_row4_col6" class="data row4 col6" >0.2226</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row5" class="row_heading level0 row5" >5</th>
      <td id="T_ab57c_row5_col0" class="data row5 col0" >500</td>
      <td id="T_ab57c_row5_col1" class="data row5 col1" >5</td>
      <td id="T_ab57c_row5_col2" class="data row5 col2" >100</td>
      <td id="T_ab57c_row5_col3" class="data row5 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row5_col4" class="data row5 col4" >-4488.20</td>
      <td id="T_ab57c_row5_col5" class="data row5 col5" >4.89</td>
      <td id="T_ab57c_row5_col6" class="data row5 col6" >0.3915</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row6" class="row_heading level0 row6" >6</th>
      <td id="T_ab57c_row6_col0" class="data row6 col0" >500</td>
      <td id="T_ab57c_row6_col1" class="data row6 col1" >5</td>
      <td id="T_ab57c_row6_col2" class="data row6 col2" >100</td>
      <td id="T_ab57c_row6_col3" class="data row6 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row6_col4" class="data row6 col4" >-4376.36</td>
      <td id="T_ab57c_row6_col5" class="data row6 col5" >6.44</td>
      <td id="T_ab57c_row6_col6" class="data row6 col6" >0.2582</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row7" class="row_heading level0 row7" >7</th>
      <td id="T_ab57c_row7_col0" class="data row7 col0" >500</td>
      <td id="T_ab57c_row7_col1" class="data row7 col1" >5</td>
      <td id="T_ab57c_row7_col2" class="data row7 col2" >100</td>
      <td id="T_ab57c_row7_col3" class="data row7 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row7_col4" class="data row7 col4" >-4516.24</td>
      <td id="T_ab57c_row7_col5" class="data row7 col5" >3.50</td>
      <td id="T_ab57c_row7_col6" class="data row7 col6" >0.8782</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row8" class="row_heading level0 row8" >8</th>
      <td id="T_ab57c_row8_col0" class="data row8 col0" >500</td>
      <td id="T_ab57c_row8_col1" class="data row8 col1" >5</td>
      <td id="T_ab57c_row8_col2" class="data row8 col2" >100</td>
      <td id="T_ab57c_row8_col3" class="data row8 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row8_col4" class="data row8 col4" >-4204.26</td>
      <td id="T_ab57c_row8_col5" class="data row8 col5" >8.65</td>
      <td id="T_ab57c_row8_col6" class="data row8 col6" >0.2452</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row9" class="row_heading level0 row9" >9</th>
      <td id="T_ab57c_row9_col0" class="data row9 col0" >500</td>
      <td id="T_ab57c_row9_col1" class="data row9 col1" >5</td>
      <td id="T_ab57c_row9_col2" class="data row9 col2" >100</td>
      <td id="T_ab57c_row9_col3" class="data row9 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row9_col4" class="data row9 col4" >-3621.44</td>
      <td id="T_ab57c_row9_col5" class="data row9 col5" >6.06</td>
      <td id="T_ab57c_row9_col6" class="data row9 col6" >0.2332</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row10" class="row_heading level0 row10" >10</th>
      <td id="T_ab57c_row10_col0" class="data row10 col0" >500</td>
      <td id="T_ab57c_row10_col1" class="data row10 col1" >10</td>
      <td id="T_ab57c_row10_col2" class="data row10 col2" >50</td>
      <td id="T_ab57c_row10_col3" class="data row10 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row10_col4" class="data row10 col4" >-4489.09</td>
      <td id="T_ab57c_row10_col5" class="data row10 col5" >1.82</td>
      <td id="T_ab57c_row10_col6" class="data row10 col6" >0.2332</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row11" class="row_heading level0 row11" >11</th>
      <td id="T_ab57c_row11_col0" class="data row11 col0" >500</td>
      <td id="T_ab57c_row11_col1" class="data row11 col1" >10</td>
      <td id="T_ab57c_row11_col2" class="data row11 col2" >50</td>
      <td id="T_ab57c_row11_col3" class="data row11 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row11_col4" class="data row11 col4" >-4379.68</td>
      <td id="T_ab57c_row11_col5" class="data row11 col5" >3.52</td>
      <td id="T_ab57c_row11_col6" class="data row11 col6" >0.2354</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row12" class="row_heading level0 row12" >12</th>
      <td id="T_ab57c_row12_col0" class="data row12 col0" >500</td>
      <td id="T_ab57c_row12_col1" class="data row12 col1" >10</td>
      <td id="T_ab57c_row12_col2" class="data row12 col2" >50</td>
      <td id="T_ab57c_row12_col3" class="data row12 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row12_col4" class="data row12 col4" >-4514.01</td>
      <td id="T_ab57c_row12_col5" class="data row12 col5" >7.04</td>
      <td id="T_ab57c_row12_col6" class="data row12 col6" >0.2450</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row13" class="row_heading level0 row13" >13</th>
      <td id="T_ab57c_row13_col0" class="data row13 col0" >500</td>
      <td id="T_ab57c_row13_col1" class="data row13 col1" >10</td>
      <td id="T_ab57c_row13_col2" class="data row13 col2" >50</td>
      <td id="T_ab57c_row13_col3" class="data row13 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row13_col4" class="data row13 col4" >-4201.07</td>
      <td id="T_ab57c_row13_col5" class="data row13 col5" >7.26</td>
      <td id="T_ab57c_row13_col6" class="data row13 col6" >0.3711</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row14" class="row_heading level0 row14" >14</th>
      <td id="T_ab57c_row14_col0" class="data row14 col0" >500</td>
      <td id="T_ab57c_row14_col1" class="data row14 col1" >10</td>
      <td id="T_ab57c_row14_col2" class="data row14 col2" >50</td>
      <td id="T_ab57c_row14_col3" class="data row14 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row14_col4" class="data row14 col4" >-3621.36</td>
      <td id="T_ab57c_row14_col5" class="data row14 col5" >4.61</td>
      <td id="T_ab57c_row14_col6" class="data row14 col6" >0.2329</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row15" class="row_heading level0 row15" >15</th>
      <td id="T_ab57c_row15_col0" class="data row15 col0" >500</td>
      <td id="T_ab57c_row15_col1" class="data row15 col1" >20</td>
      <td id="T_ab57c_row15_col2" class="data row15 col2" >25</td>
      <td id="T_ab57c_row15_col3" class="data row15 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row15_col4" class="data row15 col4" >-4488.69</td>
      <td id="T_ab57c_row15_col5" class="data row15 col5" >4.58</td>
      <td id="T_ab57c_row15_col6" class="data row15 col6" >0.6253</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row16" class="row_heading level0 row16" >16</th>
      <td id="T_ab57c_row16_col0" class="data row16 col0" >500</td>
      <td id="T_ab57c_row16_col1" class="data row16 col1" >20</td>
      <td id="T_ab57c_row16_col2" class="data row16 col2" >25</td>
      <td id="T_ab57c_row16_col3" class="data row16 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row16_col4" class="data row16 col4" >-4374.40</td>
      <td id="T_ab57c_row16_col5" class="data row16 col5" >6.92</td>
      <td id="T_ab57c_row16_col6" class="data row16 col6" >0.5738</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row17" class="row_heading level0 row17" >17</th>
      <td id="T_ab57c_row17_col0" class="data row17 col0" >500</td>
      <td id="T_ab57c_row17_col1" class="data row17 col1" >20</td>
      <td id="T_ab57c_row17_col2" class="data row17 col2" >25</td>
      <td id="T_ab57c_row17_col3" class="data row17 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row17_col4" class="data row17 col4" >-4514.95</td>
      <td id="T_ab57c_row17_col5" class="data row17 col5" >6.02</td>
      <td id="T_ab57c_row17_col6" class="data row17 col6" >0.3078</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row18" class="row_heading level0 row18" >18</th>
      <td id="T_ab57c_row18_col0" class="data row18 col0" >500</td>
      <td id="T_ab57c_row18_col1" class="data row18 col1" >20</td>
      <td id="T_ab57c_row18_col2" class="data row18 col2" >25</td>
      <td id="T_ab57c_row18_col3" class="data row18 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row18_col4" class="data row18 col4" >-4191.20</td>
      <td id="T_ab57c_row18_col5" class="data row18 col5" >10.64</td>
      <td id="T_ab57c_row18_col6" class="data row18 col6" >0.2385</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row19" class="row_heading level0 row19" >19</th>
      <td id="T_ab57c_row19_col0" class="data row19 col0" >500</td>
      <td id="T_ab57c_row19_col1" class="data row19 col1" >20</td>
      <td id="T_ab57c_row19_col2" class="data row19 col2" >25</td>
      <td id="T_ab57c_row19_col3" class="data row19 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row19_col4" class="data row19 col4" >-3621.33</td>
      <td id="T_ab57c_row19_col5" class="data row19 col5" >4.90</td>
      <td id="T_ab57c_row19_col6" class="data row19 col6" >0.2568</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row20" class="row_heading level0 row20" >20</th>
      <td id="T_ab57c_row20_col0" class="data row20 col0" >1000</td>
      <td id="T_ab57c_row20_col1" class="data row20 col1" >1</td>
      <td id="T_ab57c_row20_col2" class="data row20 col2" >1000</td>
      <td id="T_ab57c_row20_col3" class="data row20 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row20_col4" class="data row20 col4" >-4488.86</td>
      <td id="T_ab57c_row20_col5" class="data row20 col5" >2.49</td>
      <td id="T_ab57c_row20_col6" class="data row20 col6" >0.4929</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row21" class="row_heading level0 row21" >21</th>
      <td id="T_ab57c_row21_col0" class="data row21 col0" >1000</td>
      <td id="T_ab57c_row21_col1" class="data row21 col1" >1</td>
      <td id="T_ab57c_row21_col2" class="data row21 col2" >1000</td>
      <td id="T_ab57c_row21_col3" class="data row21 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row21_col4" class="data row21 col4" >-4376.75</td>
      <td id="T_ab57c_row21_col5" class="data row21 col5" >10.14</td>
      <td id="T_ab57c_row21_col6" class="data row21 col6" >0.4544</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row22" class="row_heading level0 row22" >22</th>
      <td id="T_ab57c_row22_col0" class="data row22 col0" >1000</td>
      <td id="T_ab57c_row22_col1" class="data row22 col1" >1</td>
      <td id="T_ab57c_row22_col2" class="data row22 col2" >1000</td>
      <td id="T_ab57c_row22_col3" class="data row22 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row22_col4" class="data row22 col4" >-4516.22</td>
      <td id="T_ab57c_row22_col5" class="data row22 col5" >4.17</td>
      <td id="T_ab57c_row22_col6" class="data row22 col6" >0.4495</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row23" class="row_heading level0 row23" >23</th>
      <td id="T_ab57c_row23_col0" class="data row23 col0" >1000</td>
      <td id="T_ab57c_row23_col1" class="data row23 col1" >1</td>
      <td id="T_ab57c_row23_col2" class="data row23 col2" >1000</td>
      <td id="T_ab57c_row23_col3" class="data row23 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row23_col4" class="data row23 col4" >-4198.44</td>
      <td id="T_ab57c_row23_col5" class="data row23 col5" >11.27</td>
      <td id="T_ab57c_row23_col6" class="data row23 col6" >0.4808</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row24" class="row_heading level0 row24" >24</th>
      <td id="T_ab57c_row24_col0" class="data row24 col0" >1000</td>
      <td id="T_ab57c_row24_col1" class="data row24 col1" >1</td>
      <td id="T_ab57c_row24_col2" class="data row24 col2" >1000</td>
      <td id="T_ab57c_row24_col3" class="data row24 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row24_col4" class="data row24 col4" >-3623.23</td>
      <td id="T_ab57c_row24_col5" class="data row24 col5" >5.46</td>
      <td id="T_ab57c_row24_col6" class="data row24 col6" >0.5012</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row25" class="row_heading level0 row25" >25</th>
      <td id="T_ab57c_row25_col0" class="data row25 col0" >1000</td>
      <td id="T_ab57c_row25_col1" class="data row25 col1" >5</td>
      <td id="T_ab57c_row25_col2" class="data row25 col2" >200</td>
      <td id="T_ab57c_row25_col3" class="data row25 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row25_col4" class="data row25 col4" >-4490.91</td>
      <td id="T_ab57c_row25_col5" class="data row25 col5" >1.83</td>
      <td id="T_ab57c_row25_col6" class="data row25 col6" >0.4459</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row26" class="row_heading level0 row26" >26</th>
      <td id="T_ab57c_row26_col0" class="data row26 col0" >1000</td>
      <td id="T_ab57c_row26_col1" class="data row26 col1" >5</td>
      <td id="T_ab57c_row26_col2" class="data row26 col2" >200</td>
      <td id="T_ab57c_row26_col3" class="data row26 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row26_col4" class="data row26 col4" >-4381.82</td>
      <td id="T_ab57c_row26_col5" class="data row26 col5" >0.00</td>
      <td id="T_ab57c_row26_col6" class="data row26 col6" >0.5039</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row27" class="row_heading level0 row27" >27</th>
      <td id="T_ab57c_row27_col0" class="data row27 col0" >1000</td>
      <td id="T_ab57c_row27_col1" class="data row27 col1" >5</td>
      <td id="T_ab57c_row27_col2" class="data row27 col2" >200</td>
      <td id="T_ab57c_row27_col3" class="data row27 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row27_col4" class="data row27 col4" >-4516.80</td>
      <td id="T_ab57c_row27_col5" class="data row27 col5" >3.21</td>
      <td id="T_ab57c_row27_col6" class="data row27 col6" >0.5174</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row28" class="row_heading level0 row28" >28</th>
      <td id="T_ab57c_row28_col0" class="data row28 col0" >1000</td>
      <td id="T_ab57c_row28_col1" class="data row28 col1" >5</td>
      <td id="T_ab57c_row28_col2" class="data row28 col2" >200</td>
      <td id="T_ab57c_row28_col3" class="data row28 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row28_col4" class="data row28 col4" >-4207.79</td>
      <td id="T_ab57c_row28_col5" class="data row28 col5" >8.83</td>
      <td id="T_ab57c_row28_col6" class="data row28 col6" >0.4798</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row29" class="row_heading level0 row29" >29</th>
      <td id="T_ab57c_row29_col0" class="data row29 col0" >1000</td>
      <td id="T_ab57c_row29_col1" class="data row29 col1" >5</td>
      <td id="T_ab57c_row29_col2" class="data row29 col2" >200</td>
      <td id="T_ab57c_row29_col3" class="data row29 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row29_col4" class="data row29 col4" >-3621.10</td>
      <td id="T_ab57c_row29_col5" class="data row29 col5" >3.78</td>
      <td id="T_ab57c_row29_col6" class="data row29 col6" >0.4594</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row30" class="row_heading level0 row30" >30</th>
      <td id="T_ab57c_row30_col0" class="data row30 col0" >1000</td>
      <td id="T_ab57c_row30_col1" class="data row30 col1" >10</td>
      <td id="T_ab57c_row30_col2" class="data row30 col2" >100</td>
      <td id="T_ab57c_row30_col3" class="data row30 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row30_col4" class="data row30 col4" >-4489.91</td>
      <td id="T_ab57c_row30_col5" class="data row30 col5" >2.83</td>
      <td id="T_ab57c_row30_col6" class="data row30 col6" >0.4436</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row31" class="row_heading level0 row31" >31</th>
      <td id="T_ab57c_row31_col0" class="data row31 col0" >1000</td>
      <td id="T_ab57c_row31_col1" class="data row31 col1" >10</td>
      <td id="T_ab57c_row31_col2" class="data row31 col2" >100</td>
      <td id="T_ab57c_row31_col3" class="data row31 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row31_col4" class="data row31 col4" >-4380.67</td>
      <td id="T_ab57c_row31_col5" class="data row31 col5" >3.45</td>
      <td id="T_ab57c_row31_col6" class="data row31 col6" >0.4379</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row32" class="row_heading level0 row32" >32</th>
      <td id="T_ab57c_row32_col0" class="data row32 col0" >1000</td>
      <td id="T_ab57c_row32_col1" class="data row32 col1" >10</td>
      <td id="T_ab57c_row32_col2" class="data row32 col2" >100</td>
      <td id="T_ab57c_row32_col3" class="data row32 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row32_col4" class="data row32 col4" >-4516.50</td>
      <td id="T_ab57c_row32_col5" class="data row32 col5" >3.18</td>
      <td id="T_ab57c_row32_col6" class="data row32 col6" >0.4890</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row33" class="row_heading level0 row33" >33</th>
      <td id="T_ab57c_row33_col0" class="data row33 col0" >1000</td>
      <td id="T_ab57c_row33_col1" class="data row33 col1" >10</td>
      <td id="T_ab57c_row33_col2" class="data row33 col2" >100</td>
      <td id="T_ab57c_row33_col3" class="data row33 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row33_col4" class="data row33 col4" >-4206.05</td>
      <td id="T_ab57c_row33_col5" class="data row33 col5" >9.65</td>
      <td id="T_ab57c_row33_col6" class="data row33 col6" >0.5005</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row34" class="row_heading level0 row34" >34</th>
      <td id="T_ab57c_row34_col0" class="data row34 col0" >1000</td>
      <td id="T_ab57c_row34_col1" class="data row34 col1" >10</td>
      <td id="T_ab57c_row34_col2" class="data row34 col2" >100</td>
      <td id="T_ab57c_row34_col3" class="data row34 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row34_col4" class="data row34 col4" >-3626.09</td>
      <td id="T_ab57c_row34_col5" class="data row34 col5" >3.69</td>
      <td id="T_ab57c_row34_col6" class="data row34 col6" >0.4728</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row35" class="row_heading level0 row35" >35</th>
      <td id="T_ab57c_row35_col0" class="data row35 col0" >1000</td>
      <td id="T_ab57c_row35_col1" class="data row35 col1" >20</td>
      <td id="T_ab57c_row35_col2" class="data row35 col2" >50</td>
      <td id="T_ab57c_row35_col3" class="data row35 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row35_col4" class="data row35 col4" >-4490.53</td>
      <td id="T_ab57c_row35_col5" class="data row35 col5" >1.39</td>
      <td id="T_ab57c_row35_col6" class="data row35 col6" >0.4759</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row36" class="row_heading level0 row36" >36</th>
      <td id="T_ab57c_row36_col0" class="data row36 col0" >1000</td>
      <td id="T_ab57c_row36_col1" class="data row36 col1" >20</td>
      <td id="T_ab57c_row36_col2" class="data row36 col2" >50</td>
      <td id="T_ab57c_row36_col3" class="data row36 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row36_col4" class="data row36 col4" >-4381.61</td>
      <td id="T_ab57c_row36_col5" class="data row36 col5" >0.64</td>
      <td id="T_ab57c_row36_col6" class="data row36 col6" >0.4802</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row37" class="row_heading level0 row37" >37</th>
      <td id="T_ab57c_row37_col0" class="data row37 col0" >1000</td>
      <td id="T_ab57c_row37_col1" class="data row37 col1" >20</td>
      <td id="T_ab57c_row37_col2" class="data row37 col2" >50</td>
      <td id="T_ab57c_row37_col3" class="data row37 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row37_col4" class="data row37 col4" >-4517.61</td>
      <td id="T_ab57c_row37_col5" class="data row37 col5" >4.08</td>
      <td id="T_ab57c_row37_col6" class="data row37 col6" >0.4701</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row38" class="row_heading level0 row38" >38</th>
      <td id="T_ab57c_row38_col0" class="data row38 col0" >1000</td>
      <td id="T_ab57c_row38_col1" class="data row38 col1" >20</td>
      <td id="T_ab57c_row38_col2" class="data row38 col2" >50</td>
      <td id="T_ab57c_row38_col3" class="data row38 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row38_col4" class="data row38 col4" >-4209.13</td>
      <td id="T_ab57c_row38_col5" class="data row38 col5" >5.57</td>
      <td id="T_ab57c_row38_col6" class="data row38 col6" >0.4622</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row39" class="row_heading level0 row39" >39</th>
      <td id="T_ab57c_row39_col0" class="data row39 col0" >1000</td>
      <td id="T_ab57c_row39_col1" class="data row39 col1" >20</td>
      <td id="T_ab57c_row39_col2" class="data row39 col2" >50</td>
      <td id="T_ab57c_row39_col3" class="data row39 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row39_col4" class="data row39 col4" >-3621.03</td>
      <td id="T_ab57c_row39_col5" class="data row39 col5" >5.57</td>
      <td id="T_ab57c_row39_col6" class="data row39 col6" >0.4524</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row40" class="row_heading level0 row40" >40</th>
      <td id="T_ab57c_row40_col0" class="data row40 col0" >2000</td>
      <td id="T_ab57c_row40_col1" class="data row40 col1" >1</td>
      <td id="T_ab57c_row40_col2" class="data row40 col2" >2000</td>
      <td id="T_ab57c_row40_col3" class="data row40 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row40_col4" class="data row40 col4" >-4489.35</td>
      <td id="T_ab57c_row40_col5" class="data row40 col5" >2.58</td>
      <td id="T_ab57c_row40_col6" class="data row40 col6" >0.8679</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row41" class="row_heading level0 row41" >41</th>
      <td id="T_ab57c_row41_col0" class="data row41 col0" >2000</td>
      <td id="T_ab57c_row41_col1" class="data row41 col1" >1</td>
      <td id="T_ab57c_row41_col2" class="data row41 col2" >2000</td>
      <td id="T_ab57c_row41_col3" class="data row41 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row41_col4" class="data row41 col4" >-4381.82</td>
      <td id="T_ab57c_row41_col5" class="data row41 col5" >0.00</td>
      <td id="T_ab57c_row41_col6" class="data row41 col6" >0.9212</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row42" class="row_heading level0 row42" >42</th>
      <td id="T_ab57c_row42_col0" class="data row42 col0" >2000</td>
      <td id="T_ab57c_row42_col1" class="data row42 col1" >1</td>
      <td id="T_ab57c_row42_col2" class="data row42 col2" >2000</td>
      <td id="T_ab57c_row42_col3" class="data row42 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row42_col4" class="data row42 col4" >-4515.45</td>
      <td id="T_ab57c_row42_col5" class="data row42 col5" >2.98</td>
      <td id="T_ab57c_row42_col6" class="data row42 col6" >0.8774</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row43" class="row_heading level0 row43" >43</th>
      <td id="T_ab57c_row43_col0" class="data row43 col0" >2000</td>
      <td id="T_ab57c_row43_col1" class="data row43 col1" >1</td>
      <td id="T_ab57c_row43_col2" class="data row43 col2" >2000</td>
      <td id="T_ab57c_row43_col3" class="data row43 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row43_col4" class="data row43 col4" >-4198.79</td>
      <td id="T_ab57c_row43_col5" class="data row43 col5" >11.25</td>
      <td id="T_ab57c_row43_col6" class="data row43 col6" >0.9590</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row44" class="row_heading level0 row44" >44</th>
      <td id="T_ab57c_row44_col0" class="data row44 col0" >2000</td>
      <td id="T_ab57c_row44_col1" class="data row44 col1" >1</td>
      <td id="T_ab57c_row44_col2" class="data row44 col2" >2000</td>
      <td id="T_ab57c_row44_col3" class="data row44 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row44_col4" class="data row44 col4" >-3626.76</td>
      <td id="T_ab57c_row44_col5" class="data row44 col5" >4.20</td>
      <td id="T_ab57c_row44_col6" class="data row44 col6" >0.9597</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row45" class="row_heading level0 row45" >45</th>
      <td id="T_ab57c_row45_col0" class="data row45 col0" >2000</td>
      <td id="T_ab57c_row45_col1" class="data row45 col1" >5</td>
      <td id="T_ab57c_row45_col2" class="data row45 col2" >400</td>
      <td id="T_ab57c_row45_col3" class="data row45 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row45_col4" class="data row45 col4" >-4491.80</td>
      <td id="T_ab57c_row45_col5" class="data row45 col5" >0.46</td>
      <td id="T_ab57c_row45_col6" class="data row45 col6" >0.9423</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row46" class="row_heading level0 row46" >46</th>
      <td id="T_ab57c_row46_col0" class="data row46 col0" >2000</td>
      <td id="T_ab57c_row46_col1" class="data row46 col1" >5</td>
      <td id="T_ab57c_row46_col2" class="data row46 col2" >400</td>
      <td id="T_ab57c_row46_col3" class="data row46 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row46_col4" class="data row46 col4" >-4381.82</td>
      <td id="T_ab57c_row46_col5" class="data row46 col5" >0.00</td>
      <td id="T_ab57c_row46_col6" class="data row46 col6" >0.9889</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row47" class="row_heading level0 row47" >47</th>
      <td id="T_ab57c_row47_col0" class="data row47 col0" >2000</td>
      <td id="T_ab57c_row47_col1" class="data row47 col1" >5</td>
      <td id="T_ab57c_row47_col2" class="data row47 col2" >400</td>
      <td id="T_ab57c_row47_col3" class="data row47 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row47_col4" class="data row47 col4" >-4518.99</td>
      <td id="T_ab57c_row47_col5" class="data row47 col5" >4.34</td>
      <td id="T_ab57c_row47_col6" class="data row47 col6" >1.0158</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row48" class="row_heading level0 row48" >48</th>
      <td id="T_ab57c_row48_col0" class="data row48 col0" >2000</td>
      <td id="T_ab57c_row48_col1" class="data row48 col1" >5</td>
      <td id="T_ab57c_row48_col2" class="data row48 col2" >400</td>
      <td id="T_ab57c_row48_col3" class="data row48 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row48_col4" class="data row48 col4" >-4212.16</td>
      <td id="T_ab57c_row48_col5" class="data row48 col5" >0.59</td>
      <td id="T_ab57c_row48_col6" class="data row48 col6" >0.9376</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row49" class="row_heading level0 row49" >49</th>
      <td id="T_ab57c_row49_col0" class="data row49 col0" >2000</td>
      <td id="T_ab57c_row49_col1" class="data row49 col1" >5</td>
      <td id="T_ab57c_row49_col2" class="data row49 col2" >400</td>
      <td id="T_ab57c_row49_col3" class="data row49 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row49_col4" class="data row49 col4" >-3626.45</td>
      <td id="T_ab57c_row49_col5" class="data row49 col5" >4.40</td>
      <td id="T_ab57c_row49_col6" class="data row49 col6" >0.9616</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row50" class="row_heading level0 row50" >50</th>
      <td id="T_ab57c_row50_col0" class="data row50 col0" >2000</td>
      <td id="T_ab57c_row50_col1" class="data row50 col1" >10</td>
      <td id="T_ab57c_row50_col2" class="data row50 col2" >200</td>
      <td id="T_ab57c_row50_col3" class="data row50 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row50_col4" class="data row50 col4" >-4491.23</td>
      <td id="T_ab57c_row50_col5" class="data row50 col5" >1.40</td>
      <td id="T_ab57c_row50_col6" class="data row50 col6" >0.9817</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row51" class="row_heading level0 row51" >51</th>
      <td id="T_ab57c_row51_col0" class="data row51 col0" >2000</td>
      <td id="T_ab57c_row51_col1" class="data row51 col1" >10</td>
      <td id="T_ab57c_row51_col2" class="data row51 col2" >200</td>
      <td id="T_ab57c_row51_col3" class="data row51 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row51_col4" class="data row51 col4" >-4381.82</td>
      <td id="T_ab57c_row51_col5" class="data row51 col5" >0.00</td>
      <td id="T_ab57c_row51_col6" class="data row51 col6" >0.9075</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row52" class="row_heading level0 row52" >52</th>
      <td id="T_ab57c_row52_col0" class="data row52 col0" >2000</td>
      <td id="T_ab57c_row52_col1" class="data row52 col1" >10</td>
      <td id="T_ab57c_row52_col2" class="data row52 col2" >200</td>
      <td id="T_ab57c_row52_col3" class="data row52 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row52_col4" class="data row52 col4" >-4523.62</td>
      <td id="T_ab57c_row52_col5" class="data row52 col5" >3.45</td>
      <td id="T_ab57c_row52_col6" class="data row52 col6" >0.9063</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row53" class="row_heading level0 row53" >53</th>
      <td id="T_ab57c_row53_col0" class="data row53 col0" >2000</td>
      <td id="T_ab57c_row53_col1" class="data row53 col1" >10</td>
      <td id="T_ab57c_row53_col2" class="data row53 col2" >200</td>
      <td id="T_ab57c_row53_col3" class="data row53 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row53_col4" class="data row53 col4" >-4212.16</td>
      <td id="T_ab57c_row53_col5" class="data row53 col5" >0.59</td>
      <td id="T_ab57c_row53_col6" class="data row53 col6" >0.9166</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row54" class="row_heading level0 row54" >54</th>
      <td id="T_ab57c_row54_col0" class="data row54 col0" >2000</td>
      <td id="T_ab57c_row54_col1" class="data row54 col1" >10</td>
      <td id="T_ab57c_row54_col2" class="data row54 col2" >200</td>
      <td id="T_ab57c_row54_col3" class="data row54 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row54_col4" class="data row54 col4" >-3627.42</td>
      <td id="T_ab57c_row54_col5" class="data row54 col5" >3.97</td>
      <td id="T_ab57c_row54_col6" class="data row54 col6" >0.9396</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row55" class="row_heading level0 row55" >55</th>
      <td id="T_ab57c_row55_col0" class="data row55 col0" >2000</td>
      <td id="T_ab57c_row55_col1" class="data row55 col1" >20</td>
      <td id="T_ab57c_row55_col2" class="data row55 col2" >100</td>
      <td id="T_ab57c_row55_col3" class="data row55 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row55_col4" class="data row55 col4" >-4491.62</td>
      <td id="T_ab57c_row55_col5" class="data row55 col5" >0.67</td>
      <td id="T_ab57c_row55_col6" class="data row55 col6" >0.9108</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row56" class="row_heading level0 row56" >56</th>
      <td id="T_ab57c_row56_col0" class="data row56 col0" >2000</td>
      <td id="T_ab57c_row56_col1" class="data row56 col1" >20</td>
      <td id="T_ab57c_row56_col2" class="data row56 col2" >100</td>
      <td id="T_ab57c_row56_col3" class="data row56 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row56_col4" class="data row56 col4" >-4381.82</td>
      <td id="T_ab57c_row56_col5" class="data row56 col5" >0.00</td>
      <td id="T_ab57c_row56_col6" class="data row56 col6" >0.8927</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row57" class="row_heading level0 row57" >57</th>
      <td id="T_ab57c_row57_col0" class="data row57 col0" >2000</td>
      <td id="T_ab57c_row57_col1" class="data row57 col1" >20</td>
      <td id="T_ab57c_row57_col2" class="data row57 col2" >100</td>
      <td id="T_ab57c_row57_col3" class="data row57 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row57_col4" class="data row57 col4" >-4518.81</td>
      <td id="T_ab57c_row57_col5" class="data row57 col5" >4.38</td>
      <td id="T_ab57c_row57_col6" class="data row57 col6" >0.9421</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row58" class="row_heading level0 row58" >58</th>
      <td id="T_ab57c_row58_col0" class="data row58 col0" >2000</td>
      <td id="T_ab57c_row58_col1" class="data row58 col1" >20</td>
      <td id="T_ab57c_row58_col2" class="data row58 col2" >100</td>
      <td id="T_ab57c_row58_col3" class="data row58 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row58_col4" class="data row58 col4" >-4211.77</td>
      <td id="T_ab57c_row58_col5" class="data row58 col5" >0.90</td>
      <td id="T_ab57c_row58_col6" class="data row58 col6" >0.9721</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row59" class="row_heading level0 row59" >59</th>
      <td id="T_ab57c_row59_col0" class="data row59 col0" >2000</td>
      <td id="T_ab57c_row59_col1" class="data row59 col1" >20</td>
      <td id="T_ab57c_row59_col2" class="data row59 col2" >100</td>
      <td id="T_ab57c_row59_col3" class="data row59 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row59_col4" class="data row59 col4" >-3629.12</td>
      <td id="T_ab57c_row59_col5" class="data row59 col5" >3.74</td>
      <td id="T_ab57c_row59_col6" class="data row59 col6" >0.9297</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row60" class="row_heading level0 row60" >60</th>
      <td id="T_ab57c_row60_col0" class="data row60 col0" >5000</td>
      <td id="T_ab57c_row60_col1" class="data row60 col1" >1</td>
      <td id="T_ab57c_row60_col2" class="data row60 col2" >5000</td>
      <td id="T_ab57c_row60_col3" class="data row60 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row60_col4" class="data row60 col4" >-4490.25</td>
      <td id="T_ab57c_row60_col5" class="data row60 col5" >2.26</td>
      <td id="T_ab57c_row60_col6" class="data row60 col6" >4.2791</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row61" class="row_heading level0 row61" >61</th>
      <td id="T_ab57c_row61_col0" class="data row61 col0" >5000</td>
      <td id="T_ab57c_row61_col1" class="data row61 col1" >1</td>
      <td id="T_ab57c_row61_col2" class="data row61 col2" >5000</td>
      <td id="T_ab57c_row61_col3" class="data row61 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row61_col4" class="data row61 col4" >-4381.82</td>
      <td id="T_ab57c_row61_col5" class="data row61 col5" >0.00</td>
      <td id="T_ab57c_row61_col6" class="data row61 col6" >3.7657</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row62" class="row_heading level0 row62" >62</th>
      <td id="T_ab57c_row62_col0" class="data row62 col0" >5000</td>
      <td id="T_ab57c_row62_col1" class="data row62 col1" >1</td>
      <td id="T_ab57c_row62_col2" class="data row62 col2" >5000</td>
      <td id="T_ab57c_row62_col3" class="data row62 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row62_col4" class="data row62 col4" >-4519.32</td>
      <td id="T_ab57c_row62_col5" class="data row62 col5" >3.70</td>
      <td id="T_ab57c_row62_col6" class="data row62 col6" >3.4951</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row63" class="row_heading level0 row63" >63</th>
      <td id="T_ab57c_row63_col0" class="data row63 col0" >5000</td>
      <td id="T_ab57c_row63_col1" class="data row63 col1" >1</td>
      <td id="T_ab57c_row63_col2" class="data row63 col2" >5000</td>
      <td id="T_ab57c_row63_col3" class="data row63 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row63_col4" class="data row63 col4" >-4206.39</td>
      <td id="T_ab57c_row63_col5" class="data row63 col5" >9.23</td>
      <td id="T_ab57c_row63_col6" class="data row63 col6" >2.8358</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row64" class="row_heading level0 row64" >64</th>
      <td id="T_ab57c_row64_col0" class="data row64 col0" >5000</td>
      <td id="T_ab57c_row64_col1" class="data row64 col1" >1</td>
      <td id="T_ab57c_row64_col2" class="data row64 col2" >5000</td>
      <td id="T_ab57c_row64_col3" class="data row64 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row64_col4" class="data row64 col4" >-3627.81</td>
      <td id="T_ab57c_row64_col5" class="data row64 col5" >3.20</td>
      <td id="T_ab57c_row64_col6" class="data row64 col6" >2.1942</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row65" class="row_heading level0 row65" >65</th>
      <td id="T_ab57c_row65_col0" class="data row65 col0" >5000</td>
      <td id="T_ab57c_row65_col1" class="data row65 col1" >5</td>
      <td id="T_ab57c_row65_col2" class="data row65 col2" >1000</td>
      <td id="T_ab57c_row65_col3" class="data row65 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row65_col4" class="data row65 col4" >-4491.85</td>
      <td id="T_ab57c_row65_col5" class="data row65 col5" >0.48</td>
      <td id="T_ab57c_row65_col6" class="data row65 col6" >2.1594</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row66" class="row_heading level0 row66" >66</th>
      <td id="T_ab57c_row66_col0" class="data row66 col0" >5000</td>
      <td id="T_ab57c_row66_col1" class="data row66 col1" >5</td>
      <td id="T_ab57c_row66_col2" class="data row66 col2" >1000</td>
      <td id="T_ab57c_row66_col3" class="data row66 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row66_col4" class="data row66 col4" >-4381.82</td>
      <td id="T_ab57c_row66_col5" class="data row66 col5" >0.00</td>
      <td id="T_ab57c_row66_col6" class="data row66 col6" >2.5023</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row67" class="row_heading level0 row67" >67</th>
      <td id="T_ab57c_row67_col0" class="data row67 col0" >5000</td>
      <td id="T_ab57c_row67_col1" class="data row67 col1" >5</td>
      <td id="T_ab57c_row67_col2" class="data row67 col2" >1000</td>
      <td id="T_ab57c_row67_col3" class="data row67 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row67_col4" class="data row67 col4" >-4522.05</td>
      <td id="T_ab57c_row67_col5" class="data row67 col5" >4.02</td>
      <td id="T_ab57c_row67_col6" class="data row67 col6" >2.1696</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row68" class="row_heading level0 row68" >68</th>
      <td id="T_ab57c_row68_col0" class="data row68 col0" >5000</td>
      <td id="T_ab57c_row68_col1" class="data row68 col1" >5</td>
      <td id="T_ab57c_row68_col2" class="data row68 col2" >1000</td>
      <td id="T_ab57c_row68_col3" class="data row68 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row68_col4" class="data row68 col4" >-4212.36</td>
      <td id="T_ab57c_row68_col5" class="data row68 col5" >0.00</td>
      <td id="T_ab57c_row68_col6" class="data row68 col6" >2.1789</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row69" class="row_heading level0 row69" >69</th>
      <td id="T_ab57c_row69_col0" class="data row69 col0" >5000</td>
      <td id="T_ab57c_row69_col1" class="data row69 col1" >5</td>
      <td id="T_ab57c_row69_col2" class="data row69 col2" >1000</td>
      <td id="T_ab57c_row69_col3" class="data row69 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row69_col4" class="data row69 col4" >-3630.15</td>
      <td id="T_ab57c_row69_col5" class="data row69 col5" >3.09</td>
      <td id="T_ab57c_row69_col6" class="data row69 col6" >2.1929</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row70" class="row_heading level0 row70" >70</th>
      <td id="T_ab57c_row70_col0" class="data row70 col0" >5000</td>
      <td id="T_ab57c_row70_col1" class="data row70 col1" >10</td>
      <td id="T_ab57c_row70_col2" class="data row70 col2" >500</td>
      <td id="T_ab57c_row70_col3" class="data row70 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row70_col4" class="data row70 col4" >-4492.01</td>
      <td id="T_ab57c_row70_col5" class="data row70 col5" >0.27</td>
      <td id="T_ab57c_row70_col6" class="data row70 col6" >2.1540</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row71" class="row_heading level0 row71" >71</th>
      <td id="T_ab57c_row71_col0" class="data row71 col0" >5000</td>
      <td id="T_ab57c_row71_col1" class="data row71 col1" >10</td>
      <td id="T_ab57c_row71_col2" class="data row71 col2" >500</td>
      <td id="T_ab57c_row71_col3" class="data row71 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row71_col4" class="data row71 col4" >-4381.82</td>
      <td id="T_ab57c_row71_col5" class="data row71 col5" >0.00</td>
      <td id="T_ab57c_row71_col6" class="data row71 col6" >2.1712</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row72" class="row_heading level0 row72" >72</th>
      <td id="T_ab57c_row72_col0" class="data row72 col0" >5000</td>
      <td id="T_ab57c_row72_col1" class="data row72 col1" >10</td>
      <td id="T_ab57c_row72_col2" class="data row72 col2" >500</td>
      <td id="T_ab57c_row72_col3" class="data row72 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row72_col4" class="data row72 col4" >-4522.05</td>
      <td id="T_ab57c_row72_col5" class="data row72 col5" >4.03</td>
      <td id="T_ab57c_row72_col6" class="data row72 col6" >2.1342</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row73" class="row_heading level0 row73" >73</th>
      <td id="T_ab57c_row73_col0" class="data row73 col0" >5000</td>
      <td id="T_ab57c_row73_col1" class="data row73 col1" >10</td>
      <td id="T_ab57c_row73_col2" class="data row73 col2" >500</td>
      <td id="T_ab57c_row73_col3" class="data row73 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row73_col4" class="data row73 col4" >-4212.36</td>
      <td id="T_ab57c_row73_col5" class="data row73 col5" >0.00</td>
      <td id="T_ab57c_row73_col6" class="data row73 col6" >2.1466</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row74" class="row_heading level0 row74" >74</th>
      <td id="T_ab57c_row74_col0" class="data row74 col0" >5000</td>
      <td id="T_ab57c_row74_col1" class="data row74 col1" >10</td>
      <td id="T_ab57c_row74_col2" class="data row74 col2" >500</td>
      <td id="T_ab57c_row74_col3" class="data row74 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row74_col4" class="data row74 col4" >-3628.00</td>
      <td id="T_ab57c_row74_col5" class="data row74 col5" >3.90</td>
      <td id="T_ab57c_row74_col6" class="data row74 col6" >2.1586</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row75" class="row_heading level0 row75" >75</th>
      <td id="T_ab57c_row75_col0" class="data row75 col0" >5000</td>
      <td id="T_ab57c_row75_col1" class="data row75 col1" >20</td>
      <td id="T_ab57c_row75_col2" class="data row75 col2" >250</td>
      <td id="T_ab57c_row75_col3" class="data row75 col3" >Instance 1 (seed=42)</td>
      <td id="T_ab57c_row75_col4" class="data row75 col4" >-4492.01</td>
      <td id="T_ab57c_row75_col5" class="data row75 col5" >0.27</td>
      <td id="T_ab57c_row75_col6" class="data row75 col6" >2.1411</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row76" class="row_heading level0 row76" >76</th>
      <td id="T_ab57c_row76_col0" class="data row76 col0" >5000</td>
      <td id="T_ab57c_row76_col1" class="data row76 col1" >20</td>
      <td id="T_ab57c_row76_col2" class="data row76 col2" >250</td>
      <td id="T_ab57c_row76_col3" class="data row76 col3" >Instance 2 (seed=123)</td>
      <td id="T_ab57c_row76_col4" class="data row76 col4" >-4381.82</td>
      <td id="T_ab57c_row76_col5" class="data row76 col5" >0.00</td>
      <td id="T_ab57c_row76_col6" class="data row76 col6" >2.1466</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row77" class="row_heading level0 row77" >77</th>
      <td id="T_ab57c_row77_col0" class="data row77 col0" >5000</td>
      <td id="T_ab57c_row77_col1" class="data row77 col1" >20</td>
      <td id="T_ab57c_row77_col2" class="data row77 col2" >250</td>
      <td id="T_ab57c_row77_col3" class="data row77 col3" >Instance 3 (seed=256)</td>
      <td id="T_ab57c_row77_col4" class="data row77 col4" >-4522.88</td>
      <td id="T_ab57c_row77_col5" class="data row77 col5" >3.77</td>
      <td id="T_ab57c_row77_col6" class="data row77 col6" >2.2720</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row78" class="row_heading level0 row78" >78</th>
      <td id="T_ab57c_row78_col0" class="data row78 col0" >5000</td>
      <td id="T_ab57c_row78_col1" class="data row78 col1" >20</td>
      <td id="T_ab57c_row78_col2" class="data row78 col2" >250</td>
      <td id="T_ab57c_row78_col3" class="data row78 col3" >Instance 4 (seed=789)</td>
      <td id="T_ab57c_row78_col4" class="data row78 col4" >-4212.36</td>
      <td id="T_ab57c_row78_col5" class="data row78 col5" >0.00</td>
      <td id="T_ab57c_row78_col6" class="data row78 col6" >2.2101</td>
    </tr>
    <tr>
      <th id="T_ab57c_level0_row79" class="row_heading level0 row79" >79</th>
      <td id="T_ab57c_row79_col0" class="data row79 col0" >5000</td>
      <td id="T_ab57c_row79_col1" class="data row79 col1" >20</td>
      <td id="T_ab57c_row79_col2" class="data row79 col2" >250</td>
      <td id="T_ab57c_row79_col3" class="data row79 col3" >Instance 5 (seed=1024)</td>
      <td id="T_ab57c_row79_col4" class="data row79 col4" >-3628.33</td>
      <td id="T_ab57c_row79_col5" class="data row79 col5" >3.61</td>
      <td id="T_ab57c_row79_col6" class="data row79 col6" >2.2527</td>
    </tr>
  </tbody>
</table>




```python
# Plot: Single (K=1) vs Multi (K=10) for each budget
for budget in BUDGETS:
    single = {label: all_results[budget][1][label]['costs'] for label in instance_labels}
    multi  = {label: all_results[budget][10][label]['costs'] for label in instance_labels}
    plot_single_vs_multi_comparison(
        single, multi, instance_labels,
        budget_label=f"Budget B={budget}, K=10 vs K=1"
    )
```


    
![png](benchmark_sa_files/benchmark_sa_11_0.png)
    



    
![png](benchmark_sa_files/benchmark_sa_11_1.png)
    



    
![png](benchmark_sa_files/benchmark_sa_11_2.png)
    



    
![png](benchmark_sa_files/benchmark_sa_11_3.png)
    



```python
# Plot: Budget scaling for K=1 (single) vs K=10 (multi)
budget_scaling = {}
for budget in BUDGETS:
    budget_scaling[budget] = {
        'single': {label: all_results[budget][1][label]['costs'] for label in instance_labels},
        'multi':  {label: all_results[budget][10][label]['costs'] for label in instance_labels},
    }

plot_budget_scaling(budget_scaling, instance_labels)
```


    
![png](benchmark_sa_files/benchmark_sa_12_0.png)
    



```python
# Detailed comparison: for each budget, show avg across all instances
print("="*80)
print("AGGREGATED RESULTS ACROSS ALL 5 INSTANCES")
print("="*80)

for budget in BUDGETS:
    print(f"\n--- Budget B = {budget} ---")
    for K in K_VALUES:
        all_costs = []
        for label in instance_labels:
            all_costs.extend(all_results[budget][K][label]['costs'])
        mean = np.mean(all_costs)
        std = np.std(all_costs)
        strategy = "Single Run" if K == 1 else f"Multi ({K} runs)"
        print(f"  K={K:>2} ({strategy:>20}): "
              f"mean={mean:>10.2f}, std={std:>8.2f}, "
              f"steps/run={max(1, budget//K):>5}")
```

    ================================================================================
    AGGREGATED RESULTS ACROSS ALL 5 INSTANCES
    ================================================================================
    
    --- Budget B = 500 ---
      K= 1 (          Single Run): mean=  -4236.65, std=  327.73, steps/run=  500
      K= 5 (      Multi (5 runs)): mean=  -4241.30, std=  328.81, steps/run=  100
      K=10 (     Multi (10 runs)): mean=  -4241.04, std=  328.94, steps/run=   50
      K=20 (     Multi (20 runs)): mean=  -4238.11, std=  328.89, steps/run=   25
    
    --- Budget B = 1000 ---
      K= 1 (          Single Run): mean=  -4240.70, std=  328.43, steps/run= 1000
      K= 5 (      Multi (5 runs)): mean=  -4243.69, std=  329.79, steps/run=  200
      K=10 (     Multi (10 runs)): mean=  -4243.84, std=  327.66, steps/run=  100
      K=20 (     Multi (20 runs)): mean=  -4243.98, std=  329.84, steps/run=   50
    
    --- Budget B = 2000 ---
      K= 1 (          Single Run): mean=  -4242.43, std=  327.43, steps/run= 2000
      K= 5 (      Multi (5 runs)): mean=  -4246.24, std=  328.15, steps/run=  400
      K=10 (     Multi (10 runs)): mean=  -4247.25, std=  328.47, steps/run=  200
      K=20 (     Multi (20 runs)): mean=  -4246.63, std=  327.09, steps/run=  100
    
    --- Budget B = 5000 ---
      K= 1 (          Single Run): mean=  -4245.12, std=  327.61, steps/run= 5000
      K= 5 (      Multi (5 runs)): mean=  -4247.64, std=  327.27, steps/run= 1000
      K=10 (     Multi (10 runs)): mean=  -4247.25, std=  328.10, steps/run=  500
      K=20 (     Multi (20 runs)): mean=  -4247.48, std=  328.11, steps/run=  250
    

## 5. Statistical Significance Test

To determine if the observed differences between strategies are statistically significant, we use a **paired t-test** across all instances and trials. This tests whether the mean difference between the two strategies is significantly different from zero.


```python
from scipy import stats

print("Paired t-test: Strategy A (K=1) vs Strategy B (K=10)")
print("="*70)

for budget in BUDGETS:
    single_costs = []
    multi_costs = []
    for label in instance_labels:
        single_costs.extend(all_results[budget][1][label]['costs'])
        multi_costs.extend(all_results[budget][10][label]['costs'])

    t_stat, p_value = stats.ttest_rel(single_costs, multi_costs)

    single_mean = np.mean(single_costs)
    multi_mean = np.mean(multi_costs)
    winner = "Single Run" if single_mean < multi_mean else "Multi Runs"

    print(f"\nBudget B={budget}:")
    print(f"  Single Run mean = {single_mean:.2f}")
    print(f"  Multi Runs mean = {multi_mean:.2f}")
    print(f"  t-statistic = {t_stat:.4f}, p-value = {p_value:.6f}")
    if p_value < 0.05:
        print(f"  → SIGNIFICANT difference (p < 0.05). Winner: {winner}")
    else:
        print(f"  → NOT significant (p = {p_value:.4f} ≥ 0.05). No conclusive winner.")
```

    Paired t-test: Strategy A (K=1) vs Strategy B (K=10)
    ======================================================================
    
    Budget B=500:
      Single Run mean = -4236.65
      Multi Runs mean = -4241.04
      t-statistic = 2.6317, p-value = 0.011328
      → SIGNIFICANT difference (p < 0.05). Winner: Multi Runs
    
    Budget B=1000:
      Single Run mean = -4240.70
      Multi Runs mean = -4243.84
      t-statistic = 2.2666, p-value = 0.027866
      → SIGNIFICANT difference (p < 0.05). Winner: Multi Runs
    
    Budget B=2000:
      Single Run mean = -4242.43
      Multi Runs mean = -4247.25
      t-statistic = 4.2895, p-value = 0.000084
      → SIGNIFICANT difference (p < 0.05). Winner: Multi Runs
    
    Budget B=5000:
      Single Run mean = -4245.12
      Multi Runs mean = -4247.25
      t-statistic = 2.4840, p-value = 0.016459
      → SIGNIFICANT difference (p < 0.05). Winner: Multi Runs
    

## 6. Conclusion

### Key Findings

**1. Non-convergence confirmed:** The convergence check (Section 2) showed significant variance in SA results across repeated runs on each instance. This confirms that the chosen problem size ($N = 200$) is large enough to challenge the heuristic.

**2. Multiple short runs benefit from diverse starting points:** Strategy B (multiple short runs) leverages the stochastic nature of SA by exploring different regions of the search space independently. Even with fewer iterations per run, the diversity in initial solutions often compensates.

**3. Single long runs benefit from deeper exploration:** Strategy A (single long run) allows the algorithm to progressively refine a solution through the full annealing schedule. With enough iterations, it can reach deeper local optima through a thorough cooling process.

**4. Trade-off depends on budget size:**
- **Small budgets**: Multiple short runs tend to outperform because a single short run has insufficient time to cool down properly. The multi-run approach compensates by trying many random starting points.
- **Large budgets**: While theory suggests a single long run should eventually dominate given an infinitely large budget due to proper cooling, our empirical results show that Strategy B (Multi runs) consistently outperformed or matched Strategy A across all tested budgets. The ruggedness of the QUBO landscape makes the diversity of initial starting points more valuable than a slower cooling schedule, even at our maximum budget of B=5000.

**5. Statistical significance:** We used paired t-tests to assess whether the observed differences are significant (p < 0.05). If the p-values are not significant for some budget levels, it means we cannot conclusively say one strategy dominates the other at those budget levels — which in itself is an important finding: the strategies may be roughly equivalent for that budget range, and the practitioner should consider other factors (parallelizability of multi-run, implementation simplicity of single-run, etc.).

### Practical Recommendations

| Scenario | Recommendation |
|----------|----------------|
| Limited budget, need quick results | Multiple short runs (Strategy B) with K=10–20 |
| Large budget, quality matters | Multiple short runs (Strategy B) remains the most robust choice for this specific QUBO landscape, though Single Long Run becomes closer in performance. |
| Parallel hardware available | Multiple short runs with high K (embarrassingly parallel) |
| Unknown budget constraints | Start with multi-run to get a baseline, then refine with a single long run |
