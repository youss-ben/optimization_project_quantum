import matplotlib.pyplot as plt
import numpy as np


def plot_convergence_check(results_dict, title="SA Convergence Check"):
    """
    Box-plot of cost distributions per instance to visualize whether SA
    has converged (low variance) or not (high variance).

    Args:
        results_dict (dict): Maps instance labels (str) to lists of costs.
        title (str): Plot title.
    """
    labels = list(results_dict.keys())
    data = [results_dict[label] for label in labels]

    fig, ax = plt.subplots(figsize=(12, 6))
    bp = ax.boxplot(data, labels=labels, patch_artist=True)

    # Color the boxes with a gradient
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(labels)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("QUBO Instance", fontsize=12)
    ax.set_ylabel("Best Cost Found", fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_single_vs_multi_comparison(single_results, multi_results,
                                     instance_labels, budget_label=""):
    """
    Grouped bar chart comparing mean best-cost ± std for Single-Run vs
    Multi-Run strategies across all instances.

    Args:
        single_results (dict): Maps instance label -> list of best costs
            obtained with the single-run strategy.
        multi_results (dict): Maps instance label -> list of best costs
            obtained with the multi-run strategy.
        instance_labels (list[str]): Ordered instance names.
        budget_label (str): Extra string added to the title (e.g. budget info).
    """
    x = np.arange(len(instance_labels))
    width = 0.35

    single_means = [np.mean(single_results[l]) for l in instance_labels]
    single_stds = [np.std(single_results[l]) for l in instance_labels]
    multi_means = [np.mean(multi_results[l]) for l in instance_labels]
    multi_stds = [np.std(multi_results[l]) for l in instance_labels]

    all_mins = [m - s for m, s in zip(single_means, single_stds)] + \
               [m - s for m, s in zip(multi_means, multi_stds)]
    all_maxs = [m + s for m, s in zip(single_means, single_stds)] + \
               [m + s for m, s in zip(multi_means, multi_stds)]

    y_min = min(all_mins)
    y_max = max(all_maxs)

    margin = abs(y_max - y_min) * 0.05

    fig, ax = plt.subplots(figsize=(14, 7))
    bars1 = ax.bar(x - width / 2, single_means, width, yerr=single_stds,
                   label='Single Long Run', color='#2196F3', alpha=0.8,
                   capsize=4)
    bars2 = ax.bar(x + width / 2, multi_means, width, yerr=multi_stds,
                   label='Multiple Short Runs', color='#FF9800', alpha=0.8,
                   capsize=4)

    ax.set_ylim(y_min - margin, y_max + margin)

    title = "Single Long Run vs. Multiple Short Runs"
    if budget_label:
        title += f" ({budget_label})"
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("QUBO Instance", fontsize=12)
    ax.set_ylabel("Best Cost (lower is better)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(instance_labels)
    ax.legend(fontsize=11)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_budget_scaling(budget_results, instance_labels):
    """
    Line plot showing how cost improves as total iteration budget grows,
    for both single-run and multi-run strategies.

    Args:
        budget_results (dict): Maps budget (int) -> {
            'single': {label: [costs]},
            'multi':  {label: [costs]}
        }
        instance_labels (list[str]): Instance names.
    """
    budgets = sorted(budget_results.keys())

    fig, axes = plt.subplots(1, len(instance_labels),
                             figsize=(5 * len(instance_labels), 5))

    if len(instance_labels) == 1:
        axes = [axes]

    for idx, label in enumerate(instance_labels):
        ax = axes[idx]

        single_means = [np.mean(budget_results[b]['single'][label])
                        for b in budgets]
        single_stds = [np.std(budget_results[b]['single'][label])
                       for b in budgets]
        multi_means = [np.mean(budget_results[b]['multi'][label])
                       for b in budgets]
        multi_stds = [np.std(budget_results[b]['multi'][label])
                      for b in budgets]

        ax.errorbar(budgets, single_means, yerr=single_stds, marker='o',
                    label='Single Long Run', color='#2196F3', capsize=4)
        ax.errorbar(budgets, multi_means, yerr=multi_stds, marker='s',
                    label='Multi Short Runs', color='#FF9800', capsize=4)

        ax.set_title(label.replace('\n', ' '), fontsize=12, fontweight='bold')
        ax.set_xlabel("Total Iteration Budget", fontsize=10)
        ax.set_ylabel("Best Cost", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Cost vs. Total Iteration Budget", fontsize=14,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()
