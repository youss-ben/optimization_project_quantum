import numpy as np
import matplotlib.pyplot as plt

def compute_gradient(f, x, y, delta):
    """
    Numerically compute the gradient vector [df/dx, df/dy] at point (x, y) 
    using central differences for better stability compared to forward difference.

    Args:
        f (callable): The mathematical function to minimize f(x, y).
        x (float): Current x-coordinate.
        y (float): Current y-coordinate.
        delta (float): The step size used in numeric differentiation (Finite Differences).

    Returns:
        np.array: The estimated gradient vector [df/dx, df/dy].
    """
    df_dx = (f(x + delta, y) - f(x - delta, y)) / (2 * delta)
    df_dy = (f(x, y + delta) - f(x, y - delta)) / (2 * delta)
    return np.array([df_dx, df_dy])

def clip_to_bounds(point, bounds):
    """
    Ensure the point strictly remains within the predefined bounds.
    
    Args:
        point (np.array): The proposed [x, y] coordinates.
        bounds (tuple): A tuple ((x_min, x_max), (y_min, y_max)) representing the search space limitations.
        
    Returns:
        np.array: The clipped [x, y] coordinates within the allowed domain.
    """
    (x_min, x_max), (y_min, y_max) = bounds
    x_clipped = np.clip(point[0], x_min, x_max)
    y_clipped = np.clip(point[1], y_min, y_max)
    return np.array([x_clipped, y_clipped])

def get_learning_rate(lr_0, iteration, law, decay_rate=0.99, k=0.1):
    """
    Determine the current learning rate based on selected decay protocol.

    Args:
        lr_0 (float): The initial base learning rate.
        iteration (int): The current epoch/step in the gradient loop.
        law (str): The scheduling mechanism. ('constant', 'exponential', 'inverse_time')
        decay_rate (float): Gamma decay factor (used for 'exponential').
        k (float): Decay constant (used for 'inverse_time').

    Returns:
        float: The effective learning rate strictly for the specific iteration.
    """
    if law == 'constant':
        return lr_0
    elif law == 'exponential':
        return lr_0 * (decay_rate ** iteration)
    elif law == 'inverse_time':
        return lr_0 / (1 + k * iteration)
    else:
        raise ValueError(f"Unknown learning rate law: {law}")

def optimize_gradient_descent(f, bounds, initial_point, delta=1e-5, max_iter=1000, 
                              learning_rate_0=0.1, lr_law='constant', lr_decay=0.99, lr_k=0.1, tolerance=1e-6):
    """
    Execute the iterative Gradient Descent optimization loop to find the function's minimum.

    Args:
        f (callable): The mathematical function to minimize f(x, y).
        bounds (tuple): A tuple ((x_min, x_max), (y_min, y_max)) representing the search space limitations.
        initial_point (list/np.array): The [x, y] starting position.
        delta (float): The step size used in numeric differentiation (Finite Differences).
        max_iter (int): Maximum number of allowed GD iterations.
        learning_rate_0 (float): The initial learning step size (\alpha).
        lr_law (str): The learning rate adaptation strategy.
        lr_decay (float): Factor for 'exponential' law.
        lr_k (float): Coefficient for 'inverse_time' law.
        tolerance (float): The magnitude threshold of the gradient to declare convergence (early-stop).

    Returns:
        tuple: 
            - (np.array) The final optimal [x, y] coordinates achieved.
            - (float) The f(x, y) value evaluated at the optimal.
            - (list) Full path composed of [x, y] points traversed.
    """
    current_point = np.array(initial_point, dtype=float)
    current_point = clip_to_bounds(current_point, bounds)
    path = [current_point.copy()]

    for i in range(max_iter):
        # 1. Compute Gradients
        grad = compute_gradient(f, current_point[0], current_point[1], delta)

        # Optionally check early stopping
        if np.linalg.norm(grad) < tolerance:
            # We have reached a flat plateau/minimum
            break

        # 2. Get the correct scaled learning rate
        lr = get_learning_rate(learning_rate_0, i, lr_law, lr_decay, lr_k)

        # 3. Update Position & Clip
        new_point = current_point - lr * grad
        new_point = clip_to_bounds(new_point, bounds)

        # Record trajectory
        path.append(new_point.copy())
        
        # Update pointer
        current_point = new_point

    best_val = f(current_point[0], current_point[1])
    return current_point, best_val, path

def plot_optimization(f, bounds, path, title="Gradient Descent 2D Space", resolution=100, save_path=None):
    """
    Render a beautiful 3D Surface mapping of f(x,y) accompanied by a 3D overlay 
    of the consecutive path that Gradient Descent stepped through.

    Args:
        f (callable): The mathematical function to minimize f(x, y).
        bounds (tuple): A tuple ((x_min, x_max), (y_min, y_max)) representing the search space limitations.
        path (list): Sequence of evaluated [x, y] Numpy Arrays representing the solver's iterations.
        title (str): Output graph title.
        resolution (int): Precision grid granularity. Higher takes longer to generate.
        save_path (str): Optional absolute filepath to save the figure image.
    """
    (x_min, x_max), (y_min, y_max) = bounds
    
    # 1. Generate meshgrid for background Surface
    x_vals = np.linspace(x_min, x_max, resolution)
    y_vals = np.linspace(y_min, y_max, resolution)
    X, Y = np.meshgrid(x_vals, y_vals)
    Z = np.vectorize(f)(X, Y)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # 2. Plot mathematical surface landscape using colormap
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, edgecolor='none')
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)

    # 3. Extract Trajectory specific Z-height coordinates
    path_x = [p[0] for p in path]
    path_y = [p[1] for p in path]
    path_z = [f(px, py) for px, py in zip(path_x, path_y)]

    # 4. Superimpose line describing optimization movement. 
    # Mark path steps with circular nodes, but use a larger star for final destination.
    ax.plot(path_x, path_y, path_z, color='red', marker='o', markersize=3, 
            linewidth=2, label='Descent Path')
    
    # Highlight Origin + Terminus
    ax.scatter([path_x[0]], [path_y[0]], [path_z[0]], color='white', s=100, edgecolor='black', zorder=5, label='Start')
    ax.scatter([path_x[-1]], [path_y[-1]], [path_z[-1]], color='magenta', marker='*', s=250, edgecolor='black', zorder=6, label='Minimum')

    ax.set_title(title, fontsize=14)
    ax.set_xlabel('X Axis', labelpad=10)
    ax.set_ylabel('Y Axis', labelpad=10)
    ax.set_zlabel('Function Value (Z)', labelpad=10)
    
    ax.view_init(elev=35, azim=-45) # Classic viewing angle
    ax.legend(loc="upper right")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
