import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D

# Set random seed for reproducibility
np.random.seed(42)

# Number of assets
N_ASSETS = 3

# Simulate base asset statistics
base_means = np.array([0.08, 0.12, 0.10])
base_stds = np.array([0.15, 0.20, 0.18])
base_corr = np.array([
    [1.0, 0.3, 0.2],
    [0.3, 1.0, 0.4],
    [0.2, 0.4, 1.0]
])

# Color gradient: purple → violet → neon (cyan)
def get_colormap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "custom_gradient",
        [(0, "#7B1FA2"), (0.5, "#8F5AFF"), (1, "#00FFF7")],
        N=256
    )

# Generate portfolio landscape for time t
def generate_portfolio_landscape(t):
    # Animate means and covariances over time
    means = base_means + 0.03 * np.sin(2 * np.pi * t / 100 + np.arange(N_ASSETS))
    stds = base_stds + 0.02 * np.cos(2 * np.pi * t / 120 + np.arange(N_ASSETS))
    corr = base_corr + 0.1 * np.sin(2 * np.pi * t / 150)
    np.fill_diagonal(corr, 1.0)
    cov = np.outer(stds, stds) * corr

    # Grid of weights for Asset 1 and Asset 2
    w1 = np.linspace(0, 1, 60)
    w2 = np.linspace(0, 1, 60)
    W1, W2 = np.meshgrid(w1, w2)
    W3 = 1 - W1 - W2
    mask = (W3 >= 0) & (W3 <= 1)

    # Portfolio stats
    port_means = W1 * means[0] + W2 * means[1] + W3 * means[2]
    port_vars = (
        W1**2 * cov[0,0] + W2**2 * cov[1,1] + W3**2 * cov[2,2]
        + 2*W1*W2*cov[0,1] + 2*W1*W3*cov[0,2] + 2*W2*W3*cov[1,2]
    )
    port_stds = np.sqrt(np.maximum(port_vars, 1e-10))
    sharpe = (port_means - 0.02) / port_stds  # Assume rf=2%
    sharpe[~mask] = np.nan

    # Find optimal (max Sharpe)
    max_idx = np.nanargmax(sharpe)
    opt_w1 = W1.flat[max_idx]
    opt_w2 = W2.flat[max_idx]
    opt_sharpe = sharpe.flat[max_idx]

    return W1, W2, sharpe, (opt_w1, opt_w2, opt_sharpe)

# Initialize the plot
def init_plot():
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('black')
    ax.grid(False)
    ax.xaxis._axinfo['grid']['color'] =  (1.0, 1.0, 1.0, 0.5)
    ax.yaxis._axinfo['grid']['color'] =  (1.0, 1.0, 1.0, 0.5)
    ax.zaxis._axinfo['grid']['color'] =  (1.0, 1.0, 1.0, 0.5)
    for spine in ax.spines.values():
        spine.set_edgecolor('white')
    ax.set_xlabel('Weight Asset 1', color='white', fontsize=12)
    ax.set_ylabel('Weight Asset 2', color='white', fontsize=12)
    ax.set_zlabel('Sharpe Ratio', color='white', fontsize=12)
    ax.tick_params(colors='white')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 2.5)
    return fig, ax

# Update function for animation
def update(frame):
    ax.clear()
    ax.set_facecolor('black')
    ax.set_xlabel('Weight Asset 1', color='white', fontsize=12)
    ax.set_ylabel('Weight Asset 2', color='white', fontsize=12)
    ax.set_zlabel('Sharpe Ratio', color='white', fontsize=12)
    ax.tick_params(colors='white')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 2.5)
    W1, W2, sharpe, (opt_w1, opt_w2, opt_sharpe) = generate_portfolio_landscape(frame)
    cmap = get_colormap()
    surf = ax.plot_surface(
        W1, W2, sharpe,
        cmap=cmap,
        edgecolor='w',
        linewidth=0.2,
        antialiased=True,
        alpha=0.7,
        rstride=1, cstride=1
    )
    # White wireframe overlay
    ax.plot_wireframe(W1, W2, sharpe, color='white', linewidth=0.3, alpha=0.2)
    # Highlight optimal portfolio
    ax.scatter(opt_w1, opt_w2, opt_sharpe, color='#00FFF7', s=80, edgecolor='white', linewidth=1.5, zorder=10)
    ax.set_title(f"3D Portfolio Optimization Landscape\nFrame {frame}", color='white', fontsize=15)
    return surf,

if __name__ == "__main__":
    fig, ax = init_plot()
    anim = FuncAnimation(fig, update, frames=200, interval=60, blit=False)
    plt.show()
