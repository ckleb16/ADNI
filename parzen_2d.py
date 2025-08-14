import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def main() -> None:
    # Random generator for reproducibility (optional)
    rng = np.random.default_rng(0)

    # Parameters
    bin1 = 8
    bin2 = 10
    sigma = 0.5

    # Generate data (replicating MATLAB code)
    # dataClass1: first column in [-0.5, +0.5), second column linear with age 65..84.8 (100 points)
    dist1 = rng.random((100, 1)) - 0.5
    age1 = np.linspace(65.0, 84.8, 100).reshape(-1, 1)
    dataClass1 = np.hstack([dist1, age1])

    # dataClass2: first column in [-1, +1), second column linear with age 65..84.75 (80 points)
    dist2 = 2.0 * rng.random((80, 1)) - 1.0
    age2 = np.linspace(65.0, 84.75, 80).reshape(-1, 1)
    dataClass2 = np.hstack([dist2, age2])

    # Create a meshgrid using 1-based indices to mirror MATLAB behavior
    x, y = np.meshgrid(np.arange(1, bin2 + 1), np.arange(1, bin1 + 1))
    cx = int(np.round(bin2 / 2.0))
    cy = int(np.round(bin1 / 2.0))

    gmat = np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sigma * sigma)))
    gmat = gmat / gmat.sum()  # normalize

    # Bin edges are min and max across both classes
    dist_all = np.concatenate([dataClass1[:, 0], dataClass2[:, 0]])
    age_all = np.concatenate([dataClass1[:, 1], dataClass2[:, 1]])
    edges1 = np.linspace(dist_all.min(), dist_all.max(), bin1 + 1)
    edges2 = np.linspace(age_all.min(), age_all.max(), bin2 + 1)

    # Accumulate Parzen windows separately for each class
    hist2D_class1 = np.zeros((bin1, bin2), dtype=float)
    hist2D_class2 = np.zeros((bin1, bin2), dtype=float)

    # Helper to add a Gaussian centered at (b1, b2) in 1-based bin coordinates
    def add_gaussian_at(hist: np.ndarray, b1_1based: int, b2_1based: int) -> None:
        hist += np.exp(-(((x - b2_1based) ** 2 + (y - b1_1based) ** 2) / (2.0 * sigma * sigma)))

    # Loop through class 1 data
    for v1, v2 in dataClass1:
        # Find bin indices replicating MATLAB: edges[i] <= v < edges[i+1]
        i1 = np.searchsorted(edges1, v1, side='right') - 1
        i2 = np.searchsorted(edges2, v2, side='right') - 1
        if 0 <= i1 < bin1 and 0 <= i2 < bin2:
            add_gaussian_at(hist2D_class1, i1 + 1, i2 + 1)

    # Normalize
    sum1 = hist2D_class1.sum()
    prob_2D_class1 = hist2D_class1 / sum1 if sum1 > 0 else hist2D_class1

    # Loop through class 2 data
    for v1, v2 in dataClass2:
        i1 = np.searchsorted(edges1, v1, side='right') - 1
        i2 = np.searchsorted(edges2, v2, side='right') - 1
        if 0 <= i1 < bin1 and 0 <= i2 < bin2:
            add_gaussian_at(hist2D_class2, i1 + 1, i2 + 1)

    # Normalize
    sum2 = hist2D_class2.sum()
    prob_2D_class2 = hist2D_class2 / sum2 if sum2 > 0 else hist2D_class2

    # --- Plotting ---
    # Figure 100: Gaussian Parzen Window
    fig1 = plt.figure(100, figsize=(10, 8))
    ax1 = fig1.add_subplot(2, 2, 1, projection='3d')
    ax1.plot_surface(x, y, gmat, cmap='viridis')
    ax1.set_xticks(np.arange(1, bin2 + 1))
    ax1.set_yticks(np.arange(1, bin1 + 1))
    ax1.set_xticklabels([f"{e:.1f}" for e in edges2[:-1]])
    ax1.set_yticklabels([f"{e:.2f}" for e in edges1[:-1]])
    ax1.set_xlabel('age', fontsize=12)
    ax1.set_ylabel('(SUVR) dist', fontsize=12)
    ax1.set_zlabel('Gaussian', fontsize=12)
    ax1.set_title('Gaussian Parzen Window', fontsize=14)
    ax1.set_xlim(1, bin2)
    ax1.set_ylim(1, bin1)

    # Figure 200: Probability maps and meshes
    fig2, axes = plt.subplots(2, 2, num=200, figsize=(14, 10), subplot_kw={})

    # Subplot 2,1: Class 1 heatmap
    im1 = axes[0, 0].imshow(
        prob_2D_class1,
        origin='lower',
        aspect='equal',
        extent=(1, bin2, 1, bin1),
        cmap='viridis',
    )
    axes[0, 0].set_xticks(np.arange(1, bin2 + 1))
    axes[0, 0].set_yticks(np.arange(1, bin1 + 1))
    axes[0, 0].set_xticklabels([f"{e:.1f}" for e in edges2[:-1]])
    axes[0, 0].set_yticklabels([f"{e:.2f}" for e in edges1[:-1]])
    axes[0, 0].set_xlabel('age', fontsize=12)
    axes[0, 0].set_ylabel('(SUVR) dist', fontsize=12)
    axes[0, 0].set_title('Class 1 with Gaussian Parzen', fontsize=14)
    fig2.colorbar(im1, ax=axes[0, 0])
    axes[0, 0].set_xlim(1, bin2)
    axes[0, 0].set_ylim(1, bin1)

    # Subplot 2,2: Class 1 mesh (3D)
    ax_mesh1 = fig2.add_subplot(2, 2, 2, projection='3d')
    ax_mesh1.plot_surface(x, y, prob_2D_class1, cmap='viridis')
    ax_mesh1.set_xticks(np.arange(1, bin2 + 1))
    ax_mesh1.set_yticks(np.arange(1, bin1 + 1))
    ax_mesh1.set_xticklabels([f"{e:.1f}" for e in edges2[:-1]])
    ax_mesh1.set_yticklabels([f"{e:.2f}" for e in edges1[:-1]])
    ax_mesh1.set_xlabel('age', fontsize=12)
    ax_mesh1.set_ylabel('(SUVR) dist', fontsize=12)
    ax_mesh1.set_zlabel('Probability', fontsize=12)
    ax_mesh1.set_title('Class1 With Gaussian Parzen', fontsize=14)
    ax_mesh1.set_xlim(1, bin2)
    ax_mesh1.set_ylim(1, bin1)
    ax_mesh1.set_zlim(0, 0.06)

    # Subplot 2,3: Class 2 heatmap
    im2 = axes[1, 0].imshow(
        prob_2D_class2,
        origin='lower',
        aspect='equal',
        extent=(1, bin2, 1, bin1),
        cmap='viridis',
    )
    axes[1, 0].set_xticks(np.arange(1, bin2 + 1))
    axes[1, 0].set_yticks(np.arange(1, bin1 + 1))
    axes[1, 0].set_xticklabels([f"{e:.1f}" for e in edges2[:-1]])
    axes[1, 0].set_yticklabels([f"{e:.2f}" for e in edges1[:-1]])
    axes[1, 0].set_xlabel('age', fontsize=12)
    axes[1, 0].set_ylabel('(SUVR) dist', fontsize=12)
    axes[1, 0].set_title('Class2 With Gaussian Parzen', fontsize=14)
    fig2.colorbar(im2, ax=axes[1, 0])
    axes[1, 0].set_xlim(1, bin2)
    axes[1, 0].set_ylim(1, bin1)

    # Subplot 2,4: Class 2 mesh (3D)
    ax_mesh2 = fig2.add_subplot(2, 2, 4, projection='3d')
    ax_mesh2.plot_surface(x, y, prob_2D_class2, cmap='viridis')
    ax_mesh2.set_xticks(np.arange(1, bin2 + 1))
    ax_mesh2.set_yticks(np.arange(1, bin1 + 1))
    ax_mesh2.set_xticklabels([f"{e:.1f}" for e in edges2[:-1]])
    ax_mesh2.set_yticklabels([f"{e:.2f}" for e in edges1[:-1]])
    ax_mesh2.set_xlabel('age', fontsize=12)
    ax_mesh2.set_ylabel('(SUVR) dist', fontsize=12)
    ax_mesh2.set_zlabel('Probability', fontsize=12)
    ax_mesh2.set_title('Class2 With Gaussian Parzen', fontsize=14)
    ax_mesh2.set_xlim(1, bin2)
    ax_mesh2.set_ylim(1, bin1)
    ax_mesh2.set_zlim(0, 0.06)

    fig1.tight_layout()
    fig2.tight_layout()

    out1 = '/workspace/gaussian_parzen_window.png'
    out2 = '/workspace/class_parzen_probabilities.png'
    fig1.savefig(out1, dpi=150)
    fig2.savefig(out2, dpi=150)

    print(f'Saved: {out1}')
    print(f'Saved: {out2}')


if __name__ == '__main__':
    main()