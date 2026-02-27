import torch
import matplotlib.pyplot as plt
import numpy as np

def show_heatmaps(matrices, xlabel, ylabel, titles=None,
                  figsize=(2.5, 2.5), cmap='Reds'):
    """Show heatmaps of matrices without d2l."""
    # matrices: (num_rows, num_cols, height, width)
    num_rows, num_cols, _, _ = matrices.shape

    fig, axes = plt.subplots(
        num_rows,
        num_cols,
        figsize=figsize,
        sharex=True,
        sharey=True,
        squeeze=False
    )

    for i in range(num_rows):
        for j in range(num_cols):
            ax = axes[i][j]
            matrix = matrices[i, j]

            # support both torch.Tensor and numpy.ndarray
            if hasattr(matrix, "detach"):
                data = matrix.detach().cpu().numpy()
            else:
                data = np.asarray(matrix)

            pcm = ax.imshow(data, cmap=cmap)

            if i == num_rows - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(ylabel)
            if titles:
                ax.set_title(titles[j])

    fig.colorbar(pcm, ax=axes, shrink=0.6)
    plt.show()

attention_weights = torch.eye(10).reshape((1, 1, 10, 10))
show_heatmaps(attention_weights, xlabel='Keys', ylabel='Queries')

attention_weights = torch.rand(10, 10) # generate 10x10 random matrix
m = torch.nn.Softmax(dim=0) # softmax on dim0
out = m(attention_weights) # apply softmax

# the following two lines are simply borrowed from the example
attention_weights = out.reshape((1, 1, 10, 10))
show_heatmaps(attention_weights, xlabel='Keys', ylabel='Queries')