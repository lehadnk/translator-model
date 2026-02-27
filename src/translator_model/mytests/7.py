import numpy as np
import torch

torch.random.manual_seed(42)

def k_means(data, k):
    data = torch.tensor(data)
    mins = data.min(dim=0).values
    maxs = data.max(dim=0).values
    centroids = torch.rand(k, data.shape[1]) * (maxs - mins) + mins

    iter = 0
    while True:
        distances = torch.sqrt(torch.sum((data.unsqueeze(1) - centroids.unsqueeze(0)) ** 2, dim=2))
        nearest_points = torch.argmin(distances, dim=1)

        c_old = centroids.clone()
        for idx in range(centroids.shape[0]):
            mask = nearest_points == idx
            cluster_points = data[mask]
            centroids[idx] = torch.mean(cluster_points, dim=0)

        if torch.allclose(centroids, c_old):
                break

        iter += 1
        if iter > 100:
            break

    return nearest_points

k = 2

data = np.array([
    (1, 2),
    (5, 5),
    (1, 1.5),
    (8, 8.5)
])

print(k_means(data, k))