import numpy as np

data = np.load("results/sigma_grid_200steps.npz")
print(data["regrets"].shape)
print(data["noises"])

final = data["regrets"][:, :, :, -1]
print(final.mean(axis=2))