import numpy as np
import baseline
import RL_Algorithm

data = dict(np.load("mixed.npz"))
results = {}
for name, algo in [("bc", baseline), ("cql", RL_Algorithm)]:
    results[name] = [algo.train(data, seed) for seed in range(3)]

np.savez("results.npz", **results)