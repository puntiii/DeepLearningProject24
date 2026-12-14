import gymnasium as gym
from time import sleep
import numpy as np

human = False

def direction(s):
    return int(s[3] > 0) # returns the direction in which the pole falls

def lookAtSpeed(s):
    if 0.33 * abs(s[1]) > abs(s[3]) and abs(s[2]) < 0.05 and abs(s[0]) < 0.1:
        return 1 - direction(s)
    else:
        return direction(s)
    
def angleAndSpeed(s):
    return int(s[2] + s[3] > 0) 


def expert(s):
    x, x_dot, theta, theta_dot = s
    return int(theta + 0.5*theta_dot + 0.01*x + 0.1*x_dot > 0)

def dataset(method, eps = 0.1, n_steps=40_000, seed = 42):
    env = gym.make("CartPole-v1")
    if human:
        env = gym.make("CartPole-v1", render_mode="human")
    rng = np.random.default_rng(seed) # seed for same dataset
    data = {k : [] for k in ["s", "a", "r", "s2", "done"]}
    s, _ = env.reset(seed=seed)
    reward = 0
    rounds = []
    for i in range(n_steps):
        action = int(rng.integers(2)) if rng.random() < eps else method(s)
        if human:
            print(f"Step: {i}, State: {s}, Action: {action}")
        s2, r, terminated, truncated, _ = env.step(action)
        for k, v in zip(data, (s, action, r, s2, terminated)):   
            data[k].append(v)
        s = env.reset()[0] if (terminated or truncated) else s2
        if terminated or truncated:
            rounds.append(reward)
            reward = 0
        else:
            reward += 1
        if human:
            sleep(0.01)
    print(f"Mean reward: {np.mean(rounds)} for method {method.__name__}")
    return {k: np.array(v) for k, v in data.items()}

parts = [
    dataset(lookAtSpeed),
    dataset(direction),
    dataset(angleAndSpeed),
]

full_dataset = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

print(f"datapoints: {len(full_dataset['s'])}")   # 120000
np.savez("mixed.npz", **full_dataset)
    