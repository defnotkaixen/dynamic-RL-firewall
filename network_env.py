import gym
from gym import spaces
import numpy as np

class NetworkFirewallEnv(gym.Env):
    """
    Offline RL environment for UNSW-NB15 dataset.
    Action:
      0 = ALLOW
      1 = DROP
    Reward incentivizes correct security decisions.
    """
    metadata = {"render.modes": ["human"]}

    def __init__(self, X, y):
        super().__init__()

        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.n_samples = len(X)
        self.n_features = X.shape[1]

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.n_features,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)

        self.indices = np.arange(self.n_samples)
        self.current = 0

    def reset(self):
        np.random.shuffle(self.indices)
        self.current = 0
        return self.X[self.indices[self.current]]

    def step(self, action):
        idx = self.indices[self.current]
        label = self.y[idx]

        # Reward logic
        if label == 1:         # malign
            reward = 5 if action == 1 else -10
        else:                  # benign
            reward = 2 if action == 0 else -3

        self.current += 1
        done = self.current >= self.n_samples

        next_obs = (
            self.X[self.indices[self.current]] if not done 
            else np.zeros(self.n_features, dtype=np.float32)
        )

        return next_obs, reward, done, {"label": int(label)}
