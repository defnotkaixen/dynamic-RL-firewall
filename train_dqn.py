import random
from collections import deque

import numpy as np
import tensorflow as tf
from tensorflow import keras

from network_env import NetworkFirewallEnv

# ===============================
# 1. Load preprocessed data
# ===============================
X_full = np.load("X_train.npy")
y_full = np.load("y_train.npy")

# ---- Build a BALANCED subset for RL ----
benign_idx = np.where(y_full == 0)[0]
attack_idx = np.where(y_full == 1)[0]

# choose same number from both (up to 10k each)
samples_per_class = min(len(benign_idx), len(attack_idx), 10000)

print("Total benign:", len(benign_idx))
print("Total attack:", len(attack_idx))
print("Using per class:", samples_per_class)

rng = np.random.default_rng(seed=42)
sel_benign = rng.choice(benign_idx, size=samples_per_class, replace=False)
sel_attack = rng.choice(attack_idx, size=samples_per_class, replace=False)

sel_indices = np.concatenate([sel_benign, sel_attack])
rng.shuffle(sel_indices)

X_train = X_full[sel_indices]
y_train = y_full[sel_indices]

print("Balanced training shape:", X_train.shape, y_train.shape)

# Create environment
env = NetworkFirewallEnv(X_train, y_train)
state_dim = env.n_features
num_actions = env.action_space.n


# ===============================
# 2. Build Q-network
# ===============================
def build_q_network():
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(state_dim,)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(num_actions, activation="linear"),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


q_network = build_q_network()
target_network = build_q_network()
target_network.set_weights(q_network.get_weights())

# ===============================
# 3. DQN hyperparameters
# ===============================
gamma = 0.99
epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.995

batch_size = 128
replay_buffer = deque(maxlen=50000)


def select_action(state):
    """ε-greedy policy"""
    if np.random.rand() < epsilon:
        return env.action_space.sample()
    q_values = q_network.predict(state[np.newaxis, :], verbose=0)[0]
    return int(np.argmax(q_values))


def train_step():
    """One gradient update from replay buffer"""
    if len(replay_buffer) < batch_size:
        return

    batch = random.sample(replay_buffer, batch_size)
    states, actions, rewards, next_states, dones = map(np.array, zip(*batch))

    q_values = q_network.predict(states, verbose=0)
    next_q_values = target_network.predict(next_states, verbose=0)

    for i in range(batch_size):
        target = rewards[i]
        if not dones[i]:
            target += gamma * np.max(next_q_values[i])
        q_values[i, actions[i]] = target

    q_network.fit(states, q_values, verbose=0)


# ===============================
# 4. Training loop
# ===============================
num_episodes = 8  # adjust later when it's stable

for episode in range(num_episodes):
    state = env.reset()
    episode_reward = 0.0
    correct = 0
    total = 0
    done = False
    step_count = 0

    while not done:
        action = select_action(state)
        next_state, reward, done, info = env.step(action)

        label = info["label"]
        if (label == 0 and action == 0) or (label == 1 and action == 1):
            correct += 1
        total += 1

        replay_buffer.append((state, action, reward, next_state, done))
        state = next_state
        episode_reward += reward
        step_count += 1

        # Train every 10 steps to reduce cost
        if step_count % 10 == 0:
            train_step()

        # Progress print every 2000 steps
        if step_count % 2000 == 0:
            acc_so_far = correct / total if total > 0 else 0.0
            print(
                f"  Episode {episode+1} | Step {step_count} | "
                f"Partial acc: {acc_so_far*100:.2f}%"
            )

    # End of episode
    target_network.set_weights(q_network.get_weights())

    if epsilon > epsilon_min:
        epsilon *= epsilon_decay

    accuracy = correct / total if total > 0 else 0.0
    print(
        f"Episode {episode+1}/{num_episodes} | "
        f"Reward: {episode_reward:.2f} | "
        f"Accuracy: {accuracy*100:.2f}% | "
        f"Epsilon: {epsilon:.3f}"
    )

# ===============================
# 5. Save model
# ===============================
q_network.save("rl_firewall_policy.h5")
print("\n🔥 Training complete — Policy saved as rl_firewall_policy.h5")
