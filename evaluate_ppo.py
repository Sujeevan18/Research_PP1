from stable_baselines3 import PPO
from env import MaintenanceEnv

ACTION_NAMES = {
    0: "continue",
    1: "monitor",
    2: "inspect",
    3: "maintenance",
    4: "stop"
}

env = MaintenanceEnv()
model = PPO.load("ppo_maintenance_model")

obs, info = env.reset()
done = False
total_reward = 0

while not done:
    action, _ = model.predict(obs, deterministic=True)
    next_obs, reward, terminated, truncated, info = env.step(action)

    print("State:", obs)
    print("Action:", ACTION_NAMES[int(action)])
    print("Reward:", reward)
    print("-" * 50)

    obs = next_obs
    total_reward += reward
    done = terminated or truncated

print("Total episode reward:", total_reward)