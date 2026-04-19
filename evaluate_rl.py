from stable_baselines3 import PPO
from env import MaintenanceEnv

env = MaintenanceEnv()

model = PPO.load("models/ppo_maintenance_agent")

obs, info = env.reset()

for i in range(10):
    action, _ = model.predict(obs)
    obs, reward, terminated, truncated, info = env.step(action)

    print("Action:", action, "Reward:", reward)

    if terminated or truncated:
        break