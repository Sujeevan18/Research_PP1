from stable_baselines3 import PPO
from env import MaintenanceEnv

env = MaintenanceEnv()

model = PPO("MlpPolicy", env, verbose=1)

model.learn(total_timesteps=5000)

model.save("models/ppo_maintenance_agent")

print("Training complete")