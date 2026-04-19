from stable_baselines3 import PPO
from env import MaintenanceEnv

env = MaintenanceEnv()

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=1024,
    batch_size=64,
    gamma=0.99
)

model.learn(total_timesteps=5000)
model.save("ppo_maintenance_model")

print("Training finished and model saved.")