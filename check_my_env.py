from stable_baselines3.common.env_checker import check_env
from env import MaintenanceEnv

env = MaintenanceEnv()
check_env(env, warn=True)

print("Environment check passed.")