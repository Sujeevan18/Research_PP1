from env import MaintenanceEnv

env = MaintenanceEnv()
obs, info = env.reset()

print("Initial state:", obs)

for i in range(10):
    action = env.action_space.sample()
    next_obs, reward, terminated, truncated, info = env.step(action)

    print(f"Step {i}")
    print("Action:", action)
    print("Next state:", next_obs)
    print("Reward:", reward)
    print("Terminated:", terminated, "Truncated:", truncated)
    print("-" * 50)

    obs = next_obs
    if terminated or truncated:
        break