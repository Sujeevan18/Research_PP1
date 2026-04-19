import numpy as np
import gymnasium as gym
from gymnasium import spaces


class MaintenanceEnv(gym.Env):
    """
    RL environment for an autonomous maintenance supervisor agent.

    State:
        [risk_24h, risk_48h, risk_72h, rul, anomaly_score, maintenance_flag]

    Actions:
        0 = continue
        1 = monitor
        2 = inspect
        3 = maintenance
        4 = stop
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, max_steps: int = 50):
        super().__init__()

        self.max_steps = max_steps
        self.current_step = 0

        # 5 discrete actions
        self.action_space = spaces.Discrete(5)

        # State bounds
        # risk values: 0 to 1
        # rul: 0 to 150
        # anomaly: 0 to 1
        # maintenance_flag: 0 or 1
        low = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        high = np.array([1.0, 1.0, 1.0, 150.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.state = None

    def _get_obs(self):
        return np.array(self.state, dtype=np.float32)

    def _simulate_initial_state(self):
        # Start from a semi-random engine condition
        risk_24h = np.random.uniform(0.05, 0.25)
        risk_48h = min(1.0, risk_24h + np.random.uniform(0.05, 0.15))
        risk_72h = min(1.0, risk_48h + np.random.uniform(0.05, 0.15))
        rul = np.random.uniform(80, 140)
        anomaly_score = np.random.uniform(0.05, 0.25)
        maintenance_flag = 0.0

        return [risk_24h, risk_48h, risk_72h, rul, anomaly_score, maintenance_flag]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.state = self._simulate_initial_state()
        info = {}
        return self._get_obs(), info

    def step(self, action):
        self.current_step += 1

        risk_24h, risk_48h, risk_72h, rul, anomaly_score, maintenance_flag = self.state

        reward = 0.0
        terminated = False
        truncated = False

        # Base health progression
        degradation = np.random.uniform(0.01, 0.04)
        anomaly_change = np.random.uniform(0.0, 0.03)

        # Default progression if machine continues degrading
        risk_24h = min(1.0, risk_24h + degradation)
        risk_48h = min(1.0, risk_48h + degradation + 0.01)
        risk_72h = min(1.0, risk_72h + degradation + 0.02)
        rul = max(0.0, rul - np.random.uniform(1.0, 4.0))
        anomaly_score = min(1.0, anomaly_score + anomaly_change)
        maintenance_flag = 0.0

        # Apply action effects
        if action == 0:  # continue
            reward += 5.0  # cheap in short term
            if risk_72h > 0.75 or anomaly_score > 0.75:
                reward -= 25.0  # risky to continue in bad state

        elif action == 1:  # monitor
            reward += 3.0
            reward -= 2.0  # monitoring cost
            if 0.35 <= risk_72h <= 0.75:
                reward += 6.0  # sensible in moderate risk range

        elif action == 2:  # inspect
            reward -= 6.0  # inspection cost
            if 0.45 <= risk_72h <= 0.80 or anomaly_score > 0.5:
                reward += 12.0  # good use of inspection
            else:
                reward -= 4.0

        elif action == 3:  # maintenance
            reward -= 15.0  # maintenance cost
            risk_24h = max(0.0, risk_24h - np.random.uniform(0.20, 0.35))
            risk_48h = max(0.0, risk_48h - np.random.uniform(0.20, 0.35))
            risk_72h = max(0.0, risk_72h - np.random.uniform(0.20, 0.40))
            anomaly_score = max(0.0, anomaly_score - np.random.uniform(0.20, 0.40))
            rul = min(150.0, rul + np.random.uniform(10.0, 25.0))
            maintenance_flag = 1.0

            if risk_72h > 0.55 or rul < 35:
                reward += 20.0  # good preventive maintenance timing
            else:
                reward -= 8.0  # unnecessary maintenance

        elif action == 4:  # stop
            reward -= 25.0  # heavy downtime cost
            maintenance_flag = 1.0
            if risk_72h > 0.85 or anomaly_score > 0.85:
                reward += 30.0  # justified emergency stop
            else:
                reward -= 10.0

        # Failure condition
        failure_probability = 0.0
        if risk_72h > 0.90:
            failure_probability += 0.35
        if anomaly_score > 0.90:
            failure_probability += 0.25
        if rul < 10:
            failure_probability += 0.30
        if action == 0 and risk_72h > 0.80:
            failure_probability += 0.20

        if np.random.rand() < failure_probability:
            reward -= 100.0
            terminated = True

        # Good health reward
        if risk_72h < 0.30 and anomaly_score < 0.30 and rul > 60:
            reward += 5.0

        # Episode end conditions
        if rul <= 0:
            reward -= 80.0
            terminated = True

        if self.current_step >= self.max_steps:
            truncated = True

        self.state = [risk_24h, risk_48h, risk_72h, rul, anomaly_score, maintenance_flag]
        info = {}

        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        action_names = ["continue", "monitor", "inspect", "maintenance", "stop"]
        print(f"Step={self.current_step}, State={self.state}")