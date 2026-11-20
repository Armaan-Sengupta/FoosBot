"""Compare scripted, random and idle controllers on identical drill starts."""
import argparse
from pathlib import Path

import numpy as np
import yaml

from sim.envs.debug import StateLogger
from sim.envs.env import FoosballEnv
from sim.training import env_kwargs_from_config


def scripted(env, obs, step):
    kick = -1.0 if 5 <= step < 17 else 0.0
    if env.drill == "finish":
        return [np.clip(35 * (obs[1] - obs[6]), -1, 1), -1.0 if 12 <= step < 25 else 0.0]
    # Align the upper forward figure with the midfield feed.
    slide = np.clip(18 * (-0.08 - obs[18]), -1, 1)
    forward_kick = 1.0 if step < 8 else -1.0
    return [0, kick, slide, forward_kick]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ppo_finish.yaml")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--traces", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    env = FoosballEnv(**env_kwargs_from_config(cfg))
    for name in ("idle", "random", "scripted"):
        counts = dict.fromkeys(("pass_attempted", "received", "gate_shot"), 0)
        saved = set()
        for seed in range(args.seed, args.seed + args.episodes):
            obs, _ = env.reset(seed=seed)
            env.action_space.seed(seed)
            log = StateLogger()
            for step in range(env.max_episode_steps):
                action = np.zeros(env.action_space.shape)
                if name == "scripted":
                    action = scripted(env, obs, step)
                elif name == "random":
                    action = env.action_space.sample()
                obs, reward, done, timeout, info = env.step(action)
                if args.traces and len(saved) < 2:
                    log.log(env, action, reward, info)
                if done or timeout:
                    break
            for key in counts:
                counts[key] += int(info[key])
            result = "success" if info["gate_shot"] else "miss"
            if args.traces and result not in saved:
                log.save(args.traces / f"{name}-{seed}-{result}.json")
                saved.add(result)
        print(name, counts, "episodes", args.episodes)
    env.close()


if __name__ == "__main__":
    main()
