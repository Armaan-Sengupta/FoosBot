"""Training helpers for Stable-Baselines3."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from sim.envs.env import FoosballEnv


def make_foosball_fn(
    *,
    task: str = "B",
    constraint: str = "none",
    seed: int = 0,
    rank: int = 0,
    **env_kwargs: Any,
) -> Callable[[], gym.Env]:
    def _thunk() -> gym.Env:
        env = FoosballEnv(task=task, constraint=constraint, **env_kwargs)
        env.reset(seed=seed + rank)
        # Monitor tracks episode reward for the training log. No file is written.
        return Monitor(env)

    return _thunk


def build_vec_env(
    n_envs: int = 4,
    *,
    task: str = "B",
    constraint: str = "none",
    seed: int = 0,
    use_subprocess: bool = False,
    **env_kwargs: Any,
) -> DummyVecEnv | SubprocVecEnv:
    fns = [
        make_foosball_fn(
            task=task,
            constraint=constraint,
            seed=seed,
            rank=i,
            **env_kwargs,
        )
        for i in range(n_envs)
    ]
    if use_subprocess and n_envs > 1:
        return SubprocVecEnv(fns)
    return DummyVecEnv(fns)


class _SaveModelCallback(BaseCallback):
    """Overwrite one zip when the eval score improves."""

    def __init__(self, path: Path) -> None:
        super().__init__(verbose=0)
        self.path = str(path)

    def _on_step(self) -> bool:
        self.model.save(self.path)
        return True


def env_kwargs_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Map YAML training fields onto FoosballEnv constructor kwargs."""
    keys = (
        "away_policy",
        "domain_rand",
        "control_rod",
        "obs_mode",
        "reset_mode",
        "ball_track",
        "touch",
        "ball_progress",
    )
    kwargs: dict[str, Any] = {}
    for key in keys:
        if key in config and config[key] is not None:
            kwargs[key] = config[key]
    return kwargs


# Backwards-compatible alias.
_env_kwargs_from_config = env_kwargs_from_config


def train_ppo(
    config: dict[str, Any],
    *,
    output_dir: str | Path,
) -> PPO:
    """Train PPO and write two files into output_dir.

    model.zip is the policy with the best eval score so far, replaced in place.
    evaluations.npz is the test score at each eval. Nothing else is written.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.zip"

    seed = int(config.get("seed", 0))
    env_kwargs = env_kwargs_from_config(config)
    env = build_vec_env(
        n_envs=int(config.get("n_envs", 4)),
        task=config.get("task", "B"),
        constraint=config.get("constraint", "none"),
        seed=seed,
        use_subprocess=bool(config.get("use_subprocess", False)),
        **env_kwargs,
    )
    eval_env = build_vec_env(
        n_envs=1,
        task=config.get("task", "B"),
        constraint=config.get("constraint", "none"),
        seed=seed + 10_000,
        **env_kwargs,
    )

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=float(config.get("learning_rate", 3e-4)),
        n_steps=int(config.get("n_steps", 1024)),
        batch_size=int(config.get("batch_size", 256)),
        n_epochs=int(config.get("n_epochs", 10)),
        gamma=float(config.get("gamma", 0.99)),
        gae_lambda=float(config.get("gae_lambda", 0.95)),
        clip_range=float(config.get("clip_range", 0.2)),
        target_kl=None if config.get("target_kl") is None else float(config["target_kl"]),
        ent_coef=float(config.get("entropy", 0.01)),
        verbose=1,
        seed=seed,
        device=config.get("device", "auto"),
    )

    eval_cb = EvalCallback(
        eval_env,
        callback_on_new_best=_SaveModelCallback(model_path),
        log_path=str(output_dir),
        eval_freq=max(1, int(config.get("eval_freq", 10_000)) // int(config.get("n_envs", 4))),
        n_eval_episodes=int(config.get("n_eval_episodes", 5)),
        deterministic=True,
    )

    model.learn(
        total_timesteps=int(config.get("total_timesteps", 100_000)),
        callback=eval_cb,
        progress_bar=bool(config.get("progress_bar", False)),
    )
    # A run shorter than the first eval never triggers the callback.
    if not model_path.exists():
        model.save(str(model_path))
    env.close()
    eval_env.close()
    return model


def train_sac(config: dict[str, Any], *, output_dir: str | Path) -> SAC:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = build_vec_env(
        n_envs=1,
        task=config.get("task", "B"),
        constraint=config.get("constraint", "none"),
        seed=int(config.get("seed", 0)),
        away_policy=config.get("away_policy", "scripted"),
    )
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=float(config.get("learning_rate", 3e-4)),
        buffer_size=int(config.get("buffer_size", 100_000)),
        batch_size=int(config.get("batch_size", 256)),
        gamma=float(config.get("gamma", 0.99)),
        tau=float(config.get("tau", 0.005)),
        verbose=1,
        seed=int(config.get("seed", 0)),
        device=config.get("device", "auto"),
    )
    model.learn(total_timesteps=int(config.get("total_timesteps", 100_000)))
    model.save(str(output_dir / "model.zip"))
    env.close()
    return model


def load_ppo(path: str | Path) -> PPO:
    return PPO.load(str(path))


def sb3_policy_fn(model: PPO | SAC) -> Callable[[np.ndarray], np.ndarray]:
    def _policy(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    return _policy
