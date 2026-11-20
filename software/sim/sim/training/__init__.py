"""Training helpers for Stable-Baselines3."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

import yaml
import warnings
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from sim.envs.env import FoosballEnv

# Episode-end keys recorded by Monitor into SB3 rollout logs (e.g. rollout/home_goal_mean).
MONITOR_INFO_KEYWORDS = (
    "home_goal",
    "away_goal",
    "oob",
    "touched",
    "touch_count",
    # Track / follow intent proxies (sticky episode stats from FoosballEnv.info).
    "track_err",
    "track_err0",
    "track_err_touch",
    "t_touch",
)

# Kick-timing → lateral-interception micro-curriculum (home_fwd).
STAGE_1A_MEAN_REWARD_TARGET = 0.70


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
        return Monitor(env, info_keywords=MONITOR_INFO_KEYWORDS)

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


def wrap_normalize(
    venv: DummyVecEnv | SubprocVecEnv,
    *,
    training: bool = True,
) -> VecNormalize:
    """Normalize observations; normalize rewards only while training.

    Training uses unit-variance advantages via reward normalization. Eval envs
    keep norm_reward=False (and callers also force that) so Monitor / eval logs
    stay in raw reward units.
    """
    return VecNormalize(
        venv,
        training=training,
        norm_obs=True,
        norm_reward=training,
        clip_obs=10.0,
    )


class _SaveModelCallback(BaseCallback):
    """Overwrite model + VecNormalize stats when eval improves."""

    def __init__(
        self,
        path: Path,
        vec_normalize: VecNormalize | None = None,
        *,
        vec_path: Path | None = None,
    ) -> None:
        super().__init__(verbose=0)
        self.path = str(path)
        self.vec_normalize = vec_normalize
        if vec_path is not None:
            self.vec_path = str(vec_path)
        else:
            self.vec_path = str(path.with_name("vecnormalize.pkl")) if path else None

    def _on_step(self) -> bool:
        self.model.save(self.path)
        if self.vec_normalize is not None and self.vec_path is not None:
            self.vec_normalize.save(self.vec_path)
        return True


class _OutcomeLogCallback(BaseCallback):
    """Push Monitor info_keywords means into the SB3 stdout / logger table."""

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        buf = getattr(self.model, "ep_info_buffer", None)
        if not buf:
            return
        for key in MONITOR_INFO_KEYWORDS:
            vals = [ep[key] for ep in buf if key in ep]
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            if not np.isfinite(arr).any():
                continue
            self.logger.record(f"rollout/{key}_mean", float(np.nanmean(arr)))


def env_kwargs_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Map YAML training fields onto FoosballEnv constructor kwargs."""
    keys = (
        "away_policy",
        "away_park",
        "domain_rand",
        "control_rod",
        "obs_mode",
        "control_rods",
        "drill",
        "feed_offset",
        "finish_breadcrumbs",
        "max_episode_steps",
        "reset_mode",
        "require_slide",
        "slide_offset_range",
        "ball_track",
        "touch",
        "touch_forward",
        "oob_penalty",
        "ball_progress",
    )
    kwargs: dict[str, Any] = {}
    for key in keys:
        if key in config and config[key] is not None:
            kwargs[key] = config[key]
    return kwargs


# Backwards-compatible alias.
_env_kwargs_from_config = env_kwargs_from_config


def _make_train_eval_envs(
    config: dict[str, Any],
    env_kwargs: dict[str, Any],
    *,
    seed: int,
) -> tuple[VecNormalize, VecNormalize]:
    env = wrap_normalize(
        build_vec_env(
            n_envs=int(config.get("n_envs", 4)),
            task=config.get("task", "B"),
            constraint=config.get("constraint", "none"),
            seed=seed,
            use_subprocess=bool(config.get("use_subprocess", False)),
            **env_kwargs,
        ),
        training=True,
    )
    eval_env = wrap_normalize(
        build_vec_env(
            n_envs=1,
            task=config.get("task", "B"),
            constraint=config.get("constraint", "none"),
            seed=seed + 10_000,
            **env_kwargs,
        ),
        training=False,
    )
    # Keep eval observations on the live training normalization stats.
    eval_env.obs_rms = env.obs_rms
    eval_env.training = False
    eval_env.norm_reward = False
    return env, eval_env


def _load_vecnormalize(
    path: Path,
    venv: DummyVecEnv | SubprocVecEnv,
    *,
    training: bool,
) -> VecNormalize:
    """Load VecNormalize stats onto ``venv``; keep reward norm on while training."""
    env = VecNormalize.load(str(path), venv)
    env.training = training
    env.norm_reward = training
    return env


def _make_ppo(config: dict[str, Any], env: VecNormalize, *, seed: int) -> PPO:
    log_std_init = float(config.get("log_std_init", -1.0))
    return PPO(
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
        policy_kwargs={"log_std_init": log_std_init},
        verbose=1,
        seed=seed,
        device=config.get("device", "auto"),
    )


def _run_ppo_stage(
    config: dict[str, Any],
    *,
    output_dir: Path,
    stage_name: str,
    model_path: Path,
    vec_path: Path,
    timesteps: int,
    require_slide: bool,
    resume_model: Path | None = None,
    resume_vecnorm: Path | None = None,
    seed_offset: int = 0,
) -> tuple[PPO, float, float]:
    """Train one PPO stage; return ``(model, eval_mean, eval_std)``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_log_dir = output_dir / stage_name
    eval_log_dir.mkdir(parents=True, exist_ok=True)

    seed = int(config.get("seed", 0)) + seed_offset
    env_kwargs = env_kwargs_from_config(config)
    env_kwargs["require_slide"] = bool(require_slide)

    print(
        f"\n=== {stage_name}: require_slide={require_slide}, "
        f"timesteps={timesteps}, reset_mode={env_kwargs.get('reset_mode')!r} ==="
    )

    if resume_model is not None or resume_vecnorm is not None:
        if resume_model is None or resume_vecnorm is None:
            raise FileNotFoundError(
                f"{stage_name}: resume requires both model and vecnormalize paths "
                f"(got model={resume_model}, vecnorm={resume_vecnorm})"
            )
        if not resume_model.exists():
            raise FileNotFoundError(f"{stage_name}: missing resume model {resume_model}")
        if not resume_vecnorm.exists():
            raise FileNotFoundError(f"{stage_name}: missing resume vecnorm {resume_vecnorm}")

        raw_env = build_vec_env(
            n_envs=int(config.get("n_envs", 4)),
            task=config.get("task", "B"),
            constraint=config.get("constraint", "none"),
            seed=seed,
            use_subprocess=bool(config.get("use_subprocess", False)),
            **env_kwargs,
        )
        env = _load_vecnormalize(resume_vecnorm, raw_env, training=True)
        raw_eval = build_vec_env(
            n_envs=1,
            task=config.get("task", "B"),
            constraint=config.get("constraint", "none"),
            seed=seed + 10_000,
            **env_kwargs,
        )
        # Fresh wrapper that shares live training obs stats (not a second load).
        eval_env = wrap_normalize(raw_eval, training=False)
        eval_env.obs_rms = env.obs_rms
        eval_env.training = False
        eval_env.norm_reward = False

        model = PPO.load(
            str(resume_model),
            env=env,
            device=config.get("device", "auto"),
        )
        # Keep exploration hyperparams aligned with the current config.
        model.ent_coef = float(config.get("entropy", model.ent_coef))
        print(f"Loaded checkpoint {resume_model.name} + {resume_vecnorm.name}")
    else:
        env, eval_env = _make_train_eval_envs(config, env_kwargs, seed=seed)
        model = _make_ppo(config, env, seed=seed)

    eval_cb = EvalCallback(
        eval_env,
        callback_on_new_best=_SaveModelCallback(model_path, vec_normalize=env, vec_path=vec_path),
        log_path=str(eval_log_dir),
        eval_freq=max(1, int(config.get("eval_freq", 10_000)) // int(config.get("n_envs", 4))),
        n_eval_episodes=int(config.get("n_eval_episodes", 5)),
        deterministic=True,
    )

    model.learn(
        total_timesteps=int(timesteps),
        callback=[eval_cb, _OutcomeLogCallback()],
        progress_bar=bool(config.get("progress_bar", False)),
        reset_num_timesteps=resume_model is None,
    )

    # Always persist the stage-final weights + running norm stats.
    model.save(str(model_path))
    env.save(str(vec_path))

    n_eval = int(config.get("n_eval_episodes", 5))
    mean_r, std_r = evaluate_policy(
        model,
        eval_env,
        n_eval_episodes=n_eval,
        deterministic=True,
        warn=False,
    )
    mean_r = float(mean_r)
    std_r = float(std_r)

    env.close()
    eval_env.close()
    return model, mean_r, std_r


def train_ppo_micro_curriculum(
    config: dict[str, Any],
    *,
    output_dir: str | Path,
    stages: str = "both",
) -> PPO:
    """2-stage home_fwd micro-curriculum: kick timing (1A) then slide (1B).

    Stage 1A: ``require_slide=False`` — ball aimed at the nearest figure.
    Stage 1B: ``require_slide=True`` — load 1A model + VecNormalize, then train
    lateral interception. Artifacts:

    - ``stage_1a_model.zip`` / ``stage_1a_vecnorm.pkl``
    - ``stage_1b_model.zip`` / ``stage_1b_vecnorm.pkl``

    ``stages`` is ``\"1a\"``, ``\"1b\"``, or ``\"both\"``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stages = stages.lower().strip()
    if stages not in ("1a", "1b", "both"):
        raise ValueError(f"stages must be '1a', '1b', or 'both', got {stages!r}")

    stage_1a_steps = int(config.get("stage_1a_timesteps", 200_000))
    stage_1b_steps = int(config.get("stage_1b_timesteps", 400_000))
    stage_1a_slide = bool(config.get("stage_1a_require_slide", False))
    stage_1b_slide = bool(config.get("stage_1b_require_slide", True))

    model_1a = output_dir / "stage_1a_model.zip"
    vec_1a = output_dir / "stage_1a_vecnorm.pkl"
    model_1b = output_dir / "stage_1b_model.zip"
    vec_1b = output_dir / "stage_1b_vecnorm.pkl"

    model: PPO | None = None

    if stages in ("1a", "both"):
        model, mean_r, std_r = _run_ppo_stage(
            config,
            output_dir=output_dir,
            stage_name="stage_1a",
            model_path=model_1a,
            vec_path=vec_1a,
            timesteps=stage_1a_steps,
            require_slide=stage_1a_slide,
            seed_offset=0,
        )
        passed = mean_r >= STAGE_1A_MEAN_REWARD_TARGET
        print(
            f"\nStage 1A summary: eval mean {mean_r:.3f} ± {std_r:.3f} "
            f"(target >= {STAGE_1A_MEAN_REWARD_TARGET:.2f}) "
            f"[{'PASS' if passed else 'BELOW TARGET'}]"
        )
        print(f"Stage 1A artifacts: {model_1a.name}, {vec_1a.name}")
        # Convenience aliases for diagnose / plot scripts.
        shutil.copy2(model_1a, output_dir / "model.zip")
        shutil.copy2(vec_1a, output_dir / "vecnormalize.pkl")

    if stages in ("1b", "both"):
        if not model_1a.exists() or not vec_1a.exists():
            raise FileNotFoundError(
                "Stage 1B needs Stage 1A artifacts "
                f"({model_1a.name} + {vec_1a.name}) in {output_dir}. "
                "Run Stage 1A first or pass --resume-stage-1b only after 1A completed."
            )
        model, mean_r, std_r = _run_ppo_stage(
            config,
            output_dir=output_dir,
            stage_name="stage_1b",
            model_path=model_1b,
            vec_path=vec_1b,
            timesteps=stage_1b_steps,
            require_slide=stage_1b_slide,
            resume_model=model_1a,
            resume_vecnorm=vec_1a,
            seed_offset=1,
        )
        print(f"\nStage 1B summary: eval mean {mean_r:.3f} ± {std_r:.3f}")
        print(f"Stage 1B artifacts: {model_1b.name}, {vec_1b.name}")
        shutil.copy2(model_1b, output_dir / "model.zip")
        shutil.copy2(vec_1b, output_dir / "vecnormalize.pkl")

    if model is None:
        raise RuntimeError(f"No stage ran for stages={stages!r}")
    return model


def train_contact_curriculum(config, output_dir):
    """Carry PPO and observation statistics forward after bilateral mastery."""
    previous = None
    remaining = int(config["total_timesteps"])
    rollout = int(config["n_envs"]) * int(config["n_steps"])
    stages = [("contact", offset) for offset in (0.0, 0.03, 0.05)] + [("finish", 0.05)]
    if config.get("from_contact"):
        previous = Path(config["from_contact"])
        source = yaml.safe_load((previous / "config.yaml").read_text())
        if source.get("drill") != "contact" or source.get("feed_offset") != 0.05:
            raise ValueError("--from-contact requires a 5 cm contact stage directory")
        stages = [("finish", 0.05)]
    for index, (drill, offset) in enumerate(stages):
        stage_config = dict(config, drill=drill, feed_offset=offset)
        while remaining > 0:
            budget = min(remaining, int(config["stage_check_steps"]))
            stage_name = f"{index}_{drill}_{remaining}"
            stage = output_dir / stage_name
            stage.mkdir()
            weights = stage / "model.zip"
            stats = stage / "vecnormalize.pkl"
            (stage / "config.yaml").write_text(yaml.safe_dump(stage_config))
            model, _, _ = _run_ppo_stage(
                stage_config, output_dir=output_dir, stage_name=stage_name,
                model_path=weights, vec_path=stats, timesteps=budget, require_slide=False,
                resume_model=previous / "model.zip" if previous else None,
                resume_vecnorm=previous / "vecnormalize.pkl" if previous else None,
                seed_offset=int(config["total_timesteps"]) - remaining,
            )
            previous = stage
            remaining -= ((budget + rollout - 1) // rollout) * rollout
            env, policy = load_run(stage)
            wins = [0, 0]
            touches = [0, 0]
            counts = [0, 0]
            seed = 30000
            while min(counts) < 25:
                obs, _ = env.reset(seed=seed)
                seed += 1
                side = int(obs[1] >= 0)
                if counts[side] == 25:
                    continue
                counts[side] += 1
                while True:
                    obs, _, done, truncated, info = env.step(policy(obs))
                    if done or truncated:
                        break
                touches[side] += int(info["touched"])
                wins[side] += int(info["touched"] if drill == "contact" else info["gate_shot"])
            env.close()
            print(f"{drill} offset={offset}m: negative {wins[0]}/25, positive {wins[1]}/25", flush=True)
            print(f"Touches: negative {touches[0]}/25, positive {touches[1]}/25", flush=True)
            shutil.copy2(stage / "config.yaml", output_dir / "config.yaml")
            shutil.copy2(weights, output_dir / weights.name)
            shutil.copy2(stats, output_dir / stats.name)
            if min(wins) >= 20:
                break
        if remaining <= 0:
            break
    return model


def train_ppo(
    config: dict[str, Any],
    *,
    output_dir: str | Path,
    stages: str | None = None,
) -> PPO:
    """Train PPO and write artifacts into output_dir.

    When ``micro_curriculum`` is true (or ``stages`` is set), runs the Stage 1A
    → 1B kick-timing / lateral-interception pipeline. Otherwise trains a single
    stage using ``require_slide`` from the config.

    model.zip / vecnormalize.pkl are replaced when eval improves (single-stage)
    or copied from the last completed curriculum stage.
    evaluations.npz is the test score at each eval (under stage_* / for curriculum).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if config.get("contact_curriculum"):
        return train_contact_curriculum(config, output_dir)

    use_curriculum = bool(config.get("micro_curriculum", False)) or stages is not None
    if use_curriculum:
        return train_ppo_micro_curriculum(
            config,
            output_dir=output_dir,
            stages=stages or "both",
        )

    model_path = output_dir / "model.zip"
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config))
    seed = int(config.get("seed", 0))
    env_kwargs = env_kwargs_from_config(config)
    env, eval_env = _make_train_eval_envs(config, env_kwargs, seed=seed)
    model = _make_ppo(config, env, seed=seed)

    eval_cb = EvalCallback(
        eval_env,
        callback_on_new_best=_SaveModelCallback(model_path, vec_normalize=env),
        log_path=str(output_dir),
        eval_freq=max(1, int(config.get("eval_freq", 10_000)) // int(config.get("n_envs", 4))),
        n_eval_episodes=int(config.get("n_eval_episodes", 5)),
        deterministic=True,
    )

    model.learn(
        total_timesteps=int(config.get("total_timesteps", 100_000)),
        callback=[eval_cb, _OutcomeLogCallback()],
        progress_bar=bool(config.get("progress_bar", False)),
    )
    # A run shorter than the first eval never triggers the callback.
    if not model_path.exists():
        model.save(str(model_path))
        env.save(str(output_dir / "vecnormalize.pkl"))
    env.close()
    eval_env.close()
    return model


def train_sac(config: dict[str, Any], *, output_dir: str | Path) -> SAC:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = wrap_normalize(
        build_vec_env(
            n_envs=1,
            task=config.get("task", "B"),
            constraint=config.get("constraint", "none"),
            seed=int(config.get("seed", 0)),
            away_policy=config.get("away_policy", "scripted"),
        ),
        training=True,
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
    env.save(str(output_dir / "vecnormalize.pkl"))
    env.close()
    return model


def load_ppo(path: str | Path) -> PPO:
    return PPO.load(str(path))


def sb3_policy_fn(model: PPO | SAC) -> Callable[[np.ndarray], np.ndarray]:
    def _policy(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    return _policy

def load_run(path, config_path=None, render_mode=None):
    """Restore the PPO policy and frozen preprocessing used during training."""
    path = Path(path)
    if path.is_dir():
        path = path / "model.zip"
    saved = path.parent / "config.yaml"
    cfg = yaml.safe_load((saved if saved.exists() else Path(config_path or "configs/ppo_config.yaml")).read_text())
    env = FoosballEnv(task=cfg.get("task", "B"), constraint=cfg.get("constraint", "none"),
                      render_mode=render_mode, **env_kwargs_from_config(cfg))
    model = load_ppo(path)
    if env.observation_space != model.observation_space or env.action_space != model.action_space:
        raise ValueError("Checkpoint spaces differ from config. Supply its original --config")
    stats = path.parent / "vecnormalize.pkl"
    norm = None
    if stats.exists():
        norm = VecNormalize.load(stats, DummyVecEnv([lambda: env]))
        norm.training = norm.norm_reward = False
    else:
        warnings.warn("Missing normalization statistics: legacy raw-input playback is uncertain")
    predict = sb3_policy_fn(model)
    return env, lambda obs: predict(norm.normalize_obs(obs) if norm else obs)
