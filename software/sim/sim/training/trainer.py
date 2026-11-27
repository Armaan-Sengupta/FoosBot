"""SB3 v2 training pipeline with Windows-safe SubprocVecEnv, checkpoint/resume, and TensorBoard."""

from __future__ import annotations

import inspect
import json
import os
import signal
import threading
from pathlib import Path
from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from sim.envs.env import FoosballEnv
from sim.eval.adapter import resolve_vecnormalize_path

VALID_ACTION_MODES: tuple[str, ...] = ("vel", "pos_pd", "hybrid", "macro")

# Episode-end keys recorded by Monitor; missing keys default to 0.0 for v1/v2 compatibility.
MONITOR_INFO_KEYWORDS_V2: tuple[str, ...] = (
    "home_goal",
    "away_goal",
    "oob",
    "oob_home_fault",
    "oob_away_fault",
    "touched",
    "touch_count",
    "save_block",
    "shot_on_target",
    "pass_completed",
    "own_goal",
)

# Allowlisted config keys forwarded to FoosballEnv when accepted by its constructor.
ENV_CONFIG_KEYS: tuple[str, ...] = (
    "away_policy",
    "domain_rand",
    "control_rod",
    "obs_mode",
    "obs_spin_encoding",
    "reward_mode",
    "model_variant",
    "reset_mode",
    "frame_skip",
    "max_episode_steps",
    "dead_ball_reserve_steps",
    "v_slide_max",
    "w_spin_max",
    "model_path",
    "ball_track",
    "touch",
    "touch_forward",
    "oob_penalty",
    "oob_fault_loss",
    "timeout_penalty",
    "ball_progress",
    "use_v2_rewards",
    "use_v2_events",
    "reward_version",
    "obs_version",
    "table_variant",
)


def env_kwargs_from_config_v2(config: dict[str, Any]) -> dict[str, Any]:
    """Map YAML config fields onto FoosballEnv kwargs accepted by the current env."""
    sig = inspect.signature(FoosballEnv.__init__)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    accepted = set(sig.parameters.keys())
    kwargs: dict[str, Any] = {}
    for key in ENV_CONFIG_KEYS:
        if key in config and config[key] is not None:
            if accepts_var_kw or key in accepted:
                kwargs[key] = config[key]
    return kwargs


def _apply_action_mode(
    env: gym.Env,
    action_mode: str,
    action_kwargs: dict[str, Any] | None = None,
) -> gym.Env:
    mode = str(action_mode).strip().lower()
    if mode not in VALID_ACTION_MODES:
        raise ValueError(
            f"Unknown action_mode {action_mode!r}; expected one of {VALID_ACTION_MODES}."
        )
    try:
        from sim.actions.wrappers import wrap_action_mode
    except ImportError as exc:
        if mode == "vel":
            return env
        raise ImportError(
            f"action_mode={mode!r} requires sim.actions.wrappers.wrap_action_mode, "
            "which is not present in this worktree yet."
        ) from exc
    return wrap_action_mode(env, mode=mode, **dict(action_kwargs or {}))


class DefaultInfoWrapper(gym.Wrapper):
    """Ensure every expected Monitor info keyword exists on terminal steps."""

    def __init__(self, env: gym.Env, info_keywords: tuple[str, ...]) -> None:
        super().__init__(env)
        self.info_keywords = tuple(info_keywords)

    def step(
        self, action: Any
    ) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            for key in self.info_keywords:
                val = info.get(key)
                if val is None:
                    info[key] = 0.0
                elif isinstance(val, (bool, np.bool_)):
                    info[key] = float(val)
        return obs, reward, terminated, truncated, info


class FoosballEnvFactory:
    """Top-level picklable env factory for Windows-safe SubprocVecEnv."""

    def __init__(
        self,
        *,
        task: str = "B",
        constraint: str = "none",
        seed: int = 0,
        rank: int = 0,
        action_mode: str = "vel",
        action_kwargs: dict[str, Any] | None = None,
        info_keywords: tuple[str, ...] = MONITOR_INFO_KEYWORDS_V2,
        monitor: bool = True,
        env_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.task = str(task)
        self.constraint = str(constraint)
        self.seed = int(seed)
        self.rank = int(rank)
        self.action_mode = str(action_mode)
        self.action_kwargs = dict(action_kwargs or {})
        self.info_keywords = tuple(info_keywords)
        self.monitor = bool(monitor)
        self.env_kwargs = dict(env_kwargs or {})

    def __call__(self) -> gym.Env:
        env: gym.Env = FoosballEnv(
            task=self.task,
            constraint=self.constraint,
            **self.env_kwargs,
        )
        env = _apply_action_mode(env, self.action_mode, self.action_kwargs)
        env.reset(seed=self.seed + self.rank)
        if self.monitor:
            env = DefaultInfoWrapper(env, info_keywords=self.info_keywords)
            env = Monitor(env, info_keywords=self.info_keywords)
        return env


def build_vec_env_v2(
    n_envs: int = 4,
    *,
    task: str = "B",
    constraint: str = "none",
    seed: int = 0,
    use_subprocess: bool = False,
    action_mode: str = "vel",
    action_kwargs: dict[str, Any] | None = None,
    info_keywords: tuple[str, ...] = MONITOR_INFO_KEYWORDS_V2,
    **env_kwargs: Any,
) -> DummyVecEnv | SubprocVecEnv:
    """Build a vectorized Foosball env using picklable factories."""
    count = max(1, int(n_envs))
    factories = [
        FoosballEnvFactory(
            task=task,
            constraint=constraint,
            seed=seed,
            rank=i,
            action_mode=action_mode,
            action_kwargs=action_kwargs,
            info_keywords=info_keywords,
            monitor=True,
            env_kwargs=env_kwargs,
        )
        for i in range(count)
    ]
    if use_subprocess and count > 1:
        return SubprocVecEnv(factories)
    return DummyVecEnv(factories)


def wrap_normalize_v2(
    venv: DummyVecEnv | SubprocVecEnv,
    *,
    training: bool = True,
) -> VecNormalize:
    """Normalize observations while keeping raw rewards for interpretable curves."""
    return VecNormalize(
        venv,
        training=training,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
    )


def _env_has_attr(venv: Any, attr_name: str) -> bool:
    try:
        if hasattr(venv, "has_attr"):
            return bool(venv.has_attr(attr_name))
        return len(venv.get_attr(attr_name)) > 0
    except (AttributeError, NotImplementedError):
        return False


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def write_train_state(
    path: Path,
    *,
    target_timesteps: int,
    completed_timesteps: int,
    seed: int,
    anneal_progress: float,
    action_mode: str,
    config: dict[str, Any],
) -> None:
    """Atomically write train_state.json for pause/resume tracking."""
    payload = {
        "target_timesteps": int(target_timesteps),
        "completed_timesteps": int(completed_timesteps),
        "seed": int(seed),
        "anneal_progress": float(np.clip(anneal_progress, 0.0, 1.0)),
        "action_mode": str(action_mode),
        "config": _json_safe(config),
    }
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _save_latest_checkpoint(
    *,
    output_dir: Path,
    model: PPO,
    vec_env: VecNormalize,
    target_timesteps: int,
    seed: int,
    anneal_progress: float,
    action_mode: str,
    config: dict[str, Any],
) -> None:
    model.save(str(output_dir / "latest_model.zip"))
    vec_env.save(str(output_dir / "latest_vecnormalize.pkl"))
    write_train_state(
        output_dir / "train_state.json",
        target_timesteps=target_timesteps,
        completed_timesteps=int(model.num_timesteps),
        seed=seed,
        anneal_progress=anneal_progress,
        action_mode=action_mode,
        config=config,
    )


class _SaveBestVecNormalizeCallback(BaseCallback):
    """Save best_vecnormalize.pkl whenever EvalCallback saves best_model.zip."""

    def __init__(self, path: Path, vec_normalize: VecNormalize | None = None) -> None:
        super().__init__(verbose=0)
        self.path = Path(path)
        self.vec_normalize = vec_normalize

    def _on_step(self) -> bool:
        vec_env = self.model.get_vec_normalize_env() or self.vec_normalize
        if vec_env is not None:
            vec_env.save(str(self.path))
        return True


class FoosballMetricsAndAnnealCallback(BaseCallback):
    """Log episode metrics to TensorBoard and update reward annealing if supported."""

    def __init__(self, target_timesteps: int) -> None:
        super().__init__(verbose=0)
        self.target_timesteps = max(1, int(target_timesteps))
        self.anneal_progress = 0.0
        self._has_anneal = False

    def _compute_progress(self) -> float:
        return float(np.clip(self.num_timesteps / self.target_timesteps, 0.0, 1.0))

    def _push_anneal_progress(self) -> None:
        self.anneal_progress = self._compute_progress()
        if not self._has_anneal or self.training_env is None:
            return
        try:
            self.training_env.env_method("set_anneal_progress", self.anneal_progress)
        except (AttributeError, NotImplementedError):
            self._has_anneal = False

    def _on_training_start(self) -> None:
        if self.training_env is not None:
            self._has_anneal = _env_has_attr(self.training_env, "set_anneal_progress")
        self._push_anneal_progress()

    def _on_rollout_start(self) -> None:
        self._push_anneal_progress()

    def _on_step(self) -> bool:
        self.anneal_progress = self._compute_progress()
        return True

    def _on_rollout_end(self) -> None:
        self._push_anneal_progress()
        self.logger.record("train/anneal_progress", self.anneal_progress)
        ep_buf = getattr(self.model, "ep_info_buffer", None)
        if not ep_buf:
            return
        metric_map = (
            ("home_goal", "rollout/home_goal_rate"),
            ("away_goal", "rollout/away_goal_rate"),
            ("oob", "rollout/oob_rate"),
            ("oob_home_fault", "rollout/oob_home_fault_rate"),
            ("oob_away_fault", "rollout/oob_away_fault_rate"),
            ("touched", "rollout/touched_rate"),
            ("touch_count", "rollout/touch_count_mean"),
            ("save_block", "rollout/save_block_rate"),
            ("shot_on_target", "rollout/shot_on_target_rate"),
            ("pass_completed", "rollout/pass_completed_rate"),
            ("own_goal", "rollout/own_goal_rate"),
        )
        for key, tb_key in metric_map:
            vals = [float(ep[key]) for ep in ep_buf if key in ep]
            if vals:
                self.logger.record(tb_key, float(np.mean(vals)))


class CheckpointAndSignalCallback(BaseCallback):
    """Save periodic latest_* checkpoints and halt cleanly on SIGINT/SIGTERM."""

    def __init__(
        self,
        *,
        output_dir: Path,
        vec_env: VecNormalize,
        checkpoint_freq: int,
        target_timesteps: int,
        seed: int,
        action_mode: str,
        config: dict[str, Any],
        metrics_cb: FoosballMetricsAndAnnealCallback,
        stop_event: threading.Event,
        initial_timesteps: int = 0,
    ) -> None:
        super().__init__(verbose=0)
        self.output_dir = Path(output_dir)
        self.vec_env = vec_env
        self.checkpoint_freq = max(1, int(checkpoint_freq))
        self.target_timesteps = int(target_timesteps)
        self.seed = int(seed)
        self.action_mode = str(action_mode)
        self.config = config
        self.metrics_cb = metrics_cb
        self.stop_event = stop_event
        self.last_saved_timestep = int(initial_timesteps)

    def _save_now(self) -> None:
        _save_latest_checkpoint(
            output_dir=self.output_dir,
            model=self.model,  # type: ignore[arg-type]
            vec_env=self.vec_env,
            target_timesteps=self.target_timesteps,
            seed=self.seed,
            anneal_progress=self.metrics_cb.anneal_progress,
            action_mode=self.action_mode,
            config=self.config,
        )
        self.last_saved_timestep = int(self.num_timesteps)

    def _on_step(self) -> bool:
        if self.stop_event.is_set():
            self._save_now()
            return False
        if (self.num_timesteps - self.last_saved_timestep) >= self.checkpoint_freq:
            self._save_now()
        return True


def _restore_eval_history(eval_cb: EvalCallback, npz_path: Path) -> None:
    """Restore prior evaluations.npz history so resumed runs keep best_mean_reward."""
    if not npz_path.exists():
        return
    try:
        data = np.load(npz_path)
        timesteps = data["timesteps"].tolist()
        results = data["results"].tolist()
        ep_lengths = data["ep_lengths"].tolist()
        eval_cb.evaluations_timesteps = list(timesteps)
        eval_cb.evaluations_results = list(results)
        eval_cb.evaluations_length = list(ep_lengths)
        if "successes" in data:
            eval_cb.evaluations_successes = data["successes"].tolist()
        if len(results) > 0:
            means = [float(np.mean(r)) for r in results]
            eval_cb.best_mean_reward = max(means)
    except Exception:
        # Non-fatal if eval archive was partially written.
        return


def _build_policy_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    policy_kwargs = dict(config.get("policy_kwargs") or {})
    policy_kwargs.setdefault("log_std_init", float(config.get("log_std_init", -1.0)))
    if "net_arch" in config and config["net_arch"] is not None:
        policy_kwargs["net_arch"] = config["net_arch"]
    return policy_kwargs


def train_sb3_ppo(
    config: dict[str, Any],
    *,
    output_dir: str | Path,
    resume: bool = False,
    init_from: str | Path | None = None,
) -> PPO:
    """Train or resume PPO with VecNormalize, TensorBoard, periodic & signal checkpointing."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = output_dir / "tb"
    tb_dir.mkdir(parents=True, exist_ok=True)

    seed = int(config.get("seed", 0))
    n_envs = max(1, int(config.get("n_envs", 4)))
    task = str(config.get("task", "B"))
    constraint = str(config.get("constraint", "none"))
    action_mode = str(config.get("action_mode", "vel")).strip().lower()
    action_kwargs = dict(config.get("action_kwargs") or {})
    use_subprocess = bool(config.get("use_subprocess", False))
    target_timesteps = int(config.get("total_timesteps", 100_000))
    checkpoint_freq = max(1, int(config.get("checkpoint_freq", 25_000)))
    device = config.get("device", "auto")
    env_kwargs = env_kwargs_from_config_v2(config)

    eval_env_kwargs = dict(env_kwargs)
    if config.get("eval_away_policy") is not None:
        eval_env_kwargs["away_policy"] = str(config["eval_away_policy"])
    if config.get("eval_domain_rand") is not None:
        eval_env_kwargs["domain_rand"] = bool(config["eval_domain_rand"])

    raw_venv = build_vec_env_v2(
        n_envs=n_envs,
        task=task,
        constraint=constraint,
        seed=seed,
        use_subprocess=use_subprocess,
        action_mode=action_mode,
        action_kwargs=action_kwargs,
        **env_kwargs,
    )
    raw_eval_venv = build_vec_env_v2(
        n_envs=1,
        task=task,
        constraint=constraint,
        seed=seed + 10_000,
        use_subprocess=False,
        action_mode=action_mode,
        action_kwargs=action_kwargs,
        **eval_env_kwargs,
    )

    latest_model_path = output_dir / "latest_model.zip"
    latest_vec_path = output_dir / "latest_vecnormalize.pkl"
    resuming = bool(resume and latest_model_path.exists())

    env: VecNormalize | None = None
    eval_env: VecNormalize | None = None
    model: PPO | None = None
    stop_event = threading.Event()
    prev_handlers: dict[int, Any] = {}
    is_main_thread = threading.current_thread() is threading.main_thread()

    try:
        if resuming and latest_vec_path.exists():
            env = VecNormalize.load(str(latest_vec_path), raw_venv)
            env.training = True
            env.norm_reward = False
        elif not resuming and init_from is not None:
            init_vec = resolve_vecnormalize_path(init_from)
            if init_vec is not None and init_vec.exists():
                env = VecNormalize.load(str(init_vec), raw_venv)
                env.training = True
                env.norm_reward = False
            else:
                env = wrap_normalize_v2(raw_venv, training=True)
        else:
            env = wrap_normalize_v2(raw_venv, training=True)

        eval_env = wrap_normalize_v2(raw_eval_venv, training=False)
        eval_env.obs_rms = env.obs_rms
        eval_env.training = False
        eval_env.norm_reward = False
        if config.get("eval_anneal_progress") is not None and _env_has_attr(
            eval_env, "set_anneal_progress"
        ):
            eval_env.env_method("set_anneal_progress", float(config["eval_anneal_progress"]))

        if resuming:
            model = PPO.load(str(latest_model_path), env=env, device=device)
            model.tensorboard_log = str(tb_dir)
        elif init_from is not None:
            lr_val = float(config.get("learning_rate", 3e-4))
            clip_val = float(config.get("clip_range", 0.2))
            ent_coef = float(config.get("ent_coef", config.get("entropy", 0.0)))
            target_kl = config.get("target_kl")
            model = PPO.load(
                str(init_from),
                env=env,
                device=device,
                custom_objects={"learning_rate": lr_val, "clip_range": clip_val},
            )
            model.tensorboard_log = str(tb_dir)
            model.ent_coef = ent_coef
            model.target_kl = None if target_kl is None else float(target_kl)
        else:
            ent_coef = float(config.get("ent_coef", config.get("entropy", 0.0)))
            target_kl = config.get("target_kl")
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=float(config.get("learning_rate", 3e-4)),
                n_steps=int(config.get("n_steps", 512)),
                batch_size=int(config.get("batch_size", 256)),
                n_epochs=int(config.get("n_epochs", 8)),
                gamma=float(config.get("gamma", 0.995)),
                gae_lambda=float(config.get("gae_lambda", 0.95)),
                clip_range=float(config.get("clip_range", 0.2)),
                target_kl=None if target_kl is None else float(target_kl),
                ent_coef=ent_coef,
                vf_coef=float(config.get("vf_coef", 0.5)),
                max_grad_norm=float(config.get("max_grad_norm", 0.5)),
                policy_kwargs=_build_policy_kwargs(config),
                tensorboard_log=str(tb_dir),
                verbose=int(config.get("verbose", 1)),
                seed=seed,
                device=device,
            )

        initial_timesteps = int(model.num_timesteps) if resuming else 0
        metrics_cb = FoosballMetricsAndAnnealCallback(target_timesteps=target_timesteps)
        metrics_cb.anneal_progress = float(
            np.clip(initial_timesteps / max(1, target_timesteps), 0.0, 1.0)
        )
        ckpt_cb = CheckpointAndSignalCallback(
            output_dir=output_dir,
            vec_env=env,
            checkpoint_freq=checkpoint_freq,
            target_timesteps=target_timesteps,
            seed=seed,
            action_mode=action_mode,
            config=config,
            metrics_cb=metrics_cb,
            stop_event=stop_event,
            initial_timesteps=initial_timesteps,
        )
        eval_freq_calls = max(1, int(config.get("eval_freq", 10_000)) // n_envs)
        eval_cb = EvalCallback(
            eval_env,
            best_model_save_path=str(output_dir),
            callback_on_new_best=_SaveBestVecNormalizeCallback(
                output_dir / "best_vecnormalize.pkl",
                vec_normalize=env,
            ),
            log_path=str(output_dir),
            eval_freq=eval_freq_calls,
            n_eval_episodes=int(config.get("n_eval_episodes", 5)),
            deterministic=True,
        )
        if resuming and (output_dir / "best_model.zip").exists():
            _restore_eval_history(eval_cb, output_dir / "evaluations.npz")

        if is_main_thread:
            sigs = [signal.SIGINT]
            if hasattr(signal, "SIGTERM"):
                sigs.append(signal.SIGTERM)

            def _handle_stop(signum: int, frame: Any) -> None:
                del signum, frame
                if stop_event.is_set():
                    raise KeyboardInterrupt
                stop_event.set()

            for sig in sigs:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_stop)

        remaining_steps = max(0, target_timesteps - initial_timesteps)
        if remaining_steps > 0:
            try:
                model.learn(
                    total_timesteps=remaining_steps,
                    callback=CallbackList([metrics_cb, ckpt_cb, eval_cb]),
                    tb_log_name="PPO",
                    reset_num_timesteps=not resuming,
                    progress_bar=bool(config.get("progress_bar", False)),
                )
            except (KeyboardInterrupt, EOFError, BrokenPipeError):
                if not stop_event.is_set():
                    stop_event.set()

        _save_latest_checkpoint(
            output_dir=output_dir,
            model=model,
            vec_env=env,
            target_timesteps=target_timesteps,
            seed=seed,
            anneal_progress=metrics_cb.anneal_progress,
            action_mode=action_mode,
            config=config,
        )
        return model
    finally:
        if is_main_thread:
            for sig, prev in prev_handlers.items():
                signal.signal(sig, prev)
        if eval_env is not None:
            try:
                eval_env.close()
            except Exception:
                pass
        else:
            raw_eval_venv.close()
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        else:
            raw_venv.close()
