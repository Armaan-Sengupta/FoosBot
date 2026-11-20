"""Parse SB3 stdout logs / evaluations.npz and build training insight plots."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_ROW = re.compile(rf"^\|\s*([A-Za-z0-9_/]+)\s*\|\s*({_FLOAT}|True|False)\s*\|")
_EVAL = re.compile(
    rf"Eval num_timesteps=(\d+),\s*episode_reward=({_FLOAT})\s*\+/-\s*({_FLOAT})"
)
_EVAL_LEN = re.compile(rf"Episode length:\s*({_FLOAT})\s*\+/-\s*({_FLOAT})")


def _to_float(text: str) -> float:
    if text in ("True", "False"):
        return float(text == "True")
    return float(text)


@dataclass
class TrainSeries:
    """Time series extracted from one training run."""

    name: str
    timesteps: list[float] = field(default_factory=list)
    metrics: dict[str, list[float]] = field(default_factory=dict)
    eval_timesteps: list[float] = field(default_factory=list)
    eval_reward_mean: list[float] = field(default_factory=list)
    eval_reward_std: list[float] = field(default_factory=list)
    eval_ep_len_mean: list[float] = field(default_factory=list)
    eval_ep_len_std: list[float] = field(default_factory=list)

    def add_row(self, rows: dict[str, float]) -> None:
        ts = rows.get("total_timesteps")
        if ts is None:
            return
        self.timesteps.append(ts)
        for key, value in rows.items():
            if key == "total_timesteps":
                continue
            self.metrics.setdefault(key, [])
            # Keep series aligned with timesteps (pad missing keys with nan).
            series = self.metrics[key]
            while len(series) < len(self.timesteps) - 1:
                series.append(float("nan"))
            series.append(value)
        for key, series in self.metrics.items():
            while len(series) < len(self.timesteps):
                series.append(float("nan"))

    def as_array(self, key: str) -> np.ndarray:
        return np.asarray(self.metrics.get(key, []), dtype=np.float64)


def parse_train_log(path: str | Path, *, name: str | None = None) -> TrainSeries:
    """Parse SB3 verbose tables and EvalCallback lines from a tee'd train.log."""
    path = Path(path)
    series = TrainSeries(name=name or path.stem)
    current: dict[str, float] = {}
    pending_eval_ts: int | None = None

    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        eval_m = _EVAL.search(line)
        if eval_m:
            pending_eval_ts = int(eval_m.group(1))
            series.eval_timesteps.append(float(pending_eval_ts))
            series.eval_reward_mean.append(_to_float(eval_m.group(2)))
            series.eval_reward_std.append(_to_float(eval_m.group(3)))
            continue
        len_m = _EVAL_LEN.search(line)
        if len_m and pending_eval_ts is not None:
            series.eval_ep_len_mean.append(_to_float(len_m.group(1)))
            series.eval_ep_len_std.append(_to_float(len_m.group(2)))
            pending_eval_ts = None
            continue

        if line.startswith("|") and "---" not in line:
            row = _ROW.match(line)
            if row:
                current[row.group(1)] = _to_float(row.group(2))
                continue
        if line.startswith("---") and current:
            if "total_timesteps" in current:
                series.add_row(current)
            current = {}
    if current and "total_timesteps" in current:
        series.add_row(current)

    # Align eval length arrays if a trailing eval lacked length line.
    while len(series.eval_ep_len_mean) < len(series.eval_reward_mean):
        series.eval_ep_len_mean.append(float("nan"))
        series.eval_ep_len_std.append(float("nan"))
    return series


def load_evaluations_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load EvalCallback evaluations.npz (timesteps, results, ep_lengths)."""
    path = Path(path)
    data = np.load(path)
    timesteps = np.asarray(data["timesteps"], dtype=np.float64)
    results = np.asarray(data["results"], dtype=np.float64)
    ep_lengths = np.asarray(data["ep_lengths"], dtype=np.float64)
    return {
        "timesteps": timesteps,
        "reward_mean": results.mean(axis=1),
        "reward_std": results.std(axis=1),
        "ep_len_mean": ep_lengths.mean(axis=1),
        "ep_len_std": ep_lengths.std(axis=1),
        "results": results,
        "ep_lengths": ep_lengths,
    }


def discover_run_artifacts(run_dir: str | Path) -> dict[str, Path | None]:
    """Find log / evaluations files under a training output directory."""
    run_dir = Path(run_dir)
    log = None
    for cand in (
        run_dir / "train.log",
        Path(str(run_dir) + "_train.log"),
        run_dir.parent / f"{run_dir.name}_train.log",
    ):
        if cand.exists():
            log = cand
            break
    if log is None:
        matches = sorted(run_dir.parent.glob(f"*{run_dir.name}*.log"))
        log = matches[0] if matches else None
    eval_path = run_dir / "evaluations.npz"
    return {
        "run_dir": run_dir,
        "log": log,
        "evaluations": eval_path if eval_path.exists() else None,
        "model": (run_dir / "model.zip") if (run_dir / "model.zip").exists() else None,
    }


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return values
    window = max(1, min(int(window), values.size))
    kernel = np.ones(window, dtype=np.float64) / window
    # nan-safe: interpolate nans lightly for smoothing display
    filled = values.copy()
    nans = ~np.isfinite(filled)
    if nans.any() and (~nans).any():
        idx = np.arange(filled.size)
        filled[nans] = np.interp(idx[nans], idx[~nans], filled[~nans])
    return np.convolve(filled, kernel, mode="same")


def plot_training_run(
    series: TrainSeries,
    *,
    evaluations: dict[str, np.ndarray] | None = None,
    output: str | Path,
    smooth: int = 25,
    target_kl: float | None = 0.02,
) -> Path:
    """Write a multi-panel PNG of the critical PPO diagnostics."""
    import matplotlib.pyplot as plt

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    ts = np.asarray(series.timesteps, dtype=np.float64)
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), constrained_layout=True)
    fig.suptitle(f"PPO training — {series.name}", fontsize=13)

    # 1. Episode return
    ax = axes[0, 0]
    rew = series.as_array("ep_rew_mean")
    if rew.size:
        ax.plot(ts[: rew.size], rew, color="C0", alpha=0.25, label="raw")
        ax.plot(
            ts[: rew.size],
            moving_average(rew, smooth),
            color="C0",
            lw=2,
            label=f"smooth ({smooth})",
        )
    if evaluations is not None:
        ax.errorbar(
            evaluations["timesteps"],
            evaluations["reward_mean"],
            yerr=evaluations["reward_std"],
            fmt="o-",
            color="C3",
            label="eval mean±std",
            capsize=3,
        )
    elif series.eval_timesteps:
        ax.errorbar(
            series.eval_timesteps,
            series.eval_reward_mean,
            yerr=series.eval_reward_std,
            fmt="o-",
            color="C3",
            label="eval mean±std",
            capsize=3,
        )
    ax.set_title("Episode return")
    ax.set_xlabel("timesteps")
    ax.set_ylabel("reward")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 2. Episode length
    ax = axes[0, 1]

    ep_len = series.as_array("ep_len_mean")
    if ep_len.size:
        ax.plot(ts[: ep_len.size], ep_len, color="C1", alpha=0.3)
        ax.plot(ts[: ep_len.size], moving_average(ep_len, smooth), color="C1", lw=2, label="train")
    if evaluations is not None:
        ax.errorbar(
            evaluations["timesteps"],
            evaluations["ep_len_mean"],
            yerr=evaluations["ep_len_std"],
            fmt="o-",
            color="C3",
            label="eval",
            capsize=3,
        )
    elif series.eval_ep_len_mean:
        ax.errorbar(
            series.eval_timesteps[: len(series.eval_ep_len_mean)],
            series.eval_ep_len_mean,
            yerr=series.eval_ep_len_std,
            fmt="o-",
            color="C3",
            label="eval",
            capsize=3,
        )
    ax.set_title("Episode length")
    ax.set_xlabel("timesteps")
    ax.set_ylabel("steps")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3. Task outcomes from Monitor info_keywords
    ax = axes[0, 2]
    outcome_specs = (
        ("home_goal_mean", "C2", "home_goal"),
        ("away_goal_mean", "C5", "away_goal"),
        ("oob_mean", "C3", "oob"),
        ("touched_mean", "C0", "touched"),
        ("touch_count_mean", "C1", "touch_count"),
        ("track_err_mean", "C4", "track_err"),
        ("track_err0_mean", "C6", "track_err0"),
        ("track_err_touch_mean", "C8", "track_err@touch"),
        ("t_touch_mean", "C9", "t_touch"),
    )
    plotted_outcome = False
    for key, color, label in outcome_specs:
        vals = series.as_array(key)
        if vals.size == 0:
            continue
        plotted_outcome = True
        ax.plot(ts[: vals.size], moving_average(vals, smooth), color=color, lw=2, label=label)
    if not plotted_outcome:
        ax.text(0.5, 0.5, "no Monitor outcome keys in log", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Task outcomes (episode means)")
    ax.set_xlabel("timesteps")
    ax.set_ylabel("rate / count")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. Value / critic health
    ax = axes[1, 0]
    vloss = series.as_array("value_loss")
    ev = series.as_array("explained_variance")
    if vloss.size:
        ax.plot(ts[: vloss.size], vloss, color="C4", label="value_loss")
    ax.set_ylabel("value_loss")
    ax.set_xlabel("timesteps")
    ax.set_title("Value function health")
    ax.grid(True, alpha=0.3)
    if ev.size:
        ax2 = ax.twinx()
        ax2.plot(ts[: ev.size], ev, color="C2", alpha=0.8, label="explained_variance")
        ax2.axhline(0.0, color="gray", ls="--", lw=1)
        ax2.set_ylabel("explained_variance")
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, fontsize=8)

    # 5. Policy update size (KL) + clip fraction
    ax = axes[1, 1]
    kl = series.as_array("approx_kl")
    clip = series.as_array("clip_fraction")
    if kl.size:
        ax.plot(ts[: kl.size], kl, color="C5", label="approx_kl")
    if target_kl is not None:
        ax.axhline(target_kl, color="C5", ls="--", alpha=0.7, label=f"target_kl={target_kl}")
    ax.set_ylabel("approx_kl")
    ax.set_xlabel("timesteps")
    ax.set_title("Policy update aggression")
    ax.grid(True, alpha=0.3)
    if clip.size:
        ax2 = ax.twinx()
        ax2.plot(ts[: clip.size], clip, color="C6", alpha=0.75, label="clip_fraction")
        ax2.set_ylabel("clip_fraction")
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, fontsize=8)

    # 6. Exploration: entropy + action std
    ax = axes[1, 2]
    ent = series.as_array("entropy_loss")
    std = series.as_array("std")
    # SB3 logs entropy_loss as negative entropy for maximization; plot -entropy_loss as entropy.
    if ent.size:
        ax.plot(ts[: ent.size], -ent, color="C0", label="entropy (−entropy_loss)")
    ax.set_ylabel("entropy")
    ax.set_xlabel("timesteps")
    ax.set_title("Exploration")
    ax.grid(True, alpha=0.3)
    if std.size:
        ax2 = ax.twinx()
        ax2.plot(ts[: std.size], std, color="C3", alpha=0.8, label="action std")
        ax2.set_ylabel("std")
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, fontsize=8)

    # 7. Throughput / LR
    ax = axes[2, 0]
    fps = series.as_array("fps")
    lr = series.as_array("learning_rate")
    if fps.size:
        ax.plot(ts[: fps.size], fps, color="C8", label="fps")
    ax.set_ylabel("fps")
    ax.set_xlabel("timesteps")
    ax.set_title("Throughput & learning rate")
    ax.grid(True, alpha=0.3)
    if lr.size:
        ax2 = ax.twinx()
        ax2.plot(ts[: lr.size], lr, color="C9", alpha=0.8, label="learning_rate")
        ax2.set_ylabel("learning_rate")
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, fontsize=8)

    # 8–9 unused placeholders with guidance
    axes[2, 1].axis("off")
    axes[2, 2].axis("off")
    axes[2, 1].text(
        0.0,
        0.6,
        "Track/touch stage targets:\n"
        "• track_err falling vs track_err0\n"
        "• track_err@touch << track_err0\n"
        "• touched rising; t_touch falling\n"
        "• action std settling (≈0.15–0.30)",
        fontsize=10,
        family="monospace",
        transform=axes[2, 1].transAxes,
    )

    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def plot_multi_seed(
    series_list: list[TrainSeries],
    *,
    key: str = "ep_rew_mean",
    output: str | Path,
    smooth: int = 25,
    title: str | None = None,
) -> Path:
    """Mean ± std across runs for one metric (e.g. multiple seeds)."""
    import matplotlib.pyplot as plt

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not series_list:
        raise ValueError("No series provided")

    # Interpolate each run onto a common timestep grid.
    all_ts = np.unique(np.concatenate([np.asarray(s.timesteps) for s in series_list]))
    stacked = []
    for s in series_list:
        ts = np.asarray(s.timesteps, dtype=np.float64)
        vals = s.as_array(key)
        n = min(ts.size, vals.size)
        if n == 0:
            continue
        stacked.append(np.interp(all_ts, ts[:n], moving_average(vals[:n], smooth)))
    if not stacked:
        raise ValueError(f"No data for metric {key!r}")
    arr = np.vstack(stacked)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)

    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    ax.plot(all_ts, mean, color="C0", lw=2, label=f"mean {key}")
    ax.fill_between(all_ts, mean - std, mean + std, color="C0", alpha=0.25, label="±1 std")
    for i, s in enumerate(series_list):
        ts = np.asarray(s.timesteps)
        vals = s.as_array(key)
        n = min(ts.size, vals.size)
        if n:
            ax.plot(ts[:n], moving_average(vals[:n], smooth), alpha=0.25, lw=1, label=s.name if i < 6 else None)
    ax.set_title(title or f"Multi-seed {key}")
    ax.set_xlabel("timesteps")
    ax.set_ylabel(key)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def summarize_series(series: TrainSeries) -> dict[str, Any]:
    """Compact numeric summary for CLI printing."""
    out: dict[str, Any] = {"name": series.name, "updates": len(series.timesteps)}
    if series.timesteps:
        out["timesteps"] = float(series.timesteps[-1])
    for key in ("ep_rew_mean", "ep_len_mean", "approx_kl", "explained_variance", "std", "value_loss"):
        vals = series.as_array(key)
        finite = vals[np.isfinite(vals)]
        if finite.size:
            out[f"{key}_last"] = float(finite[-1])
            out[f"{key}_best"] = float(np.max(finite) if key in ("ep_rew_mean", "explained_variance") else np.min(finite))
    if series.eval_reward_mean:
        out["eval_reward_last"] = float(series.eval_reward_mean[-1])
        out["eval_reward_best"] = float(np.max(series.eval_reward_mean))
    return out
