#!/usr/bin/env python3
"""Opponent-rod observation mask: shape, masked slots, CPU/MJX parity, and unchanged opponent policy input."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from sim.envs.env import FoosballEnv
from sim.mjx.env import MJXEnvConfig, MJXFoosballEnv

OPP = slice(26, 46)  # away rods: 4 x [slide, sin, cos, slide_v, spin_v]


def _expected(raw: np.ndarray, mode: str) -> np.ndarray:
    out = raw.copy()
    if mode == "none":
        return out
    opp = out[OPP].reshape(4, 5)
    opp[:, 0] = 0.0
    opp[:, 1] = 0.0
    opp[:, 2] = 1.0
    if mode == "all":
        opp[:, 3:] = 0.0
    return out


def check_cpu_env() -> None:
    base_env = FoosballEnv(model_variant="v2", away_policy="classical_hard", obs_mode="full", latency_obs=True)
    obs_ref, _ = base_env.reset(seed=3)
    for _ in range(40):
        obs_ref, *_ = base_env.step(np.random.default_rng(0).uniform(-1, 1, 8).astype(np.float32))
    for mode in ("pos", "all"):
        env = FoosballEnv(
            model_variant="v2", away_policy="classical_hard", obs_mode="full", latency_obs=True, opp_obs_mask=mode
        )
        obs, _ = env.reset(seed=3)
        for _ in range(40):
            obs, *_ = env.step(np.random.default_rng(0).uniform(-1, 1, 8).astype(np.float32))
        assert obs.shape == obs_ref.shape == (96,), (obs.shape, obs_ref.shape)
        np.testing.assert_allclose(obs[OPP], _expected(obs_ref, mode)[OPP], atol=1e-6)
        keep = np.ones(obs.shape[0], dtype=bool)
        keep[OPP] = False
        np.testing.assert_allclose(obs[keep], obs_ref[keep], atol=1e-6)  # everything else unchanged
        if mode == "pos":
            assert np.any(obs_ref[OPP].reshape(4, 5)[:, 3:] != 0.0)
    print("[1/2] CPU env: opponent slots masked, shape and all other slots unchanged")


def check_mjx_matches_cpu() -> None:
    raw = np.random.default_rng(1).normal(size=50).astype(np.float32)
    for mode in ("none", "pos", "all"):
        mjx_env = MJXFoosballEnv(MJXEnvConfig(opp_obs_mask=mode))
        got = np.asarray(mjx_env._mask_opp_rods(jnp.asarray(raw)))
        cpu_env = FoosballEnv(model_variant="v2", away_policy="zero", opp_obs_mask=mode)
        np.testing.assert_allclose(got, cpu_env._mask_opp_rods(raw.copy()) if mode != "none" else raw, atol=1e-6)
        np.testing.assert_allclose(got, _expected(raw, mode), atol=1e-6)
    print("[2/2] MJX mask matches CPU mask for none / pos / all")


if __name__ == "__main__":
    check_cpu_env()
    check_mjx_matches_cpu()
    print("opp_obs_mask checks passed")
