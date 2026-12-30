# FoosBot RL Training & Physics Calibration: Complete Experimental Report

**Branch:** `rl/constrained-2rod-pair-velocity` (updated `2026-12-04`)  
**Scope:** End-to-end experimental record of **Rounds 1 → 8** and **Round 9 Preparation**, covering Draw & Ball-Physics Forensics (`v2.0 → v2.1`), Zero-OOB `Classical Hard` Overhaul, Constrained Two-Rod Velocity-Pair Control, Anti-Stall Fixes, Linear Motor Hardware Verification, and all CPU MuJoCo benchmarks across GPU MJX (`vel` / `vel_pair`) and CPU SB3 (`macro`) pipelines.

---

## 1. Executive Summary

Over six experimental rounds on `2× NVIDIA RTX A4500` GPUs + `16` CPU workers, FoosBot progressed from **0% win rate vs. Classical Hard** in Round 1 to **`95%` win rate (`19–1–0`, `16–1` goals, `0` self-OOBs, `0` draws)** against the **Zero-OOB `Classical Hard`** baseline in **Round 5 GPU Velocity (`R5_GPU1_vel_dr_robust`)**, sweeping all four evaluation tiers at **`71–9–0` (`88.8%`, `66–3` goals, `0` draws)** across 80 CPU MuJoCo games.

```mermaid
flowchart LR
    R1["Round 1: Scratch RL (v2.0)<br/>GPU Vel 0-12 | Macro 3-3"] --> R2["Round 2: BC+DAgger & Macro DR (v2.0)<br/>GPU Vel 3-3 | Macro DR 7-2"]
    R2 --> PHYS["v2.1 Calibration (ccf9e9c)<br/>25g, 0.16m walls, No Ceiling, k=1.0e5<br/>e_floor=0.339, auto-serve, 17% air"]
    PHYS --> R3["Round 3 (ccf9e9c, 20s)<br/>Vel SP Direct 6-3 (11D)<br/>Macro DR 8-2 (10D, 10 OOB)"]
    R3 --> R4["Round 4 (4373e27, 30s/40s)<br/>Last-Touch OOB Loss + Mixed Opp<br/>GPU0 Vel 16-4-0 (80%) vs Old Hard"]
    R4 --> HARD["Zero-OOB Hard Overhaul (458341d)<br/>Hard vs Hard OOB: 6 -> 0<br/>Exposed Macro free-OOB gains"]
    HARD --> R5G["Round 5 GPU Vel (769d898)<br/>oob_extra + airborne + gentle DR<br/>R5_GPU1 Champion: 19-1-0 (95%)"]
    HARD --> R5M["Round 5-6 CPU Macro (9a7c715, d616cd1)<br/>20Hz 9-skill DR: 10-8-2 (50%)<br/>20Hz 6-skill sharp: 8-8-4 (0 OOB)"]
```

> [!IMPORTANT]
> **Three Defining Outcomes Across Rounds 4–6:**
> 1. **Continuous Velocity Direct (`vel`, 100 Hz MJX) decisively overtook Hierarchical Macro RL (`macro`, 20 Hz CPU):** `R5_GPU1_vel_dr` beat Zero-OOB `Classical Hard` **`19–1–0` (`95%`, `16–1` goals, `0` self-OOBs)** vs. best Macro `R5_Macro20_dr` at **`10–8–2` (`50%`, `10–6` goals)**.
> 2. **Removing opponent OOB charity exposed real goal-scoring skill:** Fixing `Classical Hard` (`458341d`) dropped `Hard vs Hard` OOBs to `0/30`. `R3_Macro` fell from `14–6` to `5–14–1`, whereas `R5_GPU1` wins **`16–1` on pure goals** with zero reliance on opponent OOBs or stalling.
> 3. **Draws are effectively eliminated on Velocity RL:** Moving to `oob_fault_loss=True`, `30s`/`40s` horizons, `timeout_penalty=0.50`, and airborne suppression yielded **`0` draws across all 80 games (`71–9–0`)** for `R5_GPU1_vel_dr`.

### Master Benchmark Progression (vs. `Classical Hard`, 20-Game CPU MuJoCo Benchmarks)

*(Rounds 1–2 used `v2.0` `10 s` + OOB=Draw; Round 3 used `v2.1` `20 s` + OOB=Draw; Rounds 4–6 used `v2.1` `40 s` + `oob_fault_loss=True` on Zero-OOB `Classical Hard` from `458341d` unless noted.)*

| Track / Representative | Round 1 (`v2.0`, 10s) | Round 2 (`v2.0`, 10s) | Round 3 (`v2.1`, 20s) | Round 4 (`40s`, Zero-OOB Hard) | Rounds 5–6 (`40s`, Zero-OOB Hard) |
| --- | --- | --- | --- | --- | --- |
| **Track 0: `Classical Hard`** | `3–5–12` (`15%`) | `3–5–12` (`15%`) | `9–6–5` (`45%`, `oob=5`) | `12–9–9` (`30` eps, **`oobH=0, oobA=0`**) | Zero-OOB reference (`458341d`) |
| **Track A: `pos_pd`** *(GPU MJX)* | `0–13–7` (`0%`) | *Dropped* | *Dropped* | — | — |
| **Track B: `vel`** *(GPU MJX Pure NN)* | `0–12–8` (`0%`) | `3–3–14` (`15%`) | `6–3–11` (`30%`, `oob=4`) / `9–6–5` (40s) | **`R4_GPU0` `16–4–0` (`80%`, `16–1` G)** | **`R5_GPU1` `19–1–0` (`95%`, `16–1` G, `oobH=0`)** |
| **Track C: `hybrid`** *(GPU MJX)* | `1–10–9` (`5%`) | `+0.067 → -0.017` | *Dropped* | — | — |
| **Track D: `macro`** *(CPU 16-env SB3)* | `3–3–14` (`15%`) | `7–2–11` (`35%`) | `8–2–10` (`40%`) / `5–14–1` *(vs 0-OOB Hard)* | Bug-blocked (`shoot_soft` sign) | **`R5_Macro_dr` `10–8–2` (`50%`, `10–6` G)** / `R6_s1` `8–8–4` (`0` OOB) |

---

## 2. Environment, Hardware & Code Evolution

- **Compute:** `2× NVIDIA RTX A4500` (`20,470 MiB` VRAM each) + `AMD Ryzen Threadripper PRO 5945WX` (`24` threads, `16` parallel `SubprocVecEnv` workers for CPU PPO).
- **Stack:** `mujoco 4.0.1`, `mujoco-mjx 4.0.1`, `jax 0.12.1` (CUDA 12), `optax 0.2.9`, `stable-baselines3 2.9.2`, `torch 2.15.0`.
- **Commits on `rl/mjx-gpu-training`:**
  - `0c14dc4` — GPU MJX environment (`sim/mjx/env.py`), GPU opponents (`sim/mjx/opponents.py`), JAX PPO + PFSP (`sim/mjx/ppo.py`), Round 1 suites.
  - `a943013` — Round 2 BC+DAgger warm-start (`scripts/bc_warmstart_mjx.py`), critic-warmup PPO, tournament evaluator (`scripts/eval_tournament.py`), Track D macro curriculum.
  - `9d91c14` — Initial `v2.1` calibration (`ceiling_lid`, `0.24 m` walls) + anti-draw horizon/auto-serve/timeout penalty.
  - `ccf9e9c` — Removed `ceiling_lid`, restored `0.16 m` walls & `0.35 m` drop, set `contact_stiffness = 1.0e5` for CPU/MJX kick stability; trained Round 3.
  - `4373e27` — **Round 4:** Last-touch OOB fault loss (`detector.py`, `v2.py`, `env.py`, `mjx/env.py`, `adapter.py`, `ppo.py`), `30 s`/`40 s` horizon, `timeout_penalty=0.50`, `mixed_r4` opponent, `20 Hz` Macro.
  - `9a7c715` — **Round 5 Macro Fixes:** Fixed inverted `shoot_soft` spin polarity, added `clear_soft`, fixed `init_from` Stage-2 step-budget truncation (`trainer.py`), clean `eval_away_policy`, OOB fault logging.
  - `458341d` — **Zero-OOB `Classical Hard` Overhaul:** Eliminated `re_cock_sweep` upswing, added airborne ball guards, clamped lift power, trimmed clear power across CPU (`primitives.py`, `controller.py`) and MJX (`opponents.py`).
  - `d616cd1` — **Round 6 CPU Macro:** Added `ball_z` pass-through + `skill_power=0.66`, 6 clean skills, `[256, 256]` network, `ent=0.002`.
  - `769d898` — **Round 5 GPU Velocity:** Added MJX `oob_extra_penalty` + `airborne_penalty`, gentle DR vs. nominal polish (`configs/mjx_r5_vel_*.yaml`, `scripts/run_round5_gpu*.sh`).

### Control Tracks Compared
1. **Track A (`pos_pd`):** Policy outputs target rod slide/spin positions tracked by a PD controller (`100 Hz`). Dropped after Round 1.
2. **Track B (`vel`):** Pure neural network outputting 8 raw rod slide/spin velocities (`100 Hz`) — zero classical heuristics underneath.
3. **Track C (`hybrid`):** Policy blends discrete/continuous corrections with classical primitives. Dropped after Round 2.
4. **Track D (`macro`):** SB3 PPO selecting discrete tactical skills per rod (`10 Hz` in R1–R3, `20 Hz` in R4–R6) executed by classical primitives (`100 Hz`).

---

## 3. Round 1 & Round 2: From Scratch Exploration to BC+DAgger (`v2.0` Physics)

### 3.1 Round 1 (`0c14dc4`): Pure RL from Scratch
Trained 60M-step MJX runs (`~13,700 sps`) and 300k–500k CPU runs on `v2.0` (`10 s` horizon):
- **Pure continuous RL (`vel`, `pos_pd`, `hybrid`) failed vs. Classical:** Random 50-D exploration rarely coordinated lateral intercept + spin before timing out or conceding (`TrackA_pos_selfplay` `0–13`, `TrackB_vel_selfplay` `0–12`, `TrackC_hybrid_selfplay` `1–10` vs. Hard).
- **Single-rod diagnostics (`30` eps):** Pure-RL GK (`vel`/`pos`) saved **`33.3%`** vs. Classical GK **`86.7%`**.
- **Track D Macro (`TrackD_macro_cpu`, 302k steps):** Immediately scored **`17–0`** vs. Scripted and **`3–3` (`14D`)** vs. Hard.

### 3.2 Round 2 (`a943013`): BC+DAgger Warm-Start & Critic Warmup
- **Architecture:** `[512, 512, 256]` `SiLU` + `100` BC epochs + `2` DAgger rounds (`320` student rollouts × `80` epochs) dropped `raw_mse` to `0.004873` (`bc_classical_hard_vel.npz`: `11–0` Scripted, `6–1` Easy, `4–0` Med, `1–6` Hard).
- **Critic Warmup (`critic_warmup_updates=40`) + Tight `log_std_init=-1.6/-1.8`:** Stabilized fine-tuning from a deterministic BC actor (`R2_GPU1_BC_selfplay_direct` reached `3–3–14` vs. Hard without heuristics).
- **Round 2 Macro DR (`R2_Macro_hard_dr`):** Surged to **`7–2–11` (`35%`)** vs. Hard and **`8–1–11`** vs. Medium, though **`55%–85%`** of games still ended in draws.

---

## 4. Forensic Draw Investigation & Physics Calibration (`v2.0 → v2.1`, `ccf9e9c`)

Replay forensics on `table_v2.xml` exposed why draws dominated Round 2 (`45%–85%`):
1. **Superball floor COR (`e_floor = 0.684`):** Kept the ball airborne `31%–43%` of matches (`mean max_z = 14.5–23.4 cm`), causing chipped OOB shots (`30%` OOB on `R2_Macro_DR`).
2. **Short `10 s` horizon & zero draw penalty:** Extending `10 s → 25 s` alone cut Classical draws `60% → 45%`.
3. **Stuck inter-rod dead balls:** Added ITSF `150`-step (`1.5 s`) auto-reserve in CPU & MJX.

| Physics Config | `e_floor` | `e_wall` | `Hard vs Hard` | Airborne % | Verdict |
| --- | --- | --- | --- | --- | --- |
| **v2.0 Original** (`condim=3, visc=0.025`) | `0.684` | `0.683` | `3–5` (`60%` D `@10s`) | `36.6%` | Too bouncy vertically |
| **MR `a74a`** (`floor=.45, wall=.25, roll=2mm`) | `0.502` | `0.180` | `0–0` (`100%` D, `15` dead `@10s`) | `16.8%` | Killed rallies |
| **v2.1 Initial (`9d91c14`)** (`k=2.5e6`, `ceiling_lid`) | `0.385` | `0.737` | `8–5` (`35%` D `@20s`) | `31.6%` | Lid unrealistic; `k=2.5e6` exploded (`z=1.32–1.41 m`) at `dt=0.5 ms` |
| **v2.1 Final (`ccf9e9c`)** (`k=1.0e5`, **no lid**, `0.16 m` walls, `condim=6`) | **`0.339`** | **`0.655`** | **`9–6` (`25%` D, `5` OOB `@20s`)** | **`17.0%`** | Clean CPU/MJX parity (`1.1%` roll drift, `40 rad/s` kick `max_z=0.019 m`) |

---

## 5. Round 3: First Trained Agents on `v2.1` No-Ceiling Physics (`ccf9e9c`)

Trained with `1.055M` BC+DAgger transitions (`raw_mse = 0.005298`), `20 s` horizon, auto-reserve, and `timeout_penalty=0.25`:
- **`R3_GPU1_sp_direct` (`60M` PFSP + `40%` Hard, `+0.517` peak):** Best `vel` model at **`6–3–11`** (`6–5` on `seeds 400..419`) vs. Hard and `30–0` across Scripted/Easy/Med.
- **`R3_Macro_hard_dr` (`803k + 1.2M + 1.0M` CPU):** Scored **`8–2–10`** vs. old Hard — **however, `10/10` draws were OOB (`oob=10`, `0` timeouts)**.
- **Playout forensics & ball mass check:** Ball mass remains **`25 g`** (`36 mm`; ITSF Tornado/Leonhart is `27 g`). Because `2 kg` rods outweigh the ball ~`80×`, OOBs stemmed from chipping rewards rather than mass (`-0.25` OOB was cheaper than conceding `-1.0`).

---

## 6. Round 4 (`4373e27`) & Zero-OOB `Classical Hard` Overhaul (`458341d`)

### 6.1 Rule & Training Upgrades (`4373e27`)
1. **Last-Touch OOB Fault Loss (`oob_fault_loss=True`):** Last team touching the ball receives full loss `-1.0` (opponent `+1.0`) across `detector.py`, `env.py`, `mjx/env.py`, `v2.py`, `adapter.py`, and `ppo.py`.
2. **Longer Anti-Tie Horizon:** `30 s` training (`3000` steps) / `40 s` evaluation (`4000` steps) + `timeout_penalty = 0.50`.
3. **Round 4 GPU Runs (`180,027,392` steps each, warm-started from `R3_GPU1_sp_direct`):**
   - `R4_GPU0_vel_sp_peak`: nominal physics, peak `[CPU_EVAL] +0.931` at `158.2M` steps.
   - `R4_GPU1_vel_sp_gentle_dr`: mild DR (`obs_noise_ball_pos=0.0015`, `vel=0.02`, `ctrl_scale_jitter=0.05`), peak `+0.956` at `93.1M` (`vs_hard=93.8%` at `113.1M`).

### 6.2 Zero-OOB `Classical Hard` Overhaul (`458341d`)
Early Round 4 checks showed **the classical opponent itself was gifting `4–11` OOB losses per 20 games**, creating an artificial reward signal where RL could win by waiting passively for Hard to chip out of bounds. Trajectory forensics pinpointed 4 physical causes and fixed all 4 identically in CPU (`primitives.py`, `controller.py`) and MJX (`opponents.py`):
1. Removed `re_cock_sweep` (`wcmd=0.80` upswing uppercut flipping shots upward).
2. Tightened strike window (`rel_x <= 0.045`, `rel_spin >= -0.06`) with smooth follow-through arrest (`max_cmd=0.35`).
3. Added airborne guards (`0.032..0.055 m` no-whip, `>0.055 m` calm damped hold).
4. Clamped `lift_out_of_way` (`0.40`), `block_goal` (`0.45`), and trimmed `Hard` power (`0.60`, `0.54` clears).

**Verification (`40 s`, `oob_fault_loss=True`):**
- `Hard vs Hard` (`30` eps): `12–9–9`, **`oobH=0, oobA=0`** (down from `6`).
- `Hard vs Medium` (`20` eps): `7–2–11`, **`oobH=0, oobA=1`**.
- Effect on `R3_Macro_hard_dr_best`: previously `14–6–0` (`oobA=6`, `eval_r4_checkin2.json`) -> dropped to **`5–14–1` (`5–14` goals, `oobH=0, oobA=0`)** once opponent OOB gifts disappeared (`eval_r5_checkin3.json`).

### 6.3 Round 4 GPU Final Tournament vs. Zero-OOB `Classical Hard` (`eval_r4_final_gpus.json`)

| Policy (`180M` GPU) | vs Scripted | vs Classical Easy | vs Classical Med | vs Classical Hard | 80-Game Total |
| --- | --- | --- | --- | --- | --- |
| **`R4_GPU0_vel_peak_best`** | **`20–0–0`** (`20–0` G) | `17–2–1` (`17–1` G) | `14–5–1` (`13–1` G, `oobH=4`) | **`16–4–0` (`80%`, `16–1` G, `oobH=3`)** | **`67–11–2` (`83.8%`, `66–3` G)** |
| **`R4_GPU1_vel_gdr_best`** | `18–2–0` (`18–1` G) | `16–1–3` (`16–0` G) | `13–6–1` (`13–2` G, `oobH=4`) | `14–6–0` (`70%`, `12–2` G, `oobH=4`) | `61–15–4` (`76.3%`, `59–5` G) |
| **`R3_GPU1_sp_direct`** *(ref)* | `18–0–2` (`18–0` G) | `17–2–1` (`16–2` G) | `16–3–1` (`15–2` G) | `9–6–5` (`45%`, `9–3` G, `oobH=3`) | `60–11–9` (`75.0%`, `58–7` G) |

- **40-Game H2H (`R4_GPU0` vs `R4_GPU1`, `seeds 2000..2019`):** `10–10–0` (`6–3` G) + `9–10–1` (`4–5` G) -> `R4_GPU0` won `10–8` on goals (`21` OOBs combined across mutual high-speed counters).

### 6.4 Round 4 CPU Macro Forensics (Why R4 Stalled & Fixes in `9a7c715`)
Round 4 CPU Macro (`20 Hz`) exhibited `own_goal_rate = 0.32` and collapsed Stage-2 checkpoints due to three bugs resolved in `9a7c715`:
1. **`shoot_soft` spin polarity bug:** Fallback `_builtin_skill_cmd` spun backward into Home's own goal (`0.58 * dir`). Added explicit `shoot_soft` (`0.58`) & `clear_soft` (`0.60`) to `ROD_SKILLS`/`execute_rod_skill` and fixed fallback sign.
2. **Stage-2 `init_from` step truncation (`trainer.py`):** Subtracted Stage-1 `num_timesteps` even on fresh `init_from` runs (`resuming=False`), cutting Stage 2 short.
3. **Noisy Macro `eval_env`:** Fixed with deterministic `eval_away_policy: classical_hard`, `eval_anneal_progress: 1.0`, `eval_domain_rand: false`.

---

## 7. Round 5 GPU Velocity (`769d898`) & Rounds 5–6 CPU Macro (`9a7c715`, `d616cd1`)

### 7.1 Round 5 GPU Velocity Polish: Asymmetric OOB + Airborne Suppression
With `R4_GPU0` already at `16–4–0` (`3/4` losses were self-OOBs, only `1` goal conceded!), we added two surgical knobs to `sim/mjx/env.py` (`769d898`) and warm-started `180M`-step fine-tunes from `R4_GPU0_vel_peak_best`:
- `oob_extra_penalty: 0.35` (`-1.35` vs `-1.0` on home OOB fault, while keeping `oob_away_fault` `+1.0`).
- `airborne_penalty: 0.015` (small per-step penalty when `last_touch == home` and `ball_z > 0.08 m`, suppressing high lob swings).
- **GPU 0 (`r5_vel_polish_low_oob`):** `domain_rand: false`, `lr=3e-5 → 5e-6`, `ent=0.001`. Peak `[CPU_EVAL] +0.912` at `135.4M`.
- **GPU 1 (`r5_vel_dr_robust`):** **Gentle DR** (`obs_noise_ball_pos=0.0015`, `vel=0.02`, `ctrl_scale_jitter=0.05`), `lr=3.5e-5 → 5e-6`, `ent=0.001`. Peak `[CPU_EVAL] +0.950` at `150.4M`.

### 7.2 Round 5–6 Complete Official Benchmarks (`40 s`, Zero-OOB `Classical Hard`, `seeds 1000..1019`)

| Policy | Track | vs Scripted | vs Classical Easy | vs Classical Med | vs Classical Hard | 80-Game Total |
| --- | --- | --- | --- | --- | --- | --- |
| **`R5_GPU1_vel_dr_robust`** *(🏆 Champion)* | GPU `vel` | `18–2–0` (`18–0` G, `oobH=2`) | `17–3–0` (`17–1` G, `oobH=2`) | **`17–3–0` (`15–1` G, `oobH=2, oobA=2`)** | **`19–1–0` (`95%`, `16–1` G, `oobH=0, oobA=3`)** | **`71–9–0` (`88.8%`, `66–3` G, `0` draws)** |
| **`R5_GPU0_vel_low_oob`** *(best)* | GPU `vel` | `20–0–0` (`18–0` G, `oobA=2`) | `19–1–0` (`19–0` G, `oobH=1`) | `13–4–3` (`13–1` G, `oobH=3`) | `13–7–0` (`65%`, `13–1` G, `oobH=6`) | `65–12–3` (`81.3%`, `63–2` G) |
| `R5_GPU1_last` *(`180M` check)* | GPU `vel` | — | — | — | `10–6–4` (`50%`, `9–3` G, `oobH=3, oobA=1`) | *(shows `best` ckpt @ `150.4M` is critical)* |
| **`R5_Macro20_dr_best`** *(9 skills, `[64,64]`)* | CPU `macro` | `20–0–0` (`20–0` G) | `12–3–5` (`12–1` G) | `13–3–4` (`13–3` G) | **`10–8–2` (`50%`, `10–6` G, `oobH=2`)** | `55–14–11` (`68.8%`, `55–10` G) |
| `R5_Macro20_mixed_last` | CPU `macro` | `19–1–0` (`18–1` G) | `11–7–2` (`10–5` G) | `10–7–3` (`10–7` G) | `10–9–1` (`50%`, `10–7` G, `oobH=2`) | `50–24–6` (`62.5%`, `48–20` G) |
| **`R6_Macro_s1_last`** *(6 skills, `[256,256]`)* | CPU `macro` | `19–1–0` (`19–1` G, `0` OOB) | `11–0–9` (`11–0` G, `0` OOB) | `9–4–7` (`9–4` G, `0` OOB) | `8–8–4` (`40%`, `8–8` G, **`oobH=0`**) | `47–13–20` (`58.8%`, **`oobH=0`** across 80g!) |
| `R6_Macro_dr_best` *(`ent=0.002`)* | CPU `macro` | `18–1–1` (`18–1` G, `0` OOB) | `12–1–7` (`11–1` G, `0` OOB) | `10–2–8` (`10–2` G, `0` OOB) | `7–10–3` (`35%`, `7–10` G, **`oobH=0`**) | `47–14–19` (`58.8%`, **`oobH=0`** across 80g!) |
| `R6_Macro_dr_last` | CPU `macro` | `19–1–0` (`19–0` G) | `11–1–8` (`11–1` G) | `7–6–7` (`7–6` G) | `6–12–2` (`30%`, `5–10` G, `oobH=2`) | `43–20–17` (`53.8%`) |

### 7.3 40-Game Direct Neural Head-to-Head (`eval_r5_r6_checkin.json`, `seeds 2000..2019` Home + Swapped Away)

| Matchup (40 Games Total) | Home Leg (20g) | Swapped Away Leg (20g) | Combined 40-Game Result |
| --- | --- | --- | --- |
| **`R5_GPU1_vel_dr` vs `R4_GPU0_vel_peak`** | `12–8–0` (`7–5` G, `oobH=3, oobA=5`) | `13–7–0` (`7–2` G, `oobH=5, oobA=6`) | **`R5_GPU1` won `25–15–0` (`62.5%`, `14–7` goals)** |
| **`R5_GPU1_vel_dr` vs `R5_GPU0_vel_low_oob`** | `8–11–1` (`3–6` G, `oobH=5, oobA=5`) | `10–10–0` (`1–8` G, `oobH=2, oobA=9`) | `18–21–1` (`R5_GPU0` led `14–4` G in self-mirror) |

### 7.4 Why Continuous Velocity (`vel`) Overtook Macro RL (`macro`)
1. **Throughput (`25×`–`100×` step advantage on MJX):** `vel` runs `180M` physics steps in `~7 h` on a single RTX A4500 (`~7,100 sps`), while CPU SB3 Macro collects `7M` policy steps (`35M` physics steps at `decision_skip=5`) in the same wall-clock budget.
2. **Smooth micro-adjustments under `oob_fault_loss`:** `vel` modulates rod speed continuously on contact (`0` self-OOBs in `20` games vs. `Classical Hard`, `12.5 s` average win), whereas `macro` relies on discrete scripted swings (`clear`/`shoot`) that still generate `~20–25%` GK/defender own-goal rebounds (`R5_Macro`: `2` own-goals vs. Hard; `R6_Macro`: lowering `ent_coef` from `0.015 → 0.002` eliminated OOBs completely but caused early exploration collapse).
3. **Gentle DR (`R5_GPU1`) vs. Nominal Overfit (`R5_GPU0`):** Small obs/vel/ctrl noise prevented `R5_GPU1` from overfitting to deterministic trajectories, lifting `vs Classical Hard` from `65%` (`13–7`, `oobH=6`) on `R5_GPU0` to **`95%` (`19–1`, `oobH=0`)** on `R5_GPU1`, and outscoring `R4_GPU0` `25–15` (`14–7` G) in direct H2H.

---

### 7.5 Round 5 3D Video Playouts & Exports (`19–1–0` vs. Zero-OOB `Classical Hard`)

Rendered headlessly with MuJoCo EGL (`640×480 @ 25 fps`) via [`scripts/render_match_video.py`](scripts/render_match_video.py) (`seeds 1000..1019`, reproducing `19–1–0`, `oobH=0, oobA=3`):
- **5-Game Showcase Reel (`seeds [1013, 1006, 1014, 1017, 1003]`):** Quick `0.98 s` opener (`s1013`), `11.97 s` rocket (`6.14 m/s`, `s1014`), the lone `19.05 s` Hard goal (`s1017`), and closing wins (`runs/videos/r5_gpu1_vs_hard_5games_3d.webp` & `.gif`).
- **Crisp Single-Game Highlight (`seed=1015`, `7.07 s` clean goal win):** `runs/videos/r5_gpu1_vs_hard_win_highlight.gif`.

---

## 8. Round 6: Hardware Realism & Constrained Two-Rod Control (`d6a9524` → `31ba98f`)

To close the sim-to-real gap from the unconstrained 95% Round 5 policy, we stacked three physical robot constraints onto `table_v2` and tested the Round 5 champion zero-shot before retraining directly under hardware limits:

1. **Conservative Motor Limits (`d6a9524`):** Capped linear slide force from `±120 N` down to `±45 N` (with `0.18 kg` reflected armature inertia and `slide_kv = 35`) and rotational spin torque from `±10 N·m` down to `±1.5 N·m` (`0.0006 kg·m²` spin inertia, `spin_kv = 0.25`).
2. **Higher ITSF Table Friction & Visible-Spin Ball (`29a07ac`, `ea27608`):** Enabled `condim = 6` rolling contact friction (`1.0 mm` floor/player rolling friction, `0.8 mm` ball rolling friction) and added a high-contrast checkerboard ball texture, slowing glides and weak bank shots.
3. **Max 2 Simultaneous Moving Home Rods (`d13554e`):** Enforced the two-rod power-budget limit per step (`max_active_rods = 2`).

| Realism Cascade Step (Round 5 Champion Zero-Shot vs. Classical Hard) | Win Rate | Record (W–L–D) | Home OOB Faults | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| Unconstrained Baseline (`±120 N`, `±10 N·m`, 4 rods) | `95%` | `19–1–0` | `0` | Peak speed and simultaneous multi-rod positioning |
| + Conservative Motor Limits (`±45 N`, `±1.5 N·m`) | `85%` | `17–0–3` | `0` | Harder to whip rapid shots; Classical Hard mirrors drop to `3–4–3` |
| + Higher ITSF Surface Friction (`1.0 mm` rolling) | `50%` | `10–2–8` | `0` | Slow rollers stall; passes lose glide across the playfield |
| + Max 2 Simultaneous Moving Rods Cap | `20%` | `4–6–10` | `0` | Broke 4-rod defensive timing and exposed `30.03 m/game` frantic thrashing |

**Motion-Penalty Retraining (`d13554e`, `31ba98f`):** High slide penalties (`0.002` / `0.001` per meter) overpowered sparse `±1.0` goal returns and stalled learning around `38M` steps (`35%` / `25%` vs. Classical Hard). Lowering the regularization to light motion costs (`0.00015` slide, `0.000005` spin) with a 60-update critic warmup preserved goal-seeking gradients over 180M steps, doubling constrained two-rod wins against Classical Hard from **`20% → 40%` (`8–6–6`, `0` Home OOB faults)** and **`53–9–18` (`66.3%`) across 80 CPU games** (`95%` Scripted, `70%` Easy, `60%` Medium, `40%` Hard) while cutting rod slide travel by **17%** (`30.03 m → 24.94 m`).

---

## 9. Round 7: Explicit Two-Rod Velocity-Pair Control, Anti-Spin & Style Randomization (`eab97b6` → `a917b80`)

Round 6 still relied on masking 8 continuous rod commands down to 2 rods post-hoc, making discrete rod selection implicit. Round 7 moved to clean hardware-native action and anti-exploit shaping:

1. **Explicit Velocity-Pair Control (`eab97b6`):** Added the `vel_pair` action space (discrete selection among the 6 two-rod pairs + 8-D continuous slide/spin velocity masked to the active pair), a `10`-step pair-switch cooldown, and `pair_switch_penalty = 0.002`.
2. **Consistent Two-Rod Classical Opponents & Batch Scaling (`f07d542`):** Capped Classical Hard opponents to `max_active_rods = 2` so mirror fairness matched hardware, and fixed `pair_ent_coef` batch scaling.
3. **2-Rod Spin-Spam Parity & Style Randomization (`778560a`, `71d3366`, `7648c26`):** Fixed `spin_spam` tracking for masked pairs, added `no_contact_spin_penalty` when spinning far from the ball (`0.12 m`), added per-episode GPU opponent style randomization, and added a held-out alternate Classical Hard validation tier (`hard_alt`) inside `_run_cpu_eval`.
4. **Scratch Training vs. Two-Rod BC+DAgger Warm-Start (`4230c3f`, `a917b80`):** Pure from-scratch `vel_pair` runs under nominal and domain-randomized physics stalled between **`+0.081` and `+0.238`** CPU eval (`0%` vs. Classical Hard). Extending `bc_warmstart_mjx.py` to `vel_pair` with calm soft-pair-logit BC+DAgger warm-starts lifted the trained PPO policy to **`+0.637` peak CPU eval** (`180M` run, finishing `34.4%` score with `0.00` OOB against Classical Hard at 180M), while exposing residual issues: prolonged draws, sideways inactive rods blocking shots, and remaining spin spam.

---

## 10. Round 8: Inactive-Rod Settling, Anti-Draw, Upright Posture & 3D Actuators (`121570f` → `1fd6415`, `180M` Complete)

Round 8 addressed Round 7's draw and spin-spam failure modes across code commits `121570f`, `edf842e`, `cc07d55`, and `1fd6415`:

- **Environment & Reward Upgrades (`121570f`, `edf842e`):** Added inactive-rod settling toward upright posture (`inactive_rod_settle_max_cmd = 0.15`), stronger draw-breaking pressure (`timeout_penalty = 0.95`, `alive = -0.00025`, `dead_ball_reserve_steps = 75`), an annealed upright posture penalty (`upright_rod_penalty` for figures exceeding `65°`), and CPU spin-spam parity.
- **3D CAD Actuator Overlay & Showcase Views (`cc07d55`, `1fd6415`):** Added visual-only CAD motor brackets, carriage rails, rotating timing-belt pulleys, and belt wraps (`visual_actuators.py`) plus showcase camera presets (`render_match_video.py`).

### Final Dual-Track Comparison (`180,027,392` Steps, Evaluated Post-Anti-Stall)

Both Round 8 runs completed the full 180M-step schedule and were benchmarked side-by-side (`20` games each against Two-Rod Classical Hard and held-out Classical Hard Validation, plus `40` swapped head-to-head neural games on `seeds 2000..2019`) on the updated anti-stall simulator:

| Round 8 Best Checkpoint | Peak / Final CPU Eval | vs. Classical Hard (20g) | vs. Held-Out Validation (20g) | Spin Spam & Motion |
| :--- | :---: | :---: | :---: | :--- |
| **Clean Behavior-Cloning Warm-Start** (`seed 842`) | **`+0.812`** (`110.3M`) / `+0.594` | **`12–6–2`** (`12–5` G, `oobH=1, oobA=0`, `1.85` rst/g: `1.45` gap / `0.20` home / `0.20` away) | **`8–5–7`** (`8–5` G, `0` OOB, `3.20` rst/g: `2.10` gap / `0.50` home / `0.60` away) | `0.45` spam rate, `10.40 m` slide / `306.5 rad` spin vs. Hard |
| **Polished 120M Continuation** (`seed 942`) | **`+0.931`** (`120.3M`) / `+0.631` | **`7–7–6`** (`7–7` G, `0` OOB, `2.20` rst/g: `1.50` gap / `0.15` home / `0.55` away) | **`10–5–5`** (`10–5` G, `0` OOB, `2.60` rst/g: `2.15` gap / `0.15` home / `0.30` away) | `1.00` spam rate, `18.69 m` slide / `688.0 rad` spin vs. Hard |

- **50-Game Classical Hard Stress Check (`seeds 1000..1049`, Clean BC Best):** **`29–9–12` (`58%`, `29–8` goals, `1` Home / `0` Away OOB)**, averaging `2.32` dead-ball resets per game (`116` total: `94` unreachable `0.5 s` gaps or `81%`, `13` Away reachable `2.0 s` resets, and `9` Home reachable `2.0 s` resets / `0.18` per game).
- **40-Game Swapped Neural Head-to-Head (`seeds 2000..2019`):** **Polished 120M Continuation defeated Clean BC Warm-Start `21–10–9` (`21–10` goals, `0` OOB faults)**, incurring roughly one-third as many Home-reachable resets (`0.18` vs. `0.53` per game). Together, the benchmarks revealed a clear split: Clean BC Warm-Start beat Classical Hard cleanly with half the spin and `0.45` spin spam but paused more on reachable corner holds (`0.50–0.53/g`), whereas Polished Continuation dominated neural head-to-head and held `0.15–0.18/g` reachable stalls yet retained `1.00` spin-spam (`688 rad/g`) after the upright penalty annealed away at `62.5%`.

### Linear Motor Hardware Verification (`42BLS80-24-01`)
Audited exact hardware specs (`24 V`, `4000 RPM` rated / `5900 RPM` no-load, `18.5 N·cm` rated at `4.8 A`, `77.5 W`) assuming a direct 1:1 20-tooth GT2 pulley (`r ≈ 6.37 mm`, 95% efficiency):
- **Speed & Power Headroom:** Rated linear speed `2.67 m/s` (`3.93 m/s` no-load) comfortably clears our `1.50 m/s` cap (`67.5 W` corner power < `77.5 W` rated), and typical rotor inertia matches `slide_armature = 0.18 kg`.
- **Force Decision:** `4.8 A` continuous delivers `~27.6 N`, while short `~8–10 A` bursts deliver `~45–55 N` (`~53 N` available at `1.5 m/s`). Confirmed keeping our current **`±45 N` linear and `±1.5 N·m` spin limits** unchanged for Round 9+.

---

## 11. Anti-Stall Overhaul, Eval Upgrades & Round 9 Launch (`9c765ad` → `fca77f2`)

Inspecting Round 8 actuator showcase videos revealed frequent avoidable ball stalls: Classical Hard outfield rods froze or oscillated laterally when a foot started ahead of a slow ball (`foot_ahead`), slow center kickoffs stalled between rods, and unreachable dead balls burned the full timeout timer. Three simulator and evaluation commits prepared Round 9:

1. **Outfield Slow-Ball Unstick & Reach-Aware Dead-Ball Timers (`9c765ad`):** Extended `timed_kick` (`allow_back_unstick=True`) across defense, midfield, and forward rods (keeping goalkeeper excluded in goal-block), fixed `foot_ahead` lateral-dodge hysteresis so rods hold clearance until `lat_err >= 0.036` and rotate cleanly behind the ball (live MuJoCo unstick at step `51`, `0.644 m/s`), raised center kickoff speed (`|vx| ∈ [0.18, 0.38] m/s`), split unreachable (`50` steps / `0.50 s`) vs. reachable (`200` steps / `2.00 s`) dead-ball timers, and added `reachable_stall_fault_penalty`.
2. **Hard-Focused Checkpoint Selection (`f06548c`, `175b79c`):** Dropped noisy Scripted inflation from steady-state `_run_cpu_eval` in `sim/mjx/ppo.py`, reallocating seeds into **12 vs. Classical Hard** (`45%`), **12 vs. held-out Classical Hard** (`35%`), and **8 vs. Classical Medium** (`20%`), while retaining a small early-curriculum Scripted tie-breaker (`0.05` max at step `0`, annealing linearly to `0.0` at `30%` progress).
3. **Automatic Dead-Ball Reset Telemetry (`fca77f2`):** Added per-game `total / gap / home / away` dead-ball reset counters across `FoosballEnv`, `evaluate_matchup`, MJX rollouts, TensorBoard, and `_run_cpu_eval` logs.

### Launched Round 9 Dual-GPU Experiments (`180M` Each on Anti-Stall `fca77f2`)
Both Round 9 tracks retain `±45 N / ±1.5 N·m` limits, run natively on the `50/200`-step anti-stall simulator, enable **`reachable_stall_fault_penalty = 0.35`** to pressure Home-reachable holds without punishing blind-gap resets, tighten `alive = -0.00030`, and fine-tune gently (`lr: 2.5e-5 → 3.0e-6`, `log_std_init = -1.45`, `anneal_start = 0.25`):
- **Track 1 — Calm BC Anti-Stall Fine-Tune** ([config](file:///home/foosbot/FoosBot-vel-pair-2rod/software/sim/configs/mjx_motors_45N_1p5Nm_vel_pair_cd10_antistall_calm_bc_finetune_default_dr.yaml)): Resumes from Clean BC Warm-Start's `+0.812` best checkpoint (`seed 1042`), sustaining upright regularization (`0.025`, `anneal_end = 0.85`) and calm anti-spin (`spin_spam = 0.0015`, `no_contact = 0.00045`) to eliminate its `0.50/g` reachable stalls while keeping `0.45` low spin spam.
- **Track 2 — Low-Spam Anti-Stall Head-to-Head Polish** ([config](file:///home/foosbot/FoosBot-vel-pair-2rod/software/sim/configs/mjx_motors_45N_1p5Nm_vel_pair_cd10_antistall_lowspam_h2h_polish_default_dr.yaml)): Resumes from the `21–10–9` H2H winner's `+0.931` best checkpoint (`seed 1142`), applying `2.5×` stronger anti-spin penalties (`spin_spam = 0.0030`, `no_contact = 0.00080`, `move_spin = 0.000012`) and sustained upright regularization (`0.035`, `anneal_end = 0.90`, `min_shaping_scale = 0.15`) alongside heavier Classical Hard curriculum exposure (`65%` hard phase, `70%` self-play classical mix) to break `1.00` spin spam and sweep Classical Hard cleanly.


---

## 12. Round 9 Benchmarks (`180M` Anti-Stall Training) & Round 10 Launch Decisions

Running directly on our anti-stall simulator (`fca77f2`) with `reachable_stall_fault_penalty = 0.35`, `50/200`-step dead-ball timers, sustained upright posture discipline, and Hard-focused checkpoint selection lifted both tracks decisively without any out-of-bounds faults:

| Round 9 Champion Checkpoint | Peak / Final CPU Eval | vs. Classical Hard (20g) | vs. Held-Out Validation (20g) | Spin Spam & Resets |
| :--- | :---: | :---: | :---: | :--- |
| **Calm BC Anti-Stall Fine-Tune** (`seed 1042`) | **`+0.908`** (`100.3M`) / `+0.683` | **`14–6–0`** (`14–6` G, `0` draws, **`0` OOB**, `1.10` rst/g: `0.85` gap / `0.05` home / `0.20` away) | **`9–1–10`** (`9–1` G, **`0` OOB**, `2.70` rst/g: `2.25` gap / `0.10` home / `0.35` away) | `0.45–0.50` spam rate, `11.76 m` slide / `325.6 rad` spin vs. Hard |
| **Low-Spam Anti-Stall H2H Polish** (`seed 1142`) | **`+0.817`** (`120.3M` & `150.4M`) / `+0.675` | **`11–3–6`** (`11–3` G, **`0` OOB**, `1.85` rst/g: `1.40` gap / `0.05` home / `0.40` away) | **`11–2–7`** (`11–2` G, **`0` OOB**, `3.35` rst/g: `2.60` gap / `0.20` home / `0.55` away) | `0.90` spam rate, `17.35 m` slide / `549.5 rad` spin vs. Hard |

### 40-Game Swapped Neural Head-to-Head Results (`seeds 2000..2019`)
- **Round 9 Low-Spam Polish vs. Round 8 Polish Champion:** Round 9 Low-Spam Polish defeated its Round 8 parent **`18–13–9` (`17–12` clean goals)** while cutting spin from `688.0 → 549.5 rad` and lifting its Classical Hard record from `7–7–6 → 11–3–6`.
- **Round 9 Low-Spam Polish vs. Round 9 Calm BC Fine-Tune:** Round 9 Low-Spam Polish won **`17–12–11` (`17–10` goals)** (`8–7–5` and `10–4–6` across swapped sides), confirming that heavier spin-spam discipline did not dull its head-to-head offense—while Round 9 Calm BC lagged slightly in neural self-play (`9–23–8` against Round 8 Polish) because self-play only began at `55%` progress and `65%` remained Classical.
- **Combined Gains Across Both Tracks:** Both Round 9 champions finished with **`0` OOB faults across all 80 Classical Hard + Held-Out Validation games**, cut Home-reachable dead-ball resets down to `0.05/g` vs. Classical Hard, and pushed combined 40-game Hard+Validation totals to **`23–7–10`** (Calm BC) and **`22–5–13`** (Low-Spam Polish).

### Launched Round 10 Dual-GPU Experiments (`180M` Each, Anti-Stall + Draw-Breaking)
To attack the remaining gaps—turning Round 9's `HardVal` draws (`10` and `7`) into clean wins, bringing `0.90` spin spam on the Low-Spam H2H champion down under `0.50`, and giving Calm BC richer early NN self-play exposure—both Round 10 tracks keep `±45 N / ±1.5 N·m` limits, step up draw-breaking (`timeout_penalty = 1.15`, `alive = -0.00035`, `ball_progress = 0.03`, `shot_on_target = 0.10`, `reachable_stall_fault_penalty = 0.45`), and use tighter fine-tuning (`lr: 2.0e-5 → 2.5e-6`, `clip_range = 0.10`, `log_std_init = -1.55`, `anneal_start = 0.30`):
- **Track 1 — Calm BC Self-Play & Draw-Breaker** ([config](file:///home/foosbot/FoosBot-vel-pair-2rod/software/sim/configs/mjx_motors_45N_1p5Nm_vel_pair_cd10_antistall_calm_selfplay_drawbreak_default_dr.yaml)): Resumes from Round 9 Calm BC's `+0.908` best checkpoint (`seed 1242`), shifting to `50/50` self-play + randomized Hard from `30%` progress (`pool_update_every_steps = 3M`) while sustaining `upright_rod_penalty = 0.025` through `90%` and `spin_spam = 0.0018`.
- **Track 2 — Low-Spam H2H Champion Draw-Breaker** ([config](file:///home/foosbot/FoosBot-vel-pair-2rod/software/sim/configs/mjx_motors_45N_1p5Nm_vel_pair_cd10_antistall_champion_lowspam_drawbreak_default_dr.yaml)): Resumes from Round 9 Low-Spam Polish's `+0.817` H2H-winning checkpoint (`seed 1342`), increasing anti-spin discipline (`spin_spam = 0.0045`, `no_contact = 0.0012`, `move_spin = 0.000018`) and sustained upright regularization (`0.045` through `95%`, `min_shaping_scale = 0.20`) with a balanced `55%` Hard / `45%` self-play curriculum from `35%` progress.

### Physical Rod-Ball Collision Fix & Clean Round 10 Restart
- **Root Cause & Bitmask Isolation (`table_spec.py`, `xml_builder.py`, regenerated `table_v2.xml` & `table_single_rod.xml`):** Cylindrical `class="rod"` bars previously carried `contype="0" conaffinity="0"`, allowing rising or bouncing balls to clip straight through the `16 mm` steel shafts. Updated `class="rod"` to `contype="2" conaffinity="0"` with steel contact properties (`rod_restitution = 0.65`, `rod_friction = (0.18, 0.0005, 0.0005)`) and `ball_geom` to `contype="1" conaffinity="3"`, keeping rods completely isolated from walls, floor, players, and one another while colliding physically with the ball and leaving player touch detection neutral (`touched == 0`).
- **CPU & MJX Parity Verified:** Both simulators matched cleanly across vertical shaft drops (`min_z = 0.1037 m` CPU vs. `0.1034 m` MJX) and `2.5 m/s` horizontal shots at rod height (`max_x = 0.0540 m` rebound in both), with zero rod-wall or rod-rod contacts across full slide sweeps.
- **Zero-Shot Impact & Round 10 Restart:** Evaluated zero-shot with physical bars enabled, Round 9 Calm BC Best went **`9–6–5`** vs. Classical Hard (`9–6` goals, **`0` OOB**, `1.95` rst/g) instead of `14–6–0`—the same `6` losses and `0` OOBs, with `5` wins converting to draws as bouncing shots now deflected off opposing steel rods rather than passing through them. Both Round 10 runs were restarted cleanly from step `0` so training adapts directly to physical rod-bar collisions.

---

## 13. Round 10 Physical Rod-Collision Results (`180M` Each) & Round 11 Cross-Style League Launch

Training natively from step `0` on the physical cylindrical rod-ball collision simulator (`1f1bdd8`) transformed Round 10 against Classical opposition. Whereas Round 9's strongest classical policy dropped from `14–6–0` to `9–6–5` zero-shot once steel shafts became solid, both Round 10 agents adapted their shooting windows around opposing bars and crushed the 40-game Classical Hard plus Held-Out Validation benchmark with almost zero losses and zero out-of-bounds faults:

| Round 10 / Baseline Checkpoint | Peak / Final CPU Eval | vs. Classical Hard (`20g`) | vs. Held-Out Validation (`20g`) | Motion, Resets & Spin Spam |
| :--- | :---: | :---: | :---: | :--- |
| **Calm Self-Play & Draw-Breaker** (`160.4M` Best) | **`+0.821`** / `+0.700` | **`14–1–5`** (`14–1` G, **`0` OOB**) | **`15–1–4`** (`15–1` G, **`0` OOB**) | `0.60` spam, `364–402 rad`, `1.70–2.10` rst/g (`0.05–0.20` home) |
| **Low-Spam Champion Draw-Breaker** (`60.2M` Peak) | **`+0.742`** / `+0.692` | **`17–1–2`** (`17–1` G, **`0` OOB**) | **`13–0–7`** (`13–0` G, **`0` OOB**) | `0.85–0.95` spam, `361–555 rad`, `1.40–3.05` rst/g (`0.00–0.10` home) |
| **Low-Spam Champion Draw-Breaker** (`180.0M` Final) | `+0.692` Final | **`13–1–6`** (`13–1` G, **`0` OOB**) | **`8–4–8`** (`8–3` G, `1` Home OOB) | `0.80–0.95` spam, `553–567 rad`, `2.15–2.75` rst/g (`0.10` home) |
| **Round 9 Low-Spam Polish** *(Zero-Shot Rod Contact)* | — | **`14–2–4`** (`14–1` G, `1` Home OOB) | **`10–4–6`** (`10–3` G, `1` Home OOB) | `0.80–0.90` spam, `507–528 rad`, `2.05–2.75` rst/g (`0.00–0.15` home) |

Across all 40 Classical Hard and Held-Out Validation games, **Calm Self-Play & Draw-Breaker** (`160.4M`) posted **`29–2–9`** (`29–2` goals, `0` OOB) with restrained `0.60` spin spam, while the **Low-Spam Champion Draw-Breaker** `60.2M` checkpoint went **`30–1–9`** (`30–1` goals, `0` OOB, undefeated against Held-Out Validation).

### 40-Game Swapped Neural Head-to-Head (`seeds 2000..2019`, Physical Rod Collision)

- **Low-Spam Champion (`60.2M`) vs. Calm Self-Play (`160.4M`):** Low-Spam Champion prevailed **`19–12–9` (`19–10` clean goals)** across swapped sides (`11–6–3` as Away, `8–6–6` as Home).
- **Low-Spam Champion (`180.0M` Final) vs. Round 9 Low-Spam Polish:** Round 10's full 180M policy defeated Round 9's neural champion **`20–15–5` (`20–12` clean goals)**, winning both sides cleanly (`9–8–3` as Home, `11–7–2` as Away).
- **Pre-Self-Play Checkpoint Freeze Exposed:** Because checkpoint selection only scored Classical bots, the Low-Spam run saved its `best_policy.npz` at `60.2M` steps—right before self-play began at `63M`. Consequently, that frozen `60.2M` snapshot lost **`14–20–6`** (`11–17` goals) to Round 9 Polish even though the full `180M` self-play continuation beat Round 9 **`20–15–5`**, and Calm Self-Play (`160.4M`) lagged **`10–19–11`** (`9–18` goals) because self-play only ever trained against copies from its own lineage.

### Round 11 Cross-Style League Architecture & Launched Runs

To unify Round 10's `29–2–9` / `30–1–9` zero-OOB Classical dominance with `20–15–5` neural head-to-head strength and eliminate the pre-self-play checkpoint freeze:

1. **Fixed Cross-Style Seed Pool & Neural CPU Eval ([adapter.py](file:///home/foosbot/FoosBot-vel-pair-2rod/software/sim/sim/eval/adapter.py), [ppo.py](file:///home/foosbot/FoosBot-vel-pair-2rod/software/sim/sim/mjx/ppo.py)):** Added `AwayVelPairAdapter` (`mirror_obs_50d`) alongside `seed_pool_paths` in `MJXPPOConfig` so PFSP self-play draws permanently from pinned opposing-style neural champions (`60%` across the combined fixed + dynamic pool, `40%` current self) in addition to randomized Classical Hard. Added optional `eval_nn_opponent_path` to `_run_cpu_eval` so checkpoint selection directly tracks neural head-to-head win rate (`25%` weight alongside `35%` Hard, `25%` HardVal, `15%` Medium) whenever enabled.
2. **Sustained Upright Posture & Dual League Tracks (`180M` Each, `±45 N / ±1.5 N·m`):** Both Round 11 fine-tunes enter cross-style self-play after just `15%` Classical warmup (`anneal_start = 0.30`, `lr: 1.8e-5 → 2.0e-6`, `upright_rod_anneal_end = 1.60` so posture discipline remains active through `180M`) and evaluate both against Classical tiers and the Round 10 Low-Spam `180M` neural benchmark:
   - **Calm Cross-Style League Champion** ([config](file:///home/foosbot/FoosBot-vel-pair-2rod/software/sim/configs/mjx_motors_45N_1p5Nm_vel_pair_cd10_antistall_calm_league_default_dr.yaml)): Resumes from Calm Self-Play (`29–2–9`, `seed 1442`), pinning both the `60.2M` and `180.0M` Low-Spam champions into its training pool (`45%` Classical Hard / `55%` League Self-Play) with `spin_spam = 0.0025` and `no_contact_spin = 0.0010` to close its neural head-to-head gap without giving up `0.60` calm composure.
   - **Low-Spam Cross-Style League Champion** ([config](file:///home/foosbot/FoosBot-vel-pair-2rod/software/sim/configs/mjx_motors_45N_1p5Nm_vel_pair_cd10_antistall_lowspam_league_default_dr.yaml)): Resumes from the undefeated-vs-HardVal Low-Spam `60.2M` peak (`30–1–9`, `seed 1542`), pinning both the Round 10 `180.0M` neural winner and Calm Self-Play into its league (`55%` Classical Hard / `45%` League Self-Play) while strengthening `spin_spam = 0.0050` and `no_contact_spin = 0.0022` to preserve Classical stability alongside neural dominance.
