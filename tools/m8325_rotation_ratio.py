"""M8325s rotation-ratio tradeoff for the capstone report.

Stall acceleration rises with gear ratio because torque is multiplied by G,
then falls once G^2 times the rotor inertia (plus the external gears) dominates.
A fixed rest-to-rest move also loses top speed as omega_free / G, so the
fastest ratio is not the stall-acceleration peak.

Writes report/figures/gearing.png.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

# Report values: Sections 3 rotation-axis analysis and the S1 modulation model.
J_ROD = 1.225e-3  # kg m^2, sizing inertia
J_ROTOR = 1.0e-4  # kg m^2, ODrive guidance
TAU = 3.32  # N m continuous
W_FREE = 196.0  # rad/s motor no-load at 24 V, 0.78 modulation
V_DROP = 1.5 * 40.0 * 0.024  # V, same 3/2 R they use for copper loss
V_AVAIL = 0.78 * 24.0
W_KNEE = W_FREE * (1.0 - V_DROP / V_AVAIL)
ETA = 0.95
THETA = np.pi / 2  # 90 degree rest-to-rest shot

# Single external stage: 8 mm face, 10 mm pinion pitch radius, aluminum disk.
RHO = 2700.0
FACE = 0.008
R_PINION = 0.010
J_PINION = 0.5 * RHO * np.pi * FACE * R_PINION**4


def eta_of(g):
    return 1.0 if g <= 1.0 + 1e-12 else ETA


def j_of(g):
    if g <= 1.0 + 1e-12:
        return J_ROD + J_ROTOR
    j_load = J_PINION * g**4
    return J_ROD + j_load + g**2 * (J_ROTOR + J_PINION)


def torque_motor(wm):
    if wm <= W_KNEE:
        return TAU
    if wm >= W_FREE:
        return 0.0
    return TAU * (W_FREE - wm) / (W_FREE - W_KNEE)


def alpha_rest(g):
    return eta_of(g) * g * TAU / j_of(g)


def move_time(g, theta=THETA):
    """Minimum-time rest-to-rest. Full continuous torque until the voltage knee,
    then a linear fall to zero at no-load speed. Braking keeps full torque."""
    j = j_of(g)
    e = eta_of(g)
    a_brake = e * g * TAU / j
    dt = 2e-5
    t = 0.0
    th = 0.0
    w = 0.0
    while t < 5.0:
        s_brake = (w * w) / (2.0 * a_brake)
        if th + s_brake >= theta:
            break
        wm = g * w
        if wm >= W_FREE - 1e-9:
            coast = theta - th - s_brake
            if coast > 0.0:
                t += coast / w
                th += coast
            break
        a = e * g * torque_motor(wm) / j
        dw = a * dt
        if g * (w + dw) > W_FREE:
            dw = W_FREE / g - w
            dt_step = dw / a if a > 0 else 0.0
            w += dw
            th += w * dt_step
            t += dt_step
            coast = theta - th - (w * w) / (2.0 * a_brake)
            if coast > 0.0:
                t += coast / w
                th += coast
            break
        w += dw
        th += w * dt
        t += dt

    while w > 1e-9 and t < 5.0:
        dt_step = min(dt, w / a_brake)
        th += w * dt_step - 0.5 * a_brake * dt_step**2
        w -= a_brake * dt_step
        t += dt_step
    return t


def main():
    print(f"J_pinion = {J_PINION:.3e} kg m^2")
    print(f"W_knee = {W_KNEE:.1f} rad/s  (full torque to here)")
    print(f"G for 40 rad/s no-load = {W_FREE / 40:.2f}")

    ratios = np.array([1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6], dtype=float)
    print(f"{'G':>5} {'alpha':>8} {'t90_ms':>8} {'t180_ms':>8} {'w_top':>8}")
    for g in ratios:
        t90 = move_time(g, np.pi / 2)
        t180 = move_time(g, np.pi)
        print(
            f"{g:5.1f} {alpha_rest(g):8.0f} {t90 * 1e3:8.1f} {t180 * 1e3:8.1f} {W_FREE / g:8.1f}"
        )

    g = np.linspace(1.0, 6.0, 501)
    alpha = np.array([alpha_rest(gi) for gi in g])
    t_ms = np.array([move_time(gi) * 1e3 for gi in g])
    i_a = int(np.argmax(alpha))
    i_t = int(np.argmin(t_ms))
    print(
        f"alpha peak G={g[i_a]:.2f} a={alpha[i_a]:.0f}  "
        f"1:1 a={alpha[0]:.0f} ({100 * alpha[0] / alpha[i_a]:.0f}%)"
    )
    print(
        f"time min G={g[i_t]:.2f} t={t_ms[i_t]:.1f} ms  "
        f"1:1 t={t_ms[0]:.1f} ms ({100 * (t_ms[0] / t_ms[i_t] - 1):.0f}% slower)"
    )

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.linewidth": 0.8,
        }
    )
    fig, ax_a = plt.subplots(figsize=(7.4, 4.5))
    ax_t = ax_a.twinx()

    (line_a,) = ax_a.plot(g, alpha, color="#1F7A4D", lw=2.2, label="Acceleration from rest")
    (line_t,) = ax_t.plot(
        g, t_ms, color="#1F4E79", lw=2.2, ls="--", label="Time for a 90° move"
    )

    g_lim = W_FREE / 40.0
    ax_a.axvline(g_lim, color="#888888", lw=0.9, ls=":")
    ax_a.axvline(1.0, color="#555555", lw=0.8, ls="--")

    ax_a.plot(1.0, alpha[0], "o", color="#1F7A4D", ms=6, zorder=5)
    ax_t.plot(1.0, t_ms[0], "o", color="#1F4E79", ms=6, zorder=5)
    ax_a.plot(g[i_a], alpha[i_a], "o", color="#1F7A4D", ms=5, mfc="white", zorder=5)
    ax_t.plot(g[i_t], t_ms[i_t], "o", color="#1F4E79", ms=5, mfc="white", zorder=5)

    ax_a.annotate(
        "1:1 direct drive (selected)",
        xy=(1.02, alpha[0]),
        xytext=(1.25, 1050),
        fontsize=9,
        color="#333333",
        arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6),
        ha="left",
    )
    ax_a.annotate(
        f"stall peak, {g[i_a]:.1f}:1",
        xy=(g[i_a], alpha[i_a]),
        xytext=(3.85, 5000),
        fontsize=9,
        color="#1F7A4D",
        arrowprops=dict(arrowstyle="-", color="#1F7A4D", lw=0.6),
        ha="left",
    )
    ax_t.annotate(
        f"fastest move, {g[i_t]:.1f}:1",
        xy=(g[i_t], t_ms[i_t]),
        xytext=(3.15, 16),
        fontsize=9,
        color="#1F4E79",
        arrowprops=dict(arrowstyle="-", color="#1F4E79", lw=0.6),
        ha="left",
    )
    ax_t.annotate(
        "no-load speed\nbelow 40 rad/s",
        xy=(g_lim, 64),
        xytext=(5.05, 62),
        fontsize=9,
        color="#555555",
        arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6),
        ha="left",
        va="top",
    )

    ax_a.set_xlim(1.0, 6.0)
    ax_a.set_ylim(0, 5600)
    ax_t.set_ylim(0, 72)
    ax_a.set_xlabel("Gear ratio  G  (motor turns per rod turn)")
    ax_a.set_ylabel("Rod acceleration from rest (rad/s²)", color="#1F7A4D")
    ax_t.set_ylabel("Time for a 90° rest-to-rest move (ms)", color="#1F4E79")
    ax_a.tick_params(axis="y", colors="#1F7A4D")
    ax_t.tick_params(axis="y", colors="#1F4E79")
    ax_a.spines["left"].set_color("#1F7A4D")
    ax_t.spines["right"].set_color("#1F4E79")
    ax_a.grid(True, axis="x", color="#dddddd", lw=0.6)
    ax_a.legend(
        [line_a, line_t],
        [line_a.get_label(), line_t.get_label()],
        loc="upper left",
        frameon=False,
    )

    fig.tight_layout()
    out = os.path.join(
        os.path.dirname(__file__), "..", "report", "figures", "gearing.png"
    )
    fig.savefig(out, dpi=200)
    print("wrote", os.path.abspath(out))


if __name__ == "__main__":
    main()
