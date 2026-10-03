import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# Physics model
def compute_trajectory(stall_torque, free_rpm, m_load, G, r_eff, eta, J_ext, J_m=3.5e-6, t_max=0.2):
    omega_0 = free_rpm * (2 * np.pi / 60.0)
    # Reflected inertia at motor shaft
    J_eq_m = J_m + (J_ext / (G**2)) / eta + (m_load * (r_eff**2)) / eta
    tau_m = (J_eq_m * omega_0) / stall_torque
    v_max = omega_0 * r_eff
    
    t = np.linspace(0, t_max, 300)
    v = v_max * (1.0 - np.exp(-t / tau_m))
    x = v_max * (t - tau_m * (1.0 - np.exp(-t / tau_m)))
    return t, v, x, v_max

fig, (ax_v, ax_x) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
plt.subplots_adjust(left=0.1, bottom=0.35, hspace=0.15)

# Default params
init_torque = 0.13
init_rpm = 6100
init_mass = 2.0

configs = [
    {"name": "Lead Screw T8 (1:1, 8mm lead)", "G": 1.0, "r_eff": 0.008/(2*np.pi), "eta": 0.45, "J_ext": 1.6e-6, "color": "orange"},
    {"name": "Ball Screw (1:1, 25mm lead)",   "G": 1.0, "r_eff": 0.025/(2*np.pi), "eta": 0.85, "J_ext": 7.2e-6, "color": "purple"},
    {"name": "Direct Belt (1:1, 20T GT2)",    "G": 1.0, "r_eff": 0.040/(2*np.pi), "eta": 0.95, "J_ext": 0.5e-6, "color": "blue"},
    {"name": "Geared Belt (3.7:1, 20T GT2)",  "G": 3.7, "r_eff": (0.040/(2*np.pi))/3.7, "eta": 0.86, "J_ext": 0.5e-6, "color": "green"},
    {"name": "Geared Belt (10:1, 20T GT2)",   "G": 10.0, "r_eff": (0.040/(2*np.pi))/10.0, "eta": 0.80, "J_ext": 0.5e-6, "color": "red"}
]

lines_v = []
lines_x = []

for c in configs:
    t, v, x, _ = compute_trajectory(init_torque, init_rpm, init_mass, c["G"], c["r_eff"], c["eta"], c["J_ext"])
    lv, = ax_v.plot(t * 1000, v, label=c["name"], color=c["color"], lw=2)
    lx, = ax_x.plot(t * 1000, x * 1000, label=c["name"], color=c["color"], lw=2)
    lines_v.append(lv)
    lines_x.append(lx)

ax_v.set_ylabel("Linear Velocity (m/s)", fontsize=11)
ax_v.set_title("Foosball Rod Translation Dynamics: Lead Screw vs Belt Drive", fontsize=12)
ax_v.grid(True, alpha=0.3)
ax_v.legend(loc="upper left", fontsize=9)

ax_x.set_ylabel("Distance Traveled (mm)", fontsize=11)
ax_x.set_xlabel("Time (ms)", fontsize=11)
ax_x.axhline(150, color='black', linestyle='--', label='Target Travel (300 mm)')
ax_x.grid(True, alpha=0.3)
ax_x.legend(loc="upper left", fontsize=9)

# UI Sliders
ax_torque = plt.axes([0.15, 0.22, 0.7, 0.03])
ax_rpm    = plt.axes([0.15, 0.15, 0.7, 0.03])
ax_mass   = plt.axes([0.15, 0.08, 0.7, 0.03])

s_torque = Slider(ax_torque, 'Stall Torque (N·m)', 0.05, 1.0, valinit=init_torque)
s_rpm    = Slider(ax_rpm, 'Free Speed (RPM)', 2000, 15000, valinit=init_rpm, valstep=100)
s_mass   = Slider(ax_mass, 'Rod Mass (kg)', 0.5, 4.0, valinit=init_mass)

def update(val):
    t_val = s_torque.val
    r_val = s_rpm.val
    m_val = s_mass.val
    max_v_seen = 0.5
    for i, c in enumerate(configs):
        t, v, x, v_max = compute_trajectory(t_val, r_val, m_val, c["G"], c["r_eff"], c["eta"], c["J_ext"])
        lines_v[i].set_ydata(v)
        lines_x[i].set_ydata(x * 1000)
        if np.max(v) > max_v_seen:
            max_v_seen = np.max(v)
    ax_v.set_ylim(0, max_v_seen * 1.1)
    fig.canvas.draw_idle()

s_torque.on_changed(update)
s_rpm.on_changed(update)
s_mass.on_changed(update)

plt.show()