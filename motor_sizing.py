import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar

def evaluate_motor(
    stall_torque_Nm=0.13,     # Motor shaft stall torque (N*m)
    no_load_rpm=6100.0,       # Motor free speed (RPM)
    rotor_inertia=3.5e-6,     # Motor armature inertia (kg*m^2)
    load_inertia=1.225e-3,    # Foosball rod inertia (kg*m^2)
    target_deg=90.0,          # Shot travel angle (deg)
    efficiency=0.85,          # Gearbox efficiency
    ratios=[3.7, 5.2, 10.4, 13.7, 19.2, 60.0]
):
    target_rad = np.radians(target_deg)
    w_nl_motor = no_load_rpm * (2 * np.pi / 60.0)
    
    t_max = 0.12  # 120 ms
    t = np.linspace(0, t_max, 500)
    
    plt.figure(figsize=(10, 6))
    
    print(f"{'Ratio':<8} | {'Impact Speed (rad/s)':<20} | {'Impact Speed (RPM)':<18} | {'Time to Hit (ms)':<16}")
    print("-" * 70)
    
    for G in ratios:
        # Reflected dynamics at output shaft
        J_eq = load_inertia + efficiency * (G**2) * rotor_inertia
        w_nl_out = w_nl_motor / G
        tau_stall_out = efficiency * G * stall_torque_Nm
        tau_m = (J_eq * w_nl_out) / tau_stall_out
        
        # Velocity and position trajectories
        omega = w_nl_out * (1.0 - np.exp(-t / tau_m))
        theta = w_nl_out * (t - tau_m * (1.0 - np.exp(-t / tau_m)))
        
        # Solve for strike time
        hit_fn = lambda t_val: w_nl_out * (t_val - tau_m * (1.0 - np.exp(-t_val / tau_m))) - target_rad
        try:
            sol = root_scalar(hit_fn, bracket=[1e-4, 1.0], method='brentq')
            t_hit = sol.root
            w_hit = w_nl_out * (1.0 - np.exp(-t_hit / tau_m))
            print(f"{G:<8.1f} | {w_hit:<20.2f} | {w_hit * 60 / (2*np.pi):<18.1f} | {t_hit*1000:<16.1f}")
            plt.plot(t * 1000, omega, label=f"G = {G}:1 (Impact: {w_hit:.1f} rad/s)")
            plt.plot(t_hit * 1000, w_hit, 'ro')  # Marker at 45 deg hit
        except ValueError:
            plt.plot(t * 1000, omega, label=f"G = {G}:1 (Doesn't reach {target_deg}° in 1s)")
            
    plt.title(f"Foosball Rod Velocity vs Time ({target_deg}° Stroke Target)", fontsize=13)
    plt.xlabel("Time (ms)", fontsize=11)
    plt.ylabel("Output Angular Velocity (rad/s)", fontsize=11)
    plt.axhline(40, color='black', linestyle='--', label='Desired 40 rad/s Target')
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    evaluate_motor()