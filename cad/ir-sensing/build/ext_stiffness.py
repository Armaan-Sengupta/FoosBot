"""Cantilever check for rod_tail_ir_target_extension (hand calc, PETG). Run: python3 ext_stiffness.py"""
import math
RHO = 1.27e-3            # g/mm^3 PETG
E = 1700.0               # N/mm^2, printed PETG along the tube axis (datasheet ~2000; derated for FDM)
G = 9.81e-3              # N per g
DISC_D, DISC_T, TUBE_D = 154.0, 2.5, 20.0
L = 130.5 - 2.5          # free tube length between the disc face and the hub (the hub is clamped on the rod)
m_disc = RHO * math.pi * (DISC_D / 2) ** 2 * DISC_T
m_tube = RHO * math.pi * (TUBE_D / 2) ** 2 * L
I = math.pi * TUBE_D ** 4 / 64
P, w = m_disc * G, m_tube * G / L
lever = L + DISC_T / 2
d_tip = P * lever ** 3 / (3 * E * I) + w * L ** 4 / (8 * E * I)
slope = P * lever ** 2 / (2 * E * I) + w * L ** 3 / (6 * E * I)
d_rim = d_tip + slope * DISC_D / 2
f_n = (1 / (2 * math.pi)) * math.sqrt((3 * E * I / lever ** 3) * 1e3 / ((m_disc + 0.24 * m_tube) * 1e-3))  # Hz (N/mm -> N/m)
J_disc = 0.5 * m_disc * 1e-3 * (DISC_D / 2 * 1e-3) ** 2
print(f"disc {m_disc:.0f} g, tube {m_tube:.0f} g (solid); I = {I:.0f} mm^4")
print(f"static tip sag {d_tip*1000:.0f} um, tilt {math.degrees(slope)*60:.1f} arcmin, rim sag {d_rim*1000:.0f} um")
print(f"first bending mode ~{f_n:.0f} Hz; disc spin inertia {J_disc:.2e} kg m^2")
