"""Line-of-sight / range check for the FoosBot IR rod-position sensors (Sharp GP2Y0A21YK0F, 10-80 cm).

All 8 sensors and targets are on the ROBOT side of the table (Armaan, Discord, Nov 25 2026: electronics on
one side so it can be enclosed):
  * powered rods (4): m8325s_ir_target_spacer disc between motor and coupler, wall-mounted sensor 54 mm off axis
    looking out along the rod at the disc's table-facing side.
  * non-powered rods (4, rev 3): rod_tail_ir_target_extension clamps on the rod TAIL (robot side) and carries a
    disc 132 mm past the rod end; the sensor is on the robot-side CABINET WALL, 45 mm off the rod axis, looking
    out along the rod at the disc's table-facing side (same arrangement as the powered rods).
Everything is checked in a plane perpendicular to the rods (radial clearances) plus along the rod (distance).
Run: python3 ir_line_of_sight_check.py  -> ir_los_table.md, ir_los_distance.png, ir_los_layout.png
"""
import math, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch

IN = 25.4
# ---------------- inputs (source in comment; ASSUMPTION = not measured on our table) ----------------
W_OUT = 26.875 * IN + 2 * 1.592 * IN   # 763.4: T-3000 field width + 2 walls (foosball.com caliper thread) ASSUMPTION
PITCH = 5.875 * IN                     # 149.2 rod pitch, T-3000 published; ASSUMPTION for our table
ROD_LEN = {"gk": 41.5 * IN, "def": 48.375 * IN, "mid": 38.875 * IN, "fwd": 43.375 * IN}  # Tornado rod kit lengths
STROKE = {"gk": 220.0, "def": 370.0, "mid": 160.0, "fwd": 240.0}  # sim table_spec.py slide limits x2  ASSUMPTION
T_MIN = 20.0                           # tail stick-out at full pull (dome cap photo)  ASSUMPTION
# robot-side wall, left to right (sim rod_layout order; robot = home team)
LAYOUT = [("gk", "P"), ("def", "P"), ("fwd", "H"), ("mid", "P"), ("mid", "H"), ("fwd", "P"), ("def", "H"), ("gk", "H")]
# sensor (Sharp datasheet + GP2Y0A_GP2Y0D application note, 'detectable area' figure)
D_MIN_OK, D_MAX_OK = 100.0, 800.0
D_MIN_DESIGN = 110.0                   # keep >= 1 cm clear of the non-monotonic zone
def footprint_r(z):                    # radius around the lens axis that affects the reading, mm
    return min(27.0, 3.0 + 0.12 * z)   # app note: about +/-1.5 cm at 10 cm, +/-2.7 cm at 20-80 cm
BASE_HALF = 0.0                        # footprint centred on the EMITTER axis (the spot is the emitter's light);
                                       # rev 1 widened it +/-10 mm along the baseline as extra caution - dropped in rev 2
MARGIN = 3.0                           # footprint vs coupler/tube edge
TARGET_MARGIN = 5.0                    # footprint vs target edge: mount tolerance +/-3 + rod runout/sag ~2
LENS_FROM_MOUNT = 32.5                 # gp2y0a21_ir_sensor_mount: lens face height above the mounting surface
# parts
P_DISC_R, P_TUBE_R, COUPLER_R, MOTOR_R = 85.0, 23.0, 23.0, 46.0
P_DISC_BEYOND_ROD_END = 100.0          # spacer: disc face is 100 mm outboard of the rod end (10 coupler floor + 90 tube)
P_RB = 53.0                            # powered emitter-axis offset (below the rod)
H_HUB_R, ROD_R = 15.0, 15.875 / 2      # extension clamp hub (largest thing between the wall sensor and the disc)
H_RB = H_HUB_R + 27.0 + 3.0            # 45: human emitter-axis offset from the rod axis
H_CAP_R = H_RB + 27.0 + 5.0            # 77: disc dia 154
H_EXT = 132.0                          # extension: target face is 132 mm past the rod end
COUPLER_TO_WALL_MIN = 50.0             # PR #15 hub is 50 mm long over the rod: rod end must be >= 50 mm out

def sharp_v(d_mm):                     # common power-law fit of the datasheet curve, for resolution only
    return 27.86 * (d_mm / 10.0) ** -1.15

rows, problems = [], []
for i, (role, kind) in enumerate(LAYOUT):
    L, s = ROD_LEN[role], STROKE[role]
    outside = L - W_OUT
    if kind == "P":
        rod_end_in = max(COUPLER_TO_WALL_MIN, outside - T_MIN - s)
        d_min = rod_end_in + P_DISC_BEYOND_ROD_END - LENS_FROM_MOUNT
        d_max = d_min + s
        f = footprint_r(d_max)
        inner = P_RB - f - max(P_TUBE_R, COUPLER_R)           # footprint vs coupler/tube (worst: full range)
        outer = P_DISC_R - (math.hypot(BASE_HALF, P_RB) + f)  # footprint stays on the disc
        target = "spacer disc dia 170"
    else:
        d_min = T_MIN + H_EXT - LENS_FROM_MOUNT                # tail end at full pull + extension - lens standoff
        d_max = d_min + s
        f = footprint_r(d_max)
        inner = H_RB - f - H_HUB_R                            # footprint vs clamp hub (worst: full range)
        outer = H_CAP_R - (math.hypot(BASE_HALF, H_RB) + f)
        target = "tail extension disc dia 154"
    res = (sharp_v(d_max - 1) - sharp_v(d_max + 1)) / 2 * 1000  # mV per mm at the far end
    ok = d_min >= D_MIN_DESIGN and d_max <= D_MAX_OK and outer >= TARGET_MARGIN - 1e-9 and (math.isnan(inner) or inner >= MARGIN)
    rows.append(dict(pos=i, x=(i - 3.5) * PITCH, role=role, kind=kind, target=target, stroke=s, d_min=d_min,
                     d_max=d_max, foot=f, inner=inner, outer=outer, mv_per_mm=res, ok=ok))

# neighbour clearances on the robot side (perpendicular plane, any axial position)
def env_r(r):   # largest radius a rod's robot-side hardware sweeps (rotating) or occupies
    return P_DISC_R if r["kind"] == "P" else H_CAP_R
neigh = []
for a, b in zip(rows, rows[1:]):
    gap = PITCH - env_r(a) - env_r(b)
    neigh.append(dict(pair=f"{a['role']}{a['kind']}-{b['role']}{b['kind']}", gap=gap, ok=gap >= 5))
    if gap < 5:
        problems.append(f"{a['role']}({a['kind']}) and {b['role']}({b['kind']}) targets overlap by {-gap:.0f} mm")
# beams vs neighbours: powered beam stadium (+/-37 lateral, 54 below); tail beam on axis (+/-37)
for r in rows:
    lat = BASE_HALF + r["foot"]
    for n in rows:
        if n is r: continue
        dx = abs(n["x"] - r["x"])
        if dx - lat - env_r(n) < MARGIN and abs(dx) < 200:
            problems.append(f"beam of {r['role']}{r['kind']} grazes neighbour {n['role']}{n['kind']}")

for r in rows:
    r["inner_s"] = "-" if math.isnan(r["inner"]) else f"{r['inner']:.0f}"
hdr = "| Pos | Rod | Side | Target | Stroke | D min | D max | Footprint r | Clear of coupler / hub | Margin on target | mV/mm @ far end | Verdict |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n"
md = hdr + "".join(
    f"| {r['pos']+1} | {r['role']} | {'powered' if r['kind']=='P' else 'human (tail ext.)'} | {r['target']} | {r['stroke']:.0f} | "
    f"{r['d_min']:.0f} | {r['d_max']:.0f} | {r['foot']:.0f} | {r['inner_s']} | "
    f"{r['outer']:.0f} | {r['mv_per_mm']:.1f} | {'PASS' if r['ok'] else 'FAIL'} |\n" for r in rows)
md += "\n| Neighbours (149.2 mm apart) | Radial gap between swept targets (mm) | OK |\n|---|---|---|\n" + "".join(
    f"| {n['pair']} | {n['gap']:.0f} | {'yes' if n['ok'] else 'NO'} |\n" for n in neigh)
open("ir_los_table.md", "w").write(md)
json.dump({"rows": rows, "neighbours": neigh, "problems": problems}, open("ir_los_result.json", "w"), indent=1, default=str)
print(md); print("PROBLEMS", problems)

# ---- plot 1: distance vs rod travel
fig, ax = plt.subplots(figsize=(9, 4.6))
for r in rows:
    ls = "-" if r["kind"] == "P" else "--"
    ax.plot([0, r["stroke"]], [r["d_min"], r["d_max"]], ls, lw=2.2,
            label=f"{r['role']} ({'powered' if r['kind']=='P' else 'human, tail'})")
ax.axhspan(0, D_MIN_OK, color="tab:red", alpha=.15); ax.axhspan(D_MAX_OK, 900, color="tab:red", alpha=.15)
ax.axhline(D_MIN_DESIGN, color="tab:red", lw=1, ls=":")
ax.text(5, 45, "< 10 cm: sensor output folds back (non-monotonic)", fontsize=8, color="darkred")
ax.text(5, 830, "> 80 cm: out of range", fontsize=8, color="darkred")
ax.set_xlabel("rod travel from its closest-to-sensor end (mm)"); ax.set_ylabel("lens -> target distance (mm)")
ax.set_ylim(0, 900); ax.set_title("GP2Y0A21 range check, all 8 rods (robot side)")
ax.legend(fontsize=7, ncol=2, loc="upper right", bbox_to_anchor=(1, .93)); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig("ir_los_distance.png", dpi=140)

# ---- plot 2: robot-side wall layout, looking at the wall from outside (targets swept, beams footprints)
fig, ax = plt.subplots(figsize=(12, 3.8))
for r in rows:
    x = r["x"]
    col = "tab:blue" if r["kind"] == "P" else "tab:green"
    ax.add_patch(Circle((x, 0), env_r(r), fill=False, ec=col, lw=1.8))
    ax.add_patch(Circle((x, 0), ROD_R, color="k"))
    if r["kind"] == "P":
        ax.add_patch(Circle((x, 0), MOTOR_R, fill=False, ec="0.4", ls="--"))
        ax.add_patch(Circle((x, 0), COUPLER_R, fill=False, ec="0.6", ls=":"))
        cx, cy = x, -P_RB
        ax.add_patch(Rectangle((x - 40 + 10.25, -P_RB - 13), 80, 26, fill=False, ec="0.3"))
    else:
        cx, cy = x, -H_RB
        ax.add_patch(Rectangle((x - 40 + 10.25, -H_RB - 13), 80, 26, fill=False, ec="0.3", ls="-."))
    f = r["foot"]
    ax.add_patch(Circle((cx, cy), f, fc="tab:red", alpha=.25, ec="tab:red"))
    ax.text(x, 100, f"{r['role']}\n{'powered' if r['kind']=='P' else 'human tail'}", ha="center", fontsize=8)
ax.set_aspect("equal"); ax.set_xlim(-650, 650); ax.set_ylim(-110, 125)
ax.set_title("Robot-side wall, seen from outside. Blue: powered target disc (R85). Green: tail-extension disc (R77). "
             "Red: worst-case beam footprint. Grey: motor / coupler / sensor plates", fontsize=8)
ax.set_xlabel("mm along the table"); plt.tight_layout(); plt.savefig("ir_los_layout.png", dpi=140)
