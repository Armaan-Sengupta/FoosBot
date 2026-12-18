"""Line-of-sight / range check for the FoosBot IR rod-position sensors (Sharp GP2Y0A21YK0F, 10-80 cm), rev 4.

All 8 sensors are screwed flat to the ROBOT-side cabinet wall by their own Ø3.2 tabs (no printed mount), beam
parallel to the rod:
  * powered rods (4): read the table-facing face of the non-rotating vertical beam coupler (rod -> belt carriage,
    Nov 24 whiteboard sketch). No CAD exists for it yet, so its size/position is an ASSUMPTION and this script
    outputs what it has to provide. Beam axis 38 mm below the rod (rod R8 + spot 27 + 3).
  * non-powered rods (4): rod_tail_ir_target_extension, slim bonded Ø20 sleeve on the rod tail, Ø144 disc
    132 mm past the rod end; beam 40 mm below the rod.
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
LENS_FROM_MOUNT = 13.5                 # datasheet: tab back face -> lens top = 13.5 (sensor flat on the wall)
# powered: vertical beam coupler strip (ASSUMPTION - not designed yet)
P_RB = ROD_R_ = 15.875 / 2 + 27.0 + 3.0   # 38: beam below the rod axis (clears the rod itself)
P_STRIP_D_MIN = 110.0                  # design choice: closest strip position 110 mm from the lens (123.5 from the wall)
P_STRIP_HALF = 27.0 + 5.0              # flat patch needed on the strip: +/-32 mm around the beam -> 64 x 64
P_HW_R, MOTOR_R = 35.0, 46.0           # powered robot-side envelope near the neighbour: 70 wide strip / motor R46 (PR #15)
# human: tail extension
H_HUB_R, ROD_R = 10.0, 15.875 / 2      # slim bonded sleeve Ø20
H_RB = H_HUB_R + 27.0 + 3.0            # 40
H_CAP_R = H_RB + 27.0 + 5.0            # 72: disc dia 144
H_EXT = 132.0                          # target face is 132 mm past the rod end

def sharp_v(d_mm):                     # common power-law fit of the datasheet curve, for resolution only
    return 27.86 * (d_mm / 10.0) ** -1.15

rows, problems = [], []
for i, (role, kind) in enumerate(LAYOUT):
    s = STROKE[role]
    if kind == "P":
        d_min = P_STRIP_D_MIN
        d_max = d_min + s
        f = footprint_r(d_max)
        inner = P_RB - f - ROD_R                              # footprint vs the rod passing through the strip
        outer = P_STRIP_HALF - f                              # needs a 64 x 64 flat patch (by construction)
        target = "vertical coupler strip, 64x64 patch (ASSUMED)"
    else:
        d_min = T_MIN + H_EXT - LENS_FROM_MOUNT
        d_max = d_min + s
        f = footprint_r(d_max)
        inner = H_RB - f - H_HUB_R
        outer = H_CAP_R - (H_RB + f)
        target = "tail extension disc dia 144"
    res = (sharp_v(d_max - 1) - sharp_v(d_max + 1)) / 2 * 1000
    ok = d_min >= D_MIN_DESIGN and d_max <= D_MAX_OK and outer >= TARGET_MARGIN - 1e-9 and inner >= MARGIN - 1e-9
    rows.append(dict(pos=i, x=(i - 3.5) * PITCH, role=role, kind=kind, target=target, stroke=s, d_min=d_min,
                     d_max=d_max, foot=f, inner=inner, outer=outer, mv_per_mm=res, ok=ok))

def env_r(r):   # radius of a rod's robot-side hardware toward its neighbour
    return MOTOR_R if r["kind"] == "P" else H_CAP_R
neigh = []
for a_, b_ in zip(rows, rows[1:]):
    gap = PITCH - env_r(a_) - env_r(b_)
    neigh.append(dict(pair=f"{a_['role']}{a_['kind']}-{b_['role']}{b_['kind']}", gap=gap, ok=gap >= 5 - 1e-9))
    if gap < 5 - 1e-9:
        problems.append(f"{a_['pair'] if 'pair' in a_ else a_['role']} / {b_['role']} overlap {-gap:.0f}")
# beams vs neighbour hardware: beam centre (dx, -RB) from the neighbour axis, footprint f
for r in rows:
    rb = P_RB if r["kind"] == "P" else H_RB
    for n in rows:
        if abs(n["pos"] - r["pos"]) != 1: continue
        dist = math.hypot(PITCH, rb) - r["foot"] - env_r(n)
        if dist < MARGIN:
            problems.append(f"beam of {r['role']}{r['kind']} grazes {n['role']}{n['kind']} ({dist:.0f} mm)")
        r.setdefault("beam_clear", []).append(round(dist))

for r in rows:
    r["inner_s"] = f"{r['inner']:.0f}"
hdr = "| Pos | Rod | Side | Target | Stroke | D min | D max | Footprint r | Clear of rod / sleeve | Margin on target | mV/mm @ far end | Verdict |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n"
md = hdr + "".join(
    f"| {r['pos']+1} | {r['role']} | {'powered' if r['kind']=='P' else 'human'} | {r['target']} | {r['stroke']:.0f} | "
    f"{r['d_min']:.0f} | {r['d_max']:.0f} | {r['foot']:.0f} | {r['inner_s']} | "
    f"{r['outer']:.0f} | {r['mv_per_mm']:.1f} | {'PASS' if r['ok'] else 'FAIL'} |\n" for r in rows)
md += "\n| Neighbours (149.2 mm apart) | Gap between robot-side envelopes, mm (human disc R72, powered motor R46) | OK |\n|---|---|---|\n" + "".join(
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

# ---- plot 2: robot-side wall layout, looking at the wall from outside
fig, ax = plt.subplots(figsize=(12, 3.8))
for r in rows:
    x = r["x"]; f = r["foot"]
    ax.add_patch(Circle((x, 0), ROD_R, color="k"))
    if r["kind"] == "P":
        ax.add_patch(Circle((x, 0), MOTOR_R, fill=False, ec="0.4", ls="--"))
        ax.add_patch(Rectangle((x - P_HW_R, -P_RB - P_STRIP_HALF), 2 * P_HW_R, 115, fill=False, ec="tab:blue", lw=1.6))
        cy = -P_RB
    else:
        ax.add_patch(Circle((x, 0), H_CAP_R, fill=False, ec="tab:green", lw=1.8))
        ax.add_patch(Circle((x, 0), H_HUB_R, fill=False, ec="0.5", ls=":"))
        cy = -H_RB
    ax.add_patch(Rectangle((x + 10.25 - 14.75, cy - 6.5), 29.5, 13, fill=False, ec="0.3"))   # sensor body, emitter on the rod centreline
    for hx in (x + 10.25 - 18.5, x + 10.25 + 18.5): ax.add_patch(Circle((hx, cy), 1.6, color="0.3"))
    ax.add_patch(Circle((x, cy), f, fc="tab:red", alpha=.25, ec="tab:red"))
    ax.text(x, 100, f"{r['role']}\n{'powered' if r['kind']=='P' else 'human'}", ha="center", fontsize=8)
ax.set_aspect("equal"); ax.set_xlim(-650, 650); ax.set_ylim(-110, 125)
ax.set_title("Robot-side wall from outside. Blue: vertical coupler strip (assumed 70 wide). Green: tail disc Ø144. "
             "Red: worst-case beam spot. Black: sensor body + tab holes. Grey dashed: motor R46", fontsize=8)
ax.set_xlabel("mm along the table"); plt.tight_layout(); plt.savefig("ir_los_layout.png", dpi=140)

# ---- drill spec: tab-hole centres on the wall face, relative to the rod axis (x along the table, y up)
EMIT_FROM_CENTRE = 10.25   # emitter lens centre from the body centre, along the hole line (datasheet 14.75 - 4.5)
spec = "| Rod | Emitter below rod axis | Hole 1 (emitter side) x, y | Hole 2 x, y |\n|---|---|---|---|\n"
for r in rows:
    rb = P_RB if r["kind"] == "P" else H_RB
    c = EMIT_FROM_CENTRE
    spec += f"| {r['role']}{r['kind']} | {rb:.0f} | {c - 18.5:+.2f}, {-rb:.0f} | {c + 18.5:+.2f}, {-rb:.0f} |\n"
open("ir_drill_spec.md", "w").write(spec); print(spec)
