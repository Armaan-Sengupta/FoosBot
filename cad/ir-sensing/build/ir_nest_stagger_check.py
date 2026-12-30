"""Can the IR target discs 'nest' by staggering them axially (Armaan, Discord Nov 25)?
Rods move independently, so two radially-overlapping discs never touch only if the axial bands they sweep
(distance from their wall sensors, d_min .. d_min + stroke) are disjoint. The overlap graph on the robot side
is a chain (every adjacent pair overlaps with the app-note 27 mm spot), so solve it exactly by DP along the chain.
Inputs match ir_line_of_sight_check.py (rev 3). Run: python3 ir_nest_stagger_check.py"""
import math, itertools
PITCH = 149.2
CHAIN = [("gkP", 220, 118.0, 85), ("defP", 370, 143.0, 85), ("fwdH", 240, 119.5, 77), ("midP", 160, 118.0, 85),
         ("midH", 160, 119.5, 77), ("fwdP", 240, 146.0, 85), ("defH", 370, 119.5, 77), ("gkH", 220, 119.5, 77)]
GAP = 10.0            # axial clearance between bands (disc 2.5 thick + clamp/print tolerance)
STEP = 1.0
D_MAX = 800.0         # sensor spec limit
def sharp_v(d): return 27.86 * (d / 10.0) ** -1.15
def mv_per_mm(d): return (sharp_v(d - 1) - sharp_v(d + 1)) / 2 * 1000

# optical: does a neighbour's disc ever enter this rod's beam? beam centre is RB below its own rod.
for rb, name in ((53.0, "powered beam"), (45.0, "human beam")):
    dist = math.hypot(PITCH, rb)
    print(f"{name}: neighbour axis to beam centre {dist:.0f} mm vs neighbour disc R85 + spot 27 = 112 -> "
          f"{'clear' if dist > 112 else 'INTRUDES'} by {dist-112:.0f} mm")

# DP: minimise the farthest reading. state = start of current band (grid), value = best max end so far
grid = [x * STEP for x in range(int(100 / STEP), int(D_MAX / STEP) + 1)]
def overlap(a, sa, b, sb): return not (a + sa + GAP <= b or b + sb + GAP <= a)
best = {}
n0, s0, m0, r0 = CHAIN[0]
for a in grid:
    if a >= m0 and a + s0 <= D_MAX: best[a] = (a + s0, [a])
for (n, s, m, r), (pn, ps, pm, pr) in zip(CHAIN[1:], CHAIN[:-1]):
    nb = {}
    for a in grid:
        if a < m or a + s > D_MAX: continue
        cand = None
        for pa, (mx, path) in best.items():
            if r + pr > PITCH and overlap(pa, ps, a, s): continue
            v = max(mx, a + s)
            if cand is None or v < cand[0]: cand = (v, path + [a])
        if cand: nb[a] = cand
    best = nb
mx, path = min(best.values(), key=lambda t: (t[0], sum(t[1])))
print(f"\nbest stagger: farthest reading {mx:.0f} mm (sensor limit {D_MAX:.0f})")
print("| Rod | Stroke | Band now (mm) | Staggered band (mm) | Extra extension (mm) | mV/mm at far end |")
print("|---|---|---|---|---|---|")
for (n, s, m, r), a in zip(CHAIN, path):
    print(f"| {n} | {s} | {m:.0f}-{m+s:.0f} | {a:.0f}-{a+s:.0f} | {a-m:.0f} | {mv_per_mm(a+s):.2f} |")
