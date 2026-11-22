import json, sys

S = sys.argv[1]
tot = {"strict": [0, 0, 0], "loose": [0, 0, 0]}  # matched, teacher n, rules n
for name in ["arena_a", "arena_b", "exp_a", "exp_b"]:
    try:
        teacher = json.load(open(f"{S}/{name}.teacher.json"))
    except FileNotFoundError:
        print(name, "no teacher file yet")
        continue
    truth = json.load(open(f"{S}/{name}.truth.json"))
    key = lambda g, tier: (g["effect"], tuple(g["subject"])) + ((g["tier"],) if tier else ())
    row = [name]
    for mode, tier in (("strict", True), ("loose", False)):
        t = {key(g, tier): g["checkpoint"] for g in teacher}
        r = {}
        for g in truth:
            r.setdefault(key(g, tier), g["checkpoint"])
        m = set(t) & set(r)
        tot[mode][0] += len(m)
        tot[mode][1] += len(t)
        tot[mode][2] += len(r)
        row.append(f"{mode}: {len(m)}/{len(t)} teacher, {len(m)}/{len(r)} rules")
        if tier:
            d = [t[k] - r[k] for k in m]
            row.append(f"timing (teacher - rules checkpoints) mean {sum(d) / max(len(d), 1):+.1f}")
    print(" | ".join(row))
    if "-v" in sys.argv:
        t = {key(g, False) for g in teacher}
        r = {key(g, False) for g in truth}
        print("   only teacher:", sorted(t - r))
        print("   only rules:  ", sorted(r - t))
for mode, (m, t, r) in tot.items():
    print(f"TOTAL {mode}: precision {m / max(t, 1):.2f} (vs rules), recall {m / max(r, 1):.2f}")
