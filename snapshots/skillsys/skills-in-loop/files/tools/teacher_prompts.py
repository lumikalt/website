import json, sys
from collections import Counter

S = sys.argv[1]  # output directory
STEP, LIMIT = 50, 1000
cases = [
    ("arena_a", "dataset", 0),
    ("arena_b", "dataset", 1),
    ("exp_a", "dataset_expedition", 0),
    ("exp_b", "dataset_expedition", 1),
]
if len(sys.argv) > 3:  # python teacher_prompts.py DIR LO HI: held-out bots LO..HI-1 of each game
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    cases = [
        (f"{p}_{i}", d, i) for i in range(lo, hi) for p, d in (("arena", "dataset"), ("exp", "dataset_expedition"))
    ]
for name, d, i in cases:
    bot = [json.loads(l) for l in open(f"logs/{d}/test.jsonl")][i]
    ev = bot["events"][:LIMIT]
    counts = Counter()
    lines = [
        f"Bot {name}. Its event log, summarized as cumulative counters at checkpoints every {STEP} events.",
        "A counter is (verb, tag) or (verb, tag, context): how many times that has happened so far.",
        "",
    ]
    for n, e in enumerate(ev, 1):
        k = (e["verb"], e["tags"][0])
        counts[k] += 1
        for c in e["ctx"]:
            counts[k + (c,)] += 1
        if n % STEP == 0:
            rows = sorted(((v, c) for c, v in counts.items() if v >= 3), reverse=True)
            lines.append(f"## checkpoint {n // STEP} (events so far: {n}, game tick {e['t']})")
            lines += [f"  {'/'.join(c)}: {v}" for v, c in rows]
            lines.append("")
    open(f"{S}/{name}.txt", "w").write("\n".join(lines))
    truth = [
        {
            "checkpoint": (g["event"] // STEP) + 1,
            "effect": g["skill"]["effect"],
            "subject": g["skill"]["subject"],
            "tier": g["skill"]["tier"],
        }
        for g in bot["grants"]
        if g["event"] < LIMIT
    ]
    json.dump(truth, open(f"{S}/{name}.truth.json", "w"))
    print(name, len(ev), "events", len(truth), "rule grants")
