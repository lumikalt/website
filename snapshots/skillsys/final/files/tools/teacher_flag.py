"""Pools teacher-vs-rules agreement per rule: which rules does a blind teacher keep dropping?

python tools/teacher_flag.py DIR     # DIR holds NAME.truth.json and NAME.teacher.json per bot
"""

import glob
import json
import sys
from collections import defaultdict

D = sys.argv[1]
FLAG_BELOW, MIN_SUPPORT = 0.5, 10
RESOURCES, TOOLS, ITEMS = (
    {"ore", "timber", "herb"},
    {"pickaxe", "hammer", "axe", "saw", "sickle", "gloves"},
    {"ingot", "plank", "tonic"},
)
ENEMIES, WEAPONS = {"slime", "imp", "wolf"}, {"sword", "fire_spell", "potion"}
CONTEXTS = {"volcano", "storm", "low_hp", "exhausted"}


def rule_of(game, effect, subject):
    """The rule a grant came from, named by its verb, context and effect (the labels are the rules')."""
    tag, ctx = subject[0], subject[1] if len(subject) > 1 else None
    if game == "arena":
        if effect == "Resist":
            return "damaged_by -> Resist"
        if effect == "Trigger":
            if tag == "escape":
                return "fled + low_hp -> Trigger"
            return "used + low_hp -> Trigger" if tag in WEAPONS else "damaged_by + low_hp -> Trigger"
        if effect == "CostDown":
            return "used + volcano -> CostDown" if ctx == "volcano" else "fled -> CostDown"
        if effect == "Amplify":
            return "killed -> Amplify" if tag in ENEMIES else "used -> Amplify"
    else:
        if effect == "Resist":
            return "exposed_to -> Resist"
        if effect == "Trigger":
            return "exposed_to + exhausted -> Trigger"
        if effect == "CostDown":
            if ctx == "storm":
                return "traveled + storm -> CostDown"
            return "rested -> CostDown" if tag == "camp" else "crafted -> CostDown"
        if effect == "Amplify":
            return "harvested -> Amplify" if tag in RESOURCES else "worked_with -> Amplify"
    return f"? {effect}"


hit, total = defaultdict(int), defaultdict(int)
extras = defaultdict(int)  # teacher grants no rule makes: (game, effect, subject) -> bots
bots = defaultdict(int)
for path in sorted(glob.glob(f"{D}/*.truth.json")):
    name = path.rsplit("/", 1)[1].removesuffix(".truth.json")
    try:
        teacher = json.load(open(path.replace(".truth.", ".teacher.")))
    except FileNotFoundError:
        continue
    game = "arena" if name.startswith("arena") else "expedition"
    bots[game] += 1
    key = lambda g: (g["effect"], tuple(g["subject"]))
    rules, mine = {key(g) for g in json.load(open(path))}, {key(g) for g in teacher}
    for k in rules:
        r = (game, rule_of(game, *k))
        total[r] += 1
        hit[r] += k in mine
    for k in mine - rules:
        extras[(game, k[0], "+".join(k[1]))] += 1

print(f"bots: {dict(bots)}\n")
print(f"{'game':<11}{'rule':<34}{'teacher also grants':>20}")
flagged = []
for r in sorted(total, key=lambda r: hit[r] / total[r]):
    share = hit[r] / total[r]
    mark = ""
    if share < FLAG_BELOW and total[r] >= MIN_SUPPORT:
        mark = "  <- FLAG"
        flagged.append(r)
    print(f"{r[0]:<11}{r[1]:<34}{hit[r]:>6}/{total[r]:<4} = {share:.0%}{mark}")
print("\nteacher-only grants (no rule makes them), most common first:")
for (game, effect, subject), n in sorted(extras.items(), key=lambda x: -x[1])[:12]:
    print(f"  {game:<11}{effect:<9}{subject:<20} on {n} of {bots[game]} bots")
print("\nflagged:", [f"{g}: {r}" for g, r in flagged] or "none")
