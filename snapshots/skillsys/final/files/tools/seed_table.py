"""Summarizes the seed repeats: mean and standard deviation of exact-event precision/recall per configuration.

python tools/seed_table.py DIR     # DIR holds NAME_s<seed>.log written by train.py
"""

import glob
import re
import statistics
import sys
from collections import defaultdict

D = sys.argv[1]
scores = defaultdict(lambda: defaultdict(list))  # (config, game) -> "p"/"r" -> values
for path in sorted(glob.glob(f"{D}/*_s*.log")):
    config = re.sub(r"_s\d+\.log$", "", path.rsplit("/", 1)[1])
    game = None
    for line in open(path):
        if m := re.match(r"held-out bots \((\w+)\)", line):
            game = "arena" if m[1] == "dataset" else "expedition"
        elif game and (m := re.search(r"exact event:\s+precision ([\d.]+)\s+recall ([\d.]+)", line)):
            scores[config, game]["p"].append(float(m[1]))
            scores[config, game]["r"].append(float(m[2]))
            game = None


def fmt(values):
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{100 * statistics.mean(values):5.1f} ± {100 * sd:4.1f}"


def order(key):
    config, game = key
    m = re.match(r"([a-z]+)(\d+)", config)
    return (m[1], int(m[2]), game) if m else (config, 0, game)


print(f"{'config':<8}{'game':<12}{'seeds':>6}  {'precision %':>14}  {'recall %':>14}")
for key in sorted(scores, key=order):
    s = scores[key]
    print(f"{key[0]:<8}{key[1]:<12}{len(s['p']):>6}  {fmt(s['p']):>14}  {fmt(s['r']):>14}")
