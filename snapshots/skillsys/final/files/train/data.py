"""Loads the dataset written by `cargo run -- gen` into padded tensors."""

import json
import math
from dataclasses import dataclass

import numpy as np
import torch

EFFECTS = ["Resist", "Amplify", "CostDown", "Trigger"]
N_TIERS = 3
IGNORE = -100  # target value the losses skip
FEATS_PER_SLOT = 4  # log count, count / 100, log rate, counted this event; must match src/learned.rs
HALF_LIFE = 200.0  # ticks; must match `HALF_LIFE` in src/rules.rs


@dataclass
class Vocab:
    verbs: list[str]
    tags: list[str]
    ctx: list[str]

    @classmethod
    def build(cls, bots):
        events = [e for bot in bots for e in bot["events"]]
        return cls(
            verbs=sorted({e["verb"] for e in events}),
            tags=sorted({t for e in events for t in e["tags"]}),
            ctx=sorted({c for e in events for c in e["ctx"]}),
        )


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def counter_table(events, verb, tag, ctx_ids, cap=None):
    """Every counter the character has (a (verb, tag, context) column), and its count and decayed
    rate after each event. Context 0 means "any context"; 1 + i is the i-th context tag.

    `cap` is the encounter cap the Rust side counted with (`start_verbs`, `end_verbs`, `max`): within one
    encounter a counter counts at most `max` events."""
    columns = {}  # (verb, tag, ctx) -> column
    touched = []  # per event, the columns it updates
    for i, e in enumerate(events):
        keys = [(int(verb[i]), int(tag[i]), 0)] + [(int(verb[i]), int(tag[i]), 1 + ctx_ids[c]) for c in e["ctx"]]
        touched.append([columns.setdefault(k, len(columns)) for k in keys])
    n, k = len(events), len(columns)
    count, rate, last = np.zeros(k), np.zeros(k), np.zeros(k)
    in_encounter = np.zeros(k)
    cnt_out, rate_out = np.zeros((n, k), np.float32), np.zeros((n, k), np.float32)
    for i, e in enumerate(events):
        t = e["t"]
        if cap and e["verb"] in cap["start_verbs"]:
            in_encounter[:] = 0
        for c in touched[i]:
            if cap and in_encounter[c] >= cap["max"]:
                continue
            in_encounter[c] += 1
            rate[c] = rate[c] * 0.5 ** ((t - last[c]) / HALF_LIFE) + 1.0
            count[c] += 1
            last[c] = t
        if cap and e["verb"] in cap["end_verbs"]:
            in_encounter[:] = 0
        cnt_out[i] = count
        rate_out[i] = rate * 0.5 ** ((t - last) / HALF_LIFE)
    key_verb, key_tag, key_ctx = (torch.tensor([key[j] for key in columns]) for j in range(3))
    return key_verb, key_tag, key_ctx, torch.from_numpy(cnt_out), torch.from_numpy(rate_out)


def encode(bot, vocab):
    """One bot as tensors: inputs per event, plus the labels the rule System produced."""
    verb_ids = {v: i for i, v in enumerate(vocab.verbs)}
    tag_ids = {t: i for i, t in enumerate(vocab.tags)}
    ctx_ids = {c: i for i, c in enumerate(vocab.ctx)}
    events = bot["events"]
    n = len(events)

    verb = torch.tensor([verb_ids[e["verb"]] for e in events])
    tag = torch.tensor([tag_ids[e["tags"][0]] for e in events])  # the game emits one tag per event
    ctx = torch.zeros(n, len(vocab.ctx))
    for i, e in enumerate(events):
        for c in e["ctx"]:
            ctx[i, ctx_ids[c]] = 1.0
    mag = torch.tensor([e["mag"] for e in events]).unsqueeze(-1) / 25.0

    # Counter features per event: log count, count / 100, log rate and whether the event counted, for the (verb, tag) counter
    # and again for each context it was seen in (zeros for contexts the event did not carry).
    feat = torch.zeros(n, FEATS_PER_SLOT * (1 + len(vocab.ctx)))
    for i, f in enumerate(bot["features"]):
        slots = [(0, f["any"])] + [(1 + ctx_ids[c], v) for c, v in f["ctx"].items()]
        for s, (count, rate, counted) in slots:
            feat[i, FEATS_PER_SLOT * s : FEATS_PER_SLOT * (s + 1)] = torch.tensor(
                [math.log1p(count), count / 100, math.log1p(rate), counted]
            )

    key_verb, key_tag, key_ctx, cnt, rate = counter_table(events, verb, tag, ctx_ids, bot.get("encounter"))

    # Several skills can be earned by one event, so effect and tier are per-effect targets.
    grant = torch.zeros(n)
    effect = torch.zeros(n, len(EFFECTS))
    tier = torch.full((n, len(EFFECTS)), IGNORE)
    subject = torch.full((n,), IGNORE)
    for g in bot["grants"]:
        i, skill = g["event"], g["skill"]
        k = EFFECTS.index(skill["effect"])
        grant[i] = 1.0
        effect[i, k] = 1.0
        tier[i, k] = skill["tier"] - 1
        subject[i] = tag[i]  # the rules always grant on the event's own tag
    return {
        "verb": verb,
        "tag": tag,
        "ctx": ctx,
        "mag": mag,
        "feat": feat,
        "key_verb": key_verb,
        "key_tag": key_tag,
        "key_ctx": key_ctx,
        "cnt": cnt,
        "rate": rate,
        "grant": grant,
        "effect": effect,
        "tier": tier,
        "subject": subject,
    }


def collate(items):
    """Pads every field of a list of encoded bots to the largest shape. `mask` marks real events,
    `key_mask` real counter columns."""
    pad_values = {"tier": IGNORE, "subject": IGNORE}
    batch = {}
    for key in items[0]:
        shape = [max(x[key].shape[d] for x in items) for d in range(items[0][key].dim())]
        padded = []
        for x in items:
            out = torch.full(shape, pad_values.get(key, 0), dtype=x[key].dtype)
            out[tuple(slice(0, s) for s in x[key].shape)] = x[key]
            padded.append(out)
        batch[key] = torch.stack(padded)
    n, k = batch["verb"].shape[1], batch["key_verb"].shape[1]
    batch["mask"] = torch.stack([torch.arange(n) < len(x["verb"]) for x in items])
    batch["key_mask"] = torch.stack([torch.arange(k) < len(x["key_verb"]) for x in items])
    return batch
