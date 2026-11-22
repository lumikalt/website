"""Loads the dataset written by `cargo run -- gen` into padded tensors."""

import json
from dataclasses import dataclass

import torch

EFFECTS = ["Resist", "Amplify", "CostDown", "Trigger"]
N_TIERS = 3
IGNORE = -100  # target value the losses skip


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
        "grant": grant,
        "effect": effect,
        "tier": tier,
        "subject": subject,
    }


def collate(items):
    """Pads a list of encoded bots to the longest one. `mask` marks real events."""
    n = max(len(x["verb"]) for x in items)
    pad_values = {"tier": IGNORE, "subject": IGNORE}
    batch = {}
    for key in items[0]:
        padded = []
        for x in items:
            t = x[key]
            fill = pad_values.get(key, 0)
            out = torch.full((n, *t.shape[1:]), fill, dtype=t.dtype)
            out[: len(t)] = t
            padded.append(out)
        batch[key] = torch.stack(padded)
    batch["mask"] = torch.stack([torch.arange(n) < len(x["verb"]) for x in items])
    return batch
