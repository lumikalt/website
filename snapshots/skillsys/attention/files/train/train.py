"""Trains SkillNet to imitate the rule System, then scores it on held-out bots.

    python train/train.py [epochs] [--no-counters] [--attn]

Stage 1 is `--no-counters`; stage 2 (the default) adds counter features; `--attn` adds stage 3.
"""

import sys
from collections import defaultdict

import torch
import torch.nn.functional as F

from data import IGNORE, N_TIERS, Vocab, collate, encode, load
from model import SkillNet

GRANT_POS_WEIGHT = 10.0  # grants are ~2% of events
SLACK = 10  # events a prediction may be off by and still count


def forward(model, batch):
    feat = batch["feat"] if model.uses_counters else None
    counters = None
    if model.attn is not None:
        counters = {k: batch[k] for k in ("cnt", "rate", "key_verb", "key_tag", "key_ctx", "key_mask")}
    return model(batch["verb"], batch["tag"], batch["ctx"], batch["mag"], feat, counters)


def losses(out, batch):
    mask = batch["mask"]
    grant = F.binary_cross_entropy_with_logits(
        out["grant"][mask], batch["grant"][mask], pos_weight=torch.tensor(GRANT_POS_WEIGHT)
    )
    # Effect, tier and subject are only trained at events where a grant happened.
    at = mask & (batch["grant"] > 0)
    effect = F.binary_cross_entropy_with_logits(out["effect"][at], batch["effect"][at])
    tier = F.cross_entropy(out["tier"][at].reshape(-1, N_TIERS), batch["tier"][at].reshape(-1), ignore_index=IGNORE)
    subject = F.cross_entropy(out["subject"][at], batch["subject"][at], ignore_index=IGNORE)
    return grant, effect, tier, subject


def triples(grant, effect, tier, tag, mask, threshold=0.5):
    """Set of (event, effect, tier, tag) a model output claims for one bot."""
    found = set()
    for i in torch.nonzero(mask & (grant > 0)).flatten().tolist():
        # A grant with no effect above threshold still names its most likely effect.
        ks = torch.nonzero(effect[i] > threshold).flatten().tolist() or [int(effect[i].argmax())]
        for k in ks:
            found.add((i, k, int(tier[i, k]) + 1, int(tag[i])))
    return found


def matches(a, b, slack):
    return any(a[1:] == x[1:] and abs(a[0] - x[0]) <= slack for x in b)


@torch.no_grad()
def evaluate(model, bots, batch_size=16):
    model.eval()
    exact = defaultdict(int)  # tp/fp/fn at the exact event
    slack = defaultdict(int)  # the same with SLACK events of tolerance
    by_tier = defaultdict(lambda: [0, 0])  # tier -> [recalled, total], with slack
    for start in range(0, len(bots), batch_size):
        batch = collate(bots[start : start + batch_size])
        out, _ = forward(model, batch)
        for b in range(len(batch["verb"])):
            m = batch["mask"][b]
            pred_grant = (torch.sigmoid(out["grant"][b]) > 0.5).float()
            pred = triples(pred_grant, torch.sigmoid(out["effect"][b]), out["tier"][b].argmax(-1), batch["tag"][b], m)
            true_grant = batch["grant"][b]
            true_tier = batch["tier"][b].clamp(min=0)
            true_effect = batch["effect"][b]
            true = triples(true_grant, true_effect, true_tier, batch["tag"][b], m)
            exact["tp"] += len(pred & true)
            exact["fp"] += len(pred - true)
            exact["fn"] += len(true - pred)
            slack["tp_p"] += sum(matches(p, true, SLACK) for p in pred)
            slack["fp"] += sum(not matches(p, true, SLACK) for p in pred)
            slack["tp_r"] += sum(matches(t, pred, SLACK) for t in true)
            slack["fn"] += sum(not matches(t, pred, SLACK) for t in true)
            for t in true:
                by_tier[t[2]][0] += matches(t, pred, SLACK)
                by_tier[t[2]][1] += 1
    prec = exact["tp"] / max(exact["tp"] + exact["fp"], 1)
    rec = exact["tp"] / max(exact["tp"] + exact["fn"], 1)
    sprec = slack["tp_p"] / max(slack["tp_p"] + slack["fp"], 1)
    srec = slack["tp_r"] / max(slack["tp_r"] + slack["fn"], 1)
    print(f"  exact event:   precision {prec:.3f}  recall {rec:.3f}")
    print(f"  within {SLACK:>2} events: precision {sprec:.3f}  recall {srec:.3f}")
    for tier in range(1, N_TIERS + 1):
        hit, total = by_tier[tier]
        print(f"    tier {tier} recall (slack) {hit / max(total, 1):.3f}  ({hit}/{total})")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    epochs = int(args[0]) if args else 20
    counters = "--no-counters" not in sys.argv
    attn = "--attn" in sys.argv
    torch.manual_seed(0)
    train_raw, test_raw = load("logs/dataset/train.jsonl"), load("logs/dataset/test.jsonl")
    vocab = Vocab.build(train_raw)
    train = [encode(b, vocab) for b in train_raw]
    test = [encode(b, vocab) for b in test_raw]
    print(f"{len(train)} train bots, {len(test)} test bots; {len(vocab.tags)} tags, {len(vocab.verbs)} verbs")

    n_feat = train[0]["feat"].shape[1] if counters else 0
    model = SkillNet(len(vocab.verbs), len(vocab.tags), len(vocab.ctx), n_feat=n_feat, attn=attn)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train)).tolist()
        total = torch.zeros(4)
        for start in range(0, len(order), 16):
            batch = collate([train[i] for i in order[start : start + 16]])
            out, _ = forward(model, batch)
            parts = losses(out, batch)
            opt.zero_grad()
            sum(parts).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += torch.tensor([p.item() for p in parts])
        g, e, t, s = (total / (len(order) / 16)).tolist()
        print(f"epoch {epoch:>3}  grant {g:.3f}  effect {e:.3f}  tier {t:.3f}  subject {s:.3f}")
    print("held-out bots:")
    evaluate(model, test)
    torch.save(
        {"model": model.state_dict(), "vocab": vocab.__dict__},
        f"logs/skillnet_stage{3 if attn else 2 if counters else 1}.pt",
    )


if __name__ == "__main__":
    main()
