"""Trains SkillNet to imitate the rule System, then scores it on held-out bots.

    python train/train.py [epochs] [--no-counters] [--attn] [--anon] [--anon-ctx[=FRAC]] [--count-emb] [--hold-tag=TAG | --hold-compound=TAG]

Stage 1 is `--no-counters`; stage 2 (the default) adds counter features; `--attn` adds stage 3.
`--anon` shuffles tag ids per character each batch, so the model cannot memorize tag names.
`--count-emb` adds a learned embedding of each integer counter value, to place thresholds sharply.
`--anon-ctx` does the same for the biome contexts, which otherwise give away the damage type;
`--anon-ctx=FRAC` shuffles them for only that fraction of characters.
`--hold-tag=TAG` keeps TAG's events as input but drops them from the loss, then reports recall on TAG.
`--hold-compound=TAG` masks only TAG's damage taken at low health, the events behind its Survivor skill,
so every other skill on TAG still trains.
`--game=arena|expedition|both` picks the dataset (default arena); `both` trains one model on the union
vocabulary and scores each game's held-out bots separately.
`--seed=N` seeds the initialization and batch order (default 0).
"""

import sys
from collections import defaultdict

import torch
import torch.nn.functional as F

from data import EFFECTS, FEATS_PER_SLOT, IGNORE, N_TIERS, Vocab, collate, encode, load
from model import SkillNet

GRANT_POS_WEIGHT = 10.0  # grants are ~2% of events
SLACK = 10  # events a prediction may be off by and still count


def forward(model, batch):
    feat = batch["feat"] if model.uses_counters else None
    counters = None
    if model.attn is not None:
        counters = {k: batch[k] for k in ("cnt", "rate", "key_verb", "key_tag", "key_ctx", "key_mask")}
    return model(batch["verb"], batch["tag"], batch["ctx"], batch["mag"], feat, counters)


def anonymize(batch, n_tags):
    """Gives every character its own random relabeling of tag ids (inputs and subject targets)."""
    perm = torch.rand(len(batch["tag"]), n_tags).argsort(-1)
    batch["tag"] = perm.gather(1, batch["tag"])
    batch["key_tag"] = perm.gather(1, batch["key_tag"])
    subject = batch["subject"]
    batch["subject"] = torch.where(subject == IGNORE, subject, perm.gather(1, subject.clamp(min=0)))


def anonymize_ctx(batch, vocab, frac=1.0):
    """Gives every character its own random relabeling of the biome contexts (swamp, volcano, forest).

    In the toy game a biome identifies the damage type, so without this the model can recover a
    shuffled tag from its context. `low_hp` is not a biome and keeps its id. The relabeling is applied
    to the context input, to the per-context counter features and to the counter keys.
    """
    n_ctx, B, T = len(vocab.ctx), *batch["ctx"].shape[:2]
    biomes = [i for i, c in enumerate(vocab.ctx) if c != "low_hp"]
    perm = torch.arange(n_ctx).repeat(B, 1)
    perm[:, biomes] = torch.tensor(biomes)[torch.rand(B, len(biomes)).argsort(-1)]  # new id of each context
    perm[torch.rand(B) >= frac] = torch.arange(n_ctx)  # the rest of the characters keep their real biomes
    batch["ctx"] = torch.zeros_like(batch["ctx"]).scatter_(-1, perm[:, None, :].expand(B, T, n_ctx), batch["ctx"])
    slot = torch.cat([torch.zeros(B, 1, dtype=torch.long), 1 + perm], 1)  # slot 0 is "any context"
    feat = batch["feat"].unflatten(-1, (1 + n_ctx, FEATS_PER_SLOT))
    batch["feat"] = (
        torch.zeros_like(feat)
        .scatter_(2, slot[:, None, :, None].expand(B, T, 1 + n_ctx, FEATS_PER_SLOT), feat)
        .flatten(-2)
    )
    batch["key_ctx"] = slot.gather(1, batch["key_ctx"])


def held_mask(batch, tag_id, compound, vocab):
    """Events the loss skips: all of a tag's, or with `compound` only its damage taken at low health."""
    held = batch["tag"] == tag_id
    if compound:
        low_hp = batch["ctx"][..., vocab.ctx.index("low_hp")] > 0
        held &= (batch["verb"] == vocab.verbs.index("damaged_by")) & low_hp
    return held


def losses(out, batch):
    mask = batch["mask"] & ~batch["held"]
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
def evaluate(model, bots, vocab, hold_tag=None, batch_size=16):
    model.eval()
    exact = defaultdict(int)  # tp/fp/fn at the exact event
    slack = defaultdict(int)  # the same with SLACK events of tolerance
    by_tier = defaultdict(lambda: [0, 0])  # tier -> [recalled, total], with slack
    by_tag = defaultdict(lambda: [0, 0])  # tag name -> [recalled, total], with slack
    by_pair = defaultdict(lambda: [0, 0])  # (effect, tag name) -> [recalled, total], with slack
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
                name = vocab.tags[t[3]]
                by_tag[name][0] += matches(t, pred, SLACK)
                by_tag[name][1] += 1
                by_pair[EFFECTS[t[1]], name][0] += matches(t, pred, SLACK)
                by_pair[EFFECTS[t[1]], name][1] += 1
    prec = exact["tp"] / max(exact["tp"] + exact["fp"], 1)
    rec = exact["tp"] / max(exact["tp"] + exact["fn"], 1)
    sprec = slack["tp_p"] / max(slack["tp_p"] + slack["fp"], 1)
    srec = slack["tp_r"] / max(slack["tp_r"] + slack["fn"], 1)
    print(f"  exact event:   precision {prec:.3f}  recall {rec:.3f}")
    print(f"  within {SLACK:>2} events: precision {sprec:.3f}  recall {srec:.3f}")
    for tier in range(1, N_TIERS + 1):
        hit, total = by_tier[tier]
        print(f"    tier {tier} recall (slack) {hit / max(total, 1):.3f}  ({hit}/{total})")
    for name, (hit, total) in sorted(by_tag.items()):
        mark = "  <- held out" if name == hold_tag else ""
        print(f"    tag {name:<10} recall (slack) {hit / max(total, 1):.3f}  ({hit}/{total}){mark}")
    for effect in EFFECTS:
        hit, total = by_pair[effect, hold_tag] if hold_tag else (0, 0)
        if total:
            print(f"    {effect} on {hold_tag}: recall (slack) {hit / total:.3f}  ({hit}/{total})")


def ssl(model, batch, heads):
    """Label-free loss: from the state after each event, predict the next event's verb and tag."""
    out, _ = forward(model, batch)
    h = out["hidden"][:, :-1]
    mask = batch["mask"][:, 1:]
    verb = F.cross_entropy(heads["verb"](h)[mask], batch["verb"][:, 1:][mask])
    tag = F.cross_entropy((heads["tag"](h) @ model.tag.weight.T)[mask], batch["tag"][:, 1:][mask])
    return verb, tag


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    epochs = int(args[0]) if args else 20
    counters = "--no-counters" not in sys.argv
    attn = "--attn" in sys.argv
    anon = "--anon" in sys.argv
    anon_ctx = next(  # fraction of characters whose biome ids are shuffled
        (float(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--anon-ctx=")),
        1.0 if "--anon-ctx" in sys.argv else 0.0,
    )
    count_emb = "--count-emb" in sys.argv
    flag = lambda name: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), None)
    compound = flag("hold-compound") is not None
    hold_tag = flag("hold-tag") or flag("hold-compound")
    torch.manual_seed(int(flag("seed") or 0))
    game = flag("game") or "arena"
    dirs = {"arena": ["dataset"], "expedition": ["dataset_expedition"], "both": ["dataset", "dataset_expedition"]}[game]
    train_raw = [b for d in dirs for b in load(f"logs/{d}/train.jsonl")]
    # --vocab=both builds the union vocabulary even when training on one game, so a model can be
    # pretrained on one game and fine-tuned on the other.
    vocab_raw = (
        train_raw
        if flag("vocab") != "both"
        else [b for d in ("dataset", "dataset_expedition") for b in load(f"logs/{d}/train.jsonl")]
    )
    vocab = Vocab.build(vocab_raw)
    fine_tune_set = train_raw[: int(flag("train-bots") or len(train_raw))]
    if flag("mix-arena"):  # replay: some bots of the first game alongside the new one
        fine_tune_set += load("logs/dataset/train.jsonl")[: int(flag("mix-arena"))]
    train = [encode(b, vocab) for b in fine_tune_set]
    tests = {
        d: [encode(b, vocab) for b in load(f"logs/{d}/test.jsonl")]
        for d in (dirs if "--eval-both" not in sys.argv else ["dataset", "dataset_expedition"])
    }
    hold_id = vocab.tags.index(hold_tag) if hold_tag else -1
    print(
        f"{len(train)} train bots, {sum(map(len, tests.values()))} test bots; {len(vocab.tags)} tags, {len(vocab.verbs)} verbs"
    )

    n_feat = train[0]["feat"].shape[1] if counters else 0
    model = SkillNet(len(vocab.verbs), len(vocab.tags), len(vocab.ctx), n_feat=n_feat, attn=attn, count_emb=count_emb)
    if flag("init"):
        model.load_state_dict(torch.load(flag("init"))["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(flag("lr") or 3e-3))
    # --freeze=K: the first K epochs train only the input side (verb, ctx, counter features), then everything
    # trains at --lr2 (default unchanged).
    freeze = int(flag("freeze") or 0)
    inputs = ("verb", "ctx", "feat", "count")
    for name, p in model.named_parameters():
        p.requires_grad = freeze == 0 or name.split(".")[0] in inputs
    heads = torch.nn.ModuleDict({"verb": torch.nn.Linear(64, len(vocab.verbs)), "tag": torch.nn.Linear(64, 64)})
    if "--ssl" in sys.argv:  # pretrain on next-event prediction, no rule labels; skips the evaluation
        opt = torch.optim.AdamW([*model.parameters(), *heads.parameters()], lr=3e-3)
        for epoch in range(1, epochs + 1):
            model.train()
            order = torch.randperm(len(train)).tolist()
            total = torch.zeros(2)
            for start in range(0, len(order), 16):
                batch = collate([train[i] for i in order[start : start + 16]])
                if anon:
                    anonymize(batch, len(vocab.tags))
                parts = ssl(model, batch, heads)
                opt.zero_grad()
                sum(parts).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += torch.tensor([p.item() for p in parts])
            v, t = (total / (len(order) / 16)).tolist()
            print(f"epoch {epoch:>3}  next verb {v:.3f}  next tag {t:.3f}", flush=True)
        torch.save(
            {"model": model.state_dict(), "vocab": vocab.__dict__},
            f"logs/skillnet_stage2_anon_count_{flag('tag') or 'ssl'}.pt",
        )
        return
    for epoch in range(1, epochs + 1):
        if freeze and epoch == freeze + 1:
            for p in model.parameters():
                p.requires_grad = True
            for group in opt.param_groups:
                group["lr"] = float(flag("lr2") or 1e-3)
        model.train()
        order = torch.randperm(len(train)).tolist()
        total = torch.zeros(4)
        for start in range(0, len(order), 16):
            batch = collate([train[i] for i in order[start : start + 16]])
            batch["held"] = held_mask(batch, hold_id, compound, vocab)  # before anonymizing
            if anon:
                anonymize(batch, len(vocab.tags))
            if anon_ctx:
                anonymize_ctx(batch, vocab, anon_ctx)
            out, _ = forward(model, batch)
            parts = losses(out, batch)
            opt.zero_grad()
            sum(parts).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += torch.tensor([p.item() for p in parts])
        g, e, t, s = (total / (len(order) / 16)).tolist()
        print(f"epoch {epoch:>3}  grant {g:.3f}  effect {e:.3f}  tier {t:.3f}  subject {s:.3f}")
    for d, bots in tests.items():
        print(f"held-out bots ({d}):")
        evaluate(model, bots, vocab, hold_tag)
    torch.save(
        {"model": model.state_dict(), "vocab": vocab.__dict__},
        f"logs/skillnet_stage{3 if attn else 2 if counters else 1}{'_anon' if anon else ''}{f'ctx{anon_ctx:g}' if 0 < anon_ctx < 1 else 'ctx' if anon_ctx else ''}{'_count' if count_emb else ''}{f'_{game}' if game != 'arena' else ''}{'_' + flag('tag') if flag('tag') else ''}{f'_hold_{hold_tag}' + ('_compound' if compound else '') if hold_tag else ''}.pt",
    )


if __name__ == "__main__":
    main()
