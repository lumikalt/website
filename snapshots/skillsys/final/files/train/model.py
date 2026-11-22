import torch
from torch import nn

from data import EFFECTS, FEATS_PER_SLOT, N_TIERS


MAX_COUNT = 256  # counts above this share one embedding


class CounterAttention(nn.Module):
    """Stage 3: the current event attends over the character's most active counters, treated as a set.

    A token is a counter's identity (verb, tag, context) plus its count and rate, so the model can
    relate counters of different tags to each other, which compound skills need.
    """

    def __init__(self, n_verbs, n_tags, n_ctx, d, top=12, heads=4):
        super().__init__()
        self.top, self.heads, self.d = top, heads, d
        self.verb = nn.Embedding(n_verbs, d)
        self.tag = nn.Embedding(n_tags, d)
        self.ctx = nn.Embedding(1 + n_ctx, d)  # 0 = any context
        self.value = nn.Sequential(nn.Linear(3, d), nn.ReLU(), nn.Linear(d, d))
        self.q, self.k, self.v, self.out = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x, cnt, rate, key_verb, key_tag, key_ctx, key_mask):
        # x: [B, T, d]. cnt, rate: [B, T, K] counters after each event. key_*: [B, K] identities.
        B, T, K = cnt.shape
        top = min(self.top, K)
        idx = rate.masked_fill(~key_mask[:, None, :], -1.0).topk(top, dim=-1).indices  # [B, T, top]

        def pick(ids):
            return ids[:, None, :].expand(B, T, K).gather(-1, idx)

        c, r = cnt.gather(-1, idx), rate.gather(-1, idx)
        feats = torch.stack([torch.log1p(c), c / 100, torch.log1p(r)], -1)
        tokens = self.verb(pick(key_verb)) + self.tag(pick(key_tag)) + self.ctx(pick(key_ctx)) + self.value(feats)

        valid = c > 0
        valid[..., 0] = True  # padded steps have no counters; keep their softmax finite
        h, dh = self.heads, self.d // self.heads
        q = self.q(x).view(B, T, 1, h, dh)
        k = self.k(tokens).view(B, T, top, h, dh)
        v = self.v(tokens).view(B, T, top, h, dh)
        att = ((q * k).sum(-1) / dh**0.5).masked_fill(~valid[..., None], float("-inf")).softmax(2)  # [B, T, top, h]
        return self.out((att[..., None] * v).sum(2).reshape(B, T, self.d))


class SkillNet(nn.Module):
    """A GRU over the event stream, with one head per part of a skill.

    Stage 1 is the GRU alone. `n_feat > 0` adds counter features from the Rust side (stage 2),
    `attn=True` adds attention over counter tokens (stage 3).
    """

    def __init__(self, n_verbs, n_tags, n_ctx, n_feat=0, attn=False, count_emb=False, d=64):
        super().__init__()
        self.uses_counters = n_feat > 0
        self.verb = nn.Embedding(n_verbs, d)
        self.tag = nn.Embedding(n_tags, d)
        self.ctx = nn.Linear(n_ctx, d, bias=False)  # ctx arrives as a multi-hot vector
        self.mag = nn.Linear(1, d)
        if self.uses_counters:
            self.feat = nn.Sequential(nn.Linear(n_feat, d), nn.ReLU(), nn.Linear(d, d))
        if count_emb:
            # A table lookup per integer count (capped), so any threshold is easy to place exactly.
            self.count = nn.Embedding(n_feat // FEATS_PER_SLOT * MAX_COUNT, d)
        self.attn = CounterAttention(n_verbs, n_tags, n_ctx, d) if attn else None
        self.gru = nn.GRU(d, d, batch_first=True)
        self.grant = nn.Linear(d, 1)
        self.query = nn.Linear(d, d)
        self.effect = nn.Linear(d, len(EFFECTS))
        self.tier = nn.Linear(d, len(EFFECTS) * N_TIERS)

    def forward(self, verb, tag, ctx, mag, feat=None, counters=None, h=None):
        # verb, tag: [B, T] ids. ctx: [B, T, n_ctx]. mag: [B, T, 1]. h: GRU state.
        x = self.verb(verb) + self.tag(tag) + self.ctx(ctx) + self.mag(mag)
        if self.uses_counters:
            x = x + self.feat(feat)
            if hasattr(self, "count"):
                slots = feat.unflatten(-1, (-1, FEATS_PER_SLOT))[..., 1]  # count / 100 for each counter slot
                counts = (slots * 100).round().long().clamp(0, MAX_COUNT - 1)
                x = x + self.count(counts + torch.arange(counts.shape[-1]) * MAX_COUNT).sum(-2)
        if self.attn is not None:
            x = x + self.attn(x, **counters)
        out, h = self.gru(x, h)
        return {
            "hidden": out,  # [B, T, d]
            "grant": self.grant(out).squeeze(-1),  # [B, T]
            # Subject is a pointer: score every tag embedding against the current state.
            "subject": self.query(out) @ self.tag.weight.T,  # [B, T, n_tags]
            "effect": self.effect(out),  # [B, T, n_effects], multi-label
            "tier": self.tier(out).unflatten(-1, (len(EFFECTS), N_TIERS)),  # [B, T, n_effects, n_tiers]
        }, h
