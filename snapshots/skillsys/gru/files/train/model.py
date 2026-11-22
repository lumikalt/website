import torch.nn as nn

from data import EFFECTS, N_TIERS


class SkillNet(nn.Module):
    """Stage 1: a GRU over the event stream, with one head per part of a skill."""

    def __init__(self, n_verbs, n_tags, n_ctx, d=64):
        super().__init__()
        self.verb = nn.Embedding(n_verbs, d)
        self.tag = nn.Embedding(n_tags, d)
        self.ctx = nn.Linear(n_ctx, d, bias=False)  # ctx arrives as a multi-hot vector
        self.mag = nn.Linear(1, d)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.grant = nn.Linear(d, 1)
        self.query = nn.Linear(d, d)
        self.effect = nn.Linear(d, len(EFFECTS))
        self.tier = nn.Linear(d, len(EFFECTS) * N_TIERS)

    def forward(self, verb, tag, ctx, mag, h=None):
        # verb, tag: [B, T] ids. ctx: [B, T, n_ctx]. mag: [B, T, 1]. h: GRU state.
        x = self.verb(verb) + self.tag(tag) + self.ctx(ctx) + self.mag(mag)
        out, h = self.gru(x, h)
        return {
            "grant": self.grant(out).squeeze(-1),  # [B, T]
            # Subject is a pointer: score every tag embedding against the current state.
            "subject": self.query(out) @ self.tag.weight.T,  # [B, T, n_tags]
            "effect": self.effect(out),  # [B, T, n_effects], multi-label
            "tier": self.tier(out).unflatten(-1, (len(EFFECTS), N_TIERS)),  # [B, T, n_effects, n_tiers]
        }, h
