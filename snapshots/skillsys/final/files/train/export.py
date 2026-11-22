"""Exports a trained SkillNet to ONNX for the game to step one event at a time.

    python train/export.py [checkpoint]

The GRU state `h` is an explicit input and output, so the game can keep it in the save file.
Writes logs/skillnet.onnx and logs/skillnet.vocab.json (the id lists the Rust side needs).
Then replays a held-out bot one event at a time through onnxruntime and checks that it matches
PyTorch running the whole sequence at once.
"""

import json
import sys

import numpy as np
import onnxruntime as ort
import torch

from data import EFFECTS, N_TIERS, Vocab, collate, encode, load
from model import SkillNet

OUT = "logs/skillnet.onnx"


class Step(torch.nn.Module):
    """One event in, one prediction and the next state out. Drops the subject head: the System
    always grants on the event's own tag, so the game reads the subject off the event."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, verb, tag, ctx, mag, feat, h):
        out, h = self.net(verb, tag, ctx, mag, feat, None, h)
        return torch.sigmoid(out["grant"]), torch.sigmoid(out["effect"]), out["tier"].argmax(-1), h


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = args[0] if args else "logs/skillnet_stage2_anonctx.pt"
    ck = torch.load(path)
    vocab = Vocab(**ck["vocab"])
    n_feat = ck["model"]["feat.0.weight"].shape[1]
    d = ck["model"]["verb.weight"].shape[1]
    net = SkillNet(
        len(vocab.verbs), len(vocab.tags), len(vocab.ctx), n_feat=n_feat, count_emb="count.weight" in ck["model"], d=d
    )
    net.load_state_dict(ck["model"])
    net.eval()

    step = Step(net)
    example = (
        torch.zeros(1, 1, dtype=torch.long),
        torch.zeros(1, 1, dtype=torch.long),
        torch.zeros(1, 1, len(vocab.ctx)),
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, n_feat),
        torch.zeros(1, 1, d),  # h: [layers, batch, d]
    )
    names = ["verb", "tag", "ctx", "mag", "feat", "h"]
    torch.onnx.export(
        step,
        example,
        OUT,
        input_names=names,
        output_names=["grant", "effect", "tier", "h_out"],
        opset_version=17,
        dynamo=False,
    )
    meta = {
        "verbs": vocab.verbs,
        "tags": vocab.tags,
        "ctx": vocab.ctx,
        "effects": EFFECTS,
        "n_tiers": N_TIERS,
        "n_feat": n_feat,
        "d": d,
    }
    with open("logs/skillnet.vocab.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {OUT} and logs/skillnet.vocab.json")

    # Replay a held-out bot one event at a time and compare with the full-sequence PyTorch run.
    bot = encode(load("logs/dataset/test.jsonl")[0], vocab)
    batch = collate([bot])
    with torch.no_grad():
        ref, _ = net(batch["verb"], batch["tag"], batch["ctx"], batch["mag"], batch["feat"])
    ref_grant = torch.sigmoid(ref["grant"])[0].numpy()
    ref_tier = ref["tier"].argmax(-1)[0].numpy()

    session = ort.InferenceSession(OUT)
    h = np.zeros((1, 1, d), np.float32)
    worst, tier_diff = 0.0, 0
    n = len(bot["verb"])
    for i in range(n):
        feed = {
            "verb": batch["verb"][:, i : i + 1].numpy(),
            "tag": batch["tag"][:, i : i + 1].numpy(),
            "ctx": batch["ctx"][:, i : i + 1].numpy(),
            "mag": batch["mag"][:, i : i + 1].numpy(),
            "feat": batch["feat"][:, i : i + 1].numpy(),
            "h": h,
        }
        grant, _, tier, h = session.run(None, feed)
        worst = max(worst, abs(float(grant[0, 0]) - float(ref_grant[i])))
        tier_diff += int((tier[0, 0] != ref_tier[i]).sum())
    print(f"{n} events stepped: max grant probability difference {worst:.2e}, tier mismatches {tier_diff}")
    assert worst < 1e-3, "ONNX output does not match PyTorch"


if __name__ == "__main__":
    main()
