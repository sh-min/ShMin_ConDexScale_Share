"""Train shared PRN/CAN from scratch on externally labelled training scenes."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import torch

from model import SharedContactModel, checkpoint_payload, supervised_loss


@lru_cache(maxsize=2)
def read_scene(path, expected_hash):
    content = path.read_bytes()
    if expected_hash and hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"Scene no longer matches the labelled surface indices: {path}")
    return json.loads(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, help="JSONL with scene, phase, profile and alternatives")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1 or not 0 < args.lr < float("inf"):
        parser.error("Specify a new checkpoint, positive epoch count and positive finite learning rate")
    with args.labels.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        parser.error("No labelled training examples")
    torch.manual_seed(17)
    model = SharedContactModel().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        total = 0.
        for index in torch.randperm(len(rows)).tolist():
            row = rows[index]
            scene = read_scene((args.labels.parent / row["scene"]).resolve(), row.get("scene_sha256"))
            frames = [f for f in scene["keyframes"] if f["name"] == row["phase"]]
            if len(frames) != 1:
                raise ValueError(f"Missing or ambiguous phase in label row {index + 1}")
            loss = supervised_loss(model, scene, frames[0], row["profile"], row["alternatives"],
                                   partition_assessments=row.get("partition_assessments"))
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite supervised loss in row {index + 1}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{args.epochs} mean training loss {total / len(rows):.6f}", flush=True)
    payload = checkpoint_payload(model, len(rows))
    with args.labels.open("rb") as stream:
        payload.update(labels_sha256=hashlib.file_digest(stream, "sha256").hexdigest(), seed=17,
                       epochs=args.epochs, learning_rate=args.lr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(payload, stream)


if __name__ == "__main__":
    main()
