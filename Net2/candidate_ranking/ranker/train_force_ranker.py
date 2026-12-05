"""Fit the Net2 force-test ranker from measured three-contact gate records."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .stage2_force_ranker import SurfaceContext, geometry_features


def object_split(oid):
    # Exclude the *entire* original Net1/Net2 validation split.
    h = int(hashlib.md5(f"0:{oid}".encode()).hexdigest()[:8], 16)
    if h % 10000 < 500:
        return -1
    dh = int.from_bytes(hashlib.sha256(f"force-ranker-dev:{oid}".encode()).digest()[:8], "big")
    return int(dh % 10 == 0)


def gate_labels(records_dir):
    archives = []
    for name in ("gate_records.npz", "gate_records_all.npz"):
        with np.load(records_dir.parent / name) as z:
            order = np.argsort(z["idx"])
            verdict = z["verdict"][order]
            labels = np.full(len(order), -1, np.int8)
            labels[verdict == "pass"] = 1
            labels[np.isin(verdict, ["fail", "fail_settle"])] = 0
            archives.append((z["idx"][order], z["grasp_id"][order], labels))
    return archives


def load_rows(records_dir, manifest):
    with manifest.open() as f:
        paths = {}
        object_ids = {}
        for row in csv.DictReader(f, delimiter="\t"):
            key = (row["dataset"], row["object_id"])
            obj_index = object_ids.setdefault(key, len(object_ids))
            paths[row["npy_rel_path"]] = obj_index
    objects = list(object_ids)
    splits = np.array([object_split(oid) for _, oid in objects], dtype=np.int8)
    archives = gate_labels(records_dir)
    rows = {k: [] for k in ("obj", "label", "p", "n", "r", "a", "scale")}
    offset = 0
    for shard in sorted(records_dir.glob("shard_*.npz")):
        with np.load(shard) as z:
            gid = z["grasp_id"]
            verdict = np.full(len(gid), -1, np.int8)
            for idx, gate_gid, label in archives:
                lo, hi = np.searchsorted(idx, [offset, offset + len(gid)])
                j = idx[lo:hi] - offset
                if not np.array_equal(gid[j], gate_gid[lo:hi]):
                    raise ValueError(f"gate/search-record order mismatch in {shard}")
                verdict[j] = label[lo:hi]
            use = np.flatnonzero((verdict >= 0) & (z["n_anchors"] == 3))
            obj = np.fromiter((paths[g.rsplit("#", 1)[0]] for g in gid[use]), int, len(use))
            keep = splits[obj] >= 0
            use, obj = use[keep], obj[keep]
            rows["obj"].append(obj)
            rows["label"].append(verdict[use])
            for target, source in (("p", "anchor_pos"), ("n", "anchor_normal"),
                                   ("r", "r_obj"), ("scale", "total_scale"), ("a", "alpha")):
                values = z[source][use]
                if target in ("p", "n"):
                    values = values[:, :3]
                rows[target].append(values.astype(np.float32))
            offset += len(gid)
    if any(len(i) and i[-1] >= offset for i, _, _ in archives):
        raise ValueError("gate labels extend beyond the available search shards")
    return {k: np.concatenate(v) for k, v in rows.items()}, objects, splits


def prepare_features(rows, objects, cache_root):
    indices = np.argsort(rows["obj"], kind="stable")
    groups = np.split(indices, np.flatnonzero(np.diff(rows["obj"][indices])) + 1)
    features = None
    for j in groups:
        ds, oid = objects[rows["obj"][j[0]]]
        with np.load(cache_root / ds / f"{oid}.npz") as cache:
            ctx = SurfaceContext(cache["points"], cache["normals"], cache["r_obj"])
            com = cache["com"]
        scales = rows["scale"][j]
        pos = rows["p"][j] / scales[:, None, None]
        errors, anchors = ctx.tree.query(pos.reshape(-1, 3))
        if errors.max() > 0.001 * ctx.radius:
            raise ValueError(f"recorded anchors do not match surface samples for {oid}")
        anchors = anchors.reshape(-1, 3)
        # For small objects the simulator clamps the physical tip radius to 2 mm.
        unclamped = rows["r"][j] >= 0.02
        local = np.empty((len(j), 3, 4), np.float32)
        if unclamped.any():
            local[unclamped] = ctx.local_geometry(anchors[unclamped], 0.1 * ctx.radius)
        for scale in np.unique(scales[~unclamped]):
            use = (~unclamped) & (scales == scale)
            local[use] = ctx.local_geometry(anchors[use], 0.002 / scale)
        block = geometry_features(rows["p"][j], rows["n"][j], com[None] * scales[:, None],
                                  rows["r"][j], rows["a"][j], local)
        if features is None:
            features = np.empty((len(indices), block.shape[1]), np.float32)
        features[j] = block
    return features


def fit(features, labels, dev, epochs, output):
    if not 0 < dev.sum() < len(features):
        raise ValueError("empty train or development split")
    torch.manual_seed(24017)
    torch.set_num_threads(4)
    train = ~dev
    mean, scale = features[train].mean(0), features[train].std(0).clip(1e-4)
    x = torch.from_numpy(np.clip((features - mean) / scale, -8, 8))
    y = torch.from_numpy(labels.astype(np.float32))
    xt, yt, xv, yv = x[train], y[train], x[dev], y[dev]
    model = nn.Sequential(nn.Linear(x.shape[1], 96), nn.ReLU(), nn.Linear(96, 48),
                          nn.ReLU(), nn.Linear(48, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    best = float("inf")
    for epoch in range(epochs):
        for k in torch.randperm(len(xt)).split(1024):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xt[k]).flatten(), yt[k])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            validation_loss = criterion(model(xv).flatten(), yv).item()
        if validation_loss < best:
            best = validation_loss
            state = {"mean": mean, "scale": scale, "version": 1,
                     "load_floor": 0.8, "load_weight": 0.25}
            for i, layer in enumerate((model[0], model[2], model[4])):
                state[f"w{i}"] = layer.weight.detach().numpy().T.copy()
                state[f"b{i}"] = layer.bias.detach().numpy().copy()
        print(f"epoch {epoch + 1}  object-held-out BCE {validation_loss:.4f}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True, help="search_records directory")
    parser.add_argument("--object-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("retrained_ranker.npz"))
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    rows, objects, splits = load_rows(args.records, args.records.parent / "pilot_manifest.tsv")
    dev = splits[rows["obj"]] == 1
    for flag, name in ((False, "train"), (True, "dev")):
        include = dev == flag
        print(f"{name}: {len(np.unique(rows['obj'][include]))} objects, {include.sum()} gate labels, "
              f"{rows['label'][include].mean():.3f} pass fraction", flush=True)
    features = prepare_features(rows, objects, args.object_cache)
    fit(features, rows["label"], dev, args.epochs, args.output)


if __name__ == "__main__":
    main()
