"""Frozen Dexonomy Net1 partitions and autoregressive Net2 contacts on S2 VR observations."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
from models.partition_vocab import PartitionVocab, enumerate_valid
from models.stage1_model import Stage1Net
from models.observations import canonical_order, observed_group_masks
from models.stage2_cond_model import Stage2CondNet
from models.observations import UNITS
from features import build_inputs

BEAM_WIDTH = 8
SEED = 17


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_network(name, net):
    path = ROOT / "checkpoints" / name / "best.pt"
    digest = sha(path)
    expected = {
        "stage1_v11": "a6f96d987e3af5ff23f589c67e10215b33bec58df35a94aedd65c780e893f62c",
        "stage2_cond_v1": "cfdf95b524ea2e6e063c99fe8b243278109ae9c1b2968327ffd4e02f92201c43",
    }
    if digest != expected[name]:
        raise ValueError(f"Checkpoint for {name} differs from the baseline: {digest}")
    return load_weights(path, net, digest)


def load_weights(path, net, digest=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model"]
    net.load_state_dict(state, strict=True)
    net.eval()
    return {
        "path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        "sha256": digest or sha(path),
        "class": type(net).__name__, "epoch": checkpoint["epoch"],
        "n_parameters": sum(p.numel() for p in net.parameters()),
        "state_loaded_strictly": True, "training_args": checkpoint["args"],
    }


def batch_for(part, net, input_builder=build_inputs):
    features, context = input_builder(part, seed=SEED, contact_geom=False,
                                      com_feat=(net == 2), feat_norm=(net == 2))
    batch = {k: t.unsqueeze(0) for k, t in features.items()}
    if not all(torch.isfinite(t).all() for t in batch.values()):
        raise ValueError(f"{part}: nonfinite observed inputs for Net{net}")
    return batch, context


def decode_partition(model, features, context, partition, underside, *, bottom_decode=False):
    groups = [list(partition[i]) for i in canonical_order(partition)]
    membership = np.full(len(UNITS), -1, np.int64)
    for i, group in enumerate(groups):
        for unit in group:
            membership[UNITS.index(unit)] = i
    masks, missing = observed_group_masks(context["link_contacts"], 0, membership,
                                         len(groups), context["points_m"], context["radius_m"])
    if missing or np.any(~masks.any(axis=1)):
        raise ValueError(f"Missing observed contacts for {groups}: {missing}")
    if bottom_decode:
        # Only the third autoregressive slot changes. The first two still use
        # observed regions, and the third is scored by Net2 given both.
        if context["part"] not in ("base", "top") or len(groups) != 3 or not underside.any():
            raise ValueError("Support decoding needs three groups and a downward-facing support surface")
        masks = masks.copy()
        masks[2] = underside
    inp = dict(features, cond_ug=torch.from_numpy(membership)[None],
               cond_mask=torch.from_numpy(masks)[None], cond_n=torch.tensor([len(groups)]))
    embedding, tokens = model.decoder_embeddings(inp)

    def log_probs(prefix, k):
        n = len(prefix)
        expanded = {name: inp[name].expand(n, *inp[name].shape[1:]) for name in
                    ("cond_pos", "cond_nrm", "cond_mask", "cond_n")}
        prefix_t = torch.tensor(prefix, dtype=torch.long).reshape(n, k)
        _, _, values = next(model.chain_logits(embedding.expand(n, -1, -1),
                                                 tokens.expand(n, -1, -1), expanded,
                                                 prefix_t, k_from=k, k_to=k+1))
        if not torch.isfinite(values[:, masks[k]]).all():
            raise ValueError("Nonfinite Net2 log probability on a valid observed surface")
        return values

    # Keep eight prefixes after each intermediate step; retain eight endings per prefix.
    # The greedy path is scored independently so top-1 decisions remain auditable.
    beams = [((), ())]
    greedy_ids, greedy_terms = (), ()
    for k in range(len(groups)):
        prefixes = [b[0] for b in beams]
        all_prefixes = prefixes if greedy_ids in prefixes else prefixes + [greedy_ids]
        logp = log_probs(all_prefixes, k)
        greedy_row = logp[all_prefixes.index(greedy_ids)]
        greedy_id = int(greedy_row.argmax())
        greedy_ids += (greedy_id,)
        greedy_terms += (float(greedy_row[greedy_id]),)
        vals, idx = torch.topk(logp[:len(prefixes)], min(BEAM_WIDTH, int(masks[k].sum())), dim=-1)
        expanded = [(ids + (point,), terms + (value,))
                    for (ids, terms), points, values in zip(beams, idx.tolist(), vals.tolist())
                    for point, value in zip(points, values)]
        expanded.sort(key=lambda x: (-sum(x[1]), x[0]))
        beams = expanded if k == len(groups) - 1 else expanded[:BEAM_WIDTH]
    return groups, masks.sum(axis=1).tolist(), masks[:, underside].sum(axis=1).tolist(), beams, (greedy_ids, greedy_terms)


def candidate(context, groups, prediction, partition):
    ids, logp = prediction
    points = []
    for i, group, term in zip(ids, groups, logp):
        outward = -context["normals_inward"][i]
        if not math.isclose(np.linalg.norm(outward), 1., abs_tol=1e-5):
            raise ValueError("Non-unit surface normal")
        points.append({"point_index": int(i), "position_part_m": context["points_m"][i].tolist(),
                       "normal_part": outward.tolist(), "group_units": group,
                       "conditional_log_probability": term})
    return {"partition_id": partition["partition_id"], "groups": groups, "points": points,
            "partition_rank": partition["rank"], "partition_log_probability": partition["log_probability"],
            "contact_log_probability": sum(logp), "joint_log_probability": partition["log_probability"] + sum(logp)}


def predict(part, net1, net2, vocab, *, input_builder=build_inputs, bottom_decode=False):
    inp1, context1 = batch_for(part, 1, input_builder)
    inp2, context = batch_for(part, 2, input_builder)
    if context["source"] != context1["source"] or not np.array_equal(
        context1["points_m"], context["points_m"]
    ):
        raise ValueError("Encoders saw different source observations or surface indices")
    units = context["active_units"]
    if "thumb" not in units or len(units) < 3:
        raise ValueError(f"{part}: frozen-model inference requires thumb and two other observed units")
    valid = enumerate_valid(units, "thumb", 3)
    classes = sorted(vocab.id_of(p) for p in valid)
    if not classes:
        raise ValueError(f"No eligible pretrained class for {units}")
    logits, _, pass_logits = net1(inp1)
    valid_logits = logits[0, classes]
    if not torch.isfinite(valid_logits).all():
        raise ValueError("Nonfinite Net1 prediction")
    logp = valid_logits.log_softmax(0)
    order = sorted(range(len(classes)), key=lambda i: (-float(logp[i]), classes[i]))
    z = context["points_m"][:, 2]
    underside = np.isclose(z, z.min(), atol=1e-6, rtol=0.) & (context["normals_inward"][:, 2] > .999)
    if bottom_decode and part == "top":
        # The recorded desk has a curved underside, not a single plane.
        # The network still scores every eligible material site in slot 3.
        underside = context["normals_inward"][:, 2] >= np.cos(np.deg2rad(30.))
    partitions, proposals, greedy = [], [], None
    for rank, i in enumerate(order, start=1):
        cid = classes[i]
        groups, counts, below_counts, beam_pred, greedy_pred = decode_partition(
            net2, inp2, context, vocab.classes[cid], underside, bottom_decode=bottom_decode)
        p = {"rank": rank, "partition_id": cid, "groups": groups, "net1_logit": float(valid_logits[i]),
             "log_probability": float(logp[i]),
             "pass_head_probability": None if pass_logits is None else float(torch.sigmoid(pass_logits[0, cid])),
             "group_surface_candidate_counts": counts, "group_underside_candidate_counts": below_counts}
        partitions.append(p)
        proposals.extend(candidate(context, groups, pred, p) for pred in beam_pred)
        if rank == 1:
            greedy = candidate(context, groups, greedy_pred, p)
    proposals.sort(key=lambda c: (-c["joint_log_probability"], c["partition_id"],
                                  tuple(point["point_index"] for point in c["points"])))
    for i, c in enumerate(proposals, start=1):
        c["rank"] = i
    greedy["beam_rank"] = next((c["rank"] for c in proposals if c["partition_id"] == greedy["partition_id"]
                              and [p["point_index"] for p in c["points"]] ==
                              [p["point_index"] for p in greedy["points"]]), None)
    decoded_below = sorted({p["point_index"] for c in [greedy, *proposals] for p in c["points"]
                            if underside[p["point_index"]]})
    return {"part": part, "hand": context["hand"], "source": context["source"], "active_units": units,
            "net1_forward_executed": True, "net2_forward_executed": True,
            "part_pose_vr": context["part_pose_vr"], "radius_m": float(context["radius_m"]),
            "n_surface_points": len(context["points_m"]), "n_eligible_partitions": len(classes),
            "n_net1_output_classes": len(vocab), "partitions": partitions,
            "greedy": greedy, "candidates": proposals,
            "underside": {"surface_samples": int(underside.sum()), "decoded_point_indices": decoded_below}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output prediction JSON for the planner.")
    parser.add_argument("--s2-bottom-decode", action="store_true",
                        help="Constrain base slot 3 to bottom samples before Net2 softmax")
    args = parser.parse_args()
    output = args.output
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    vocab = PartitionVocab.load(ROOT / "data/partition_vocab.json")
    net1 = Stage1Net(len(vocab))
    net1_metadata = load_network("stage1_v11", net1)
    net2 = Stage2CondNet(vocab, d_pf=11, d_ptf=10)
    report = {"seed": SEED, "dataset": "demo_share_261127/4_S2", "training_dataset": "Dexonomy Shadow",
              "network_inference_executed": True, "training_performed": False,
              "net1": net1_metadata, "net2": load_network("stage2_cond_v1", net2),
              "partition_vocab_sha256": sha(ROOT / "data/partition_vocab.json"),
              "net2_feature_statistics_sha256": sha(ROOT / "data/feat_stats.json"),
              "coordinates": "Physical part-local right-handed meters after component scaling. normal_part points outward; decoder normals point inward.",
              "inference": "Two independent single-hand calls. Net1 log-softmax over observation-compatible three-block classes; original Net2 conditional log-softmax over observation-only masks. Greedy = sequential top one from the highest Net1 partition. Alternatives keep 8 highest joint prefixes within each partition and up to 8 final points per prefix, sorted by sum of Net1 and Net2 conditional log probabilities. No simulation outcome, downstream robot geometry or target contact labels affect these scores.",
              "parts": {}}
    if args.s2_bottom_decode:
        report["decode_policy"] = "base_third_slot_bottom"
        report["inference"] = report["inference"].replace(
            "observation-only masks", "observed masks except base slot 3, restricted to bottom samples")
    with torch.inference_mode():
        for part in ("base", "lid"):
            report["parts"][part] = predict(part, net1, net2, vocab,
                                            bottom_decode=args.s2_bottom_decode and part == "base")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    temp.replace(output)
    for s in report["parts"].values():
        print(s["part"], s["active_units"], s["n_eligible_partitions"], "eligible partitions;",
              len(s["candidates"]), "beam triples; greedy surface indices",
              [p["point_index"] for p in s["greedy"]["points"]], flush=True)
    base = report["parts"]["base"]
    print("Base underside surface samples:", base["underside"]["surface_samples"],
          "| eligible by Net2 mask per partition:", [p["group_underside_candidate_counts"] for p in base["partitions"]],
          "| decoded underside IDs:", base["underside"]["decoded_point_indices"], flush=True)
    print(output)


if __name__ == "__main__":
    main()
