"""S2 implementation of Fig. 2 and Appendix A of Contact_contraction_MS_TRO_v4.

Local design choices (not reported paper hyperparameters): deterministic FPS patches,
inverse-distance interpolation, listed physical context features, stratified bounded
partition search, and the loss weights implemented in supervised_loss.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .grouping import partition_candidates
else:
    from grouping import partition_candidates


CHECKPOINT_FORMAT = "s2_shared_prn_can.v2"
ANATOMY = ("thumb", "index", "middle", "ring", "little", "palm")
S2_PHASES = ("initial", "release_side", "grasp_lid", "open_start", "opening",
             "opening_late", "open_done", "hold_final")


def _mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


def _as_tensor(value, device):
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def _profile(entries, device):
    if not entries:
        raise ValueError("A profile needs at least one interface")
    specs, rows = [], []
    for entry in entries:
        spec = {"type": entry} if isinstance(entry, str) else dict(entry)
        if spec["type"] not in ("point", "gripper"):
            raise ValueError(f"Unknown interface type {spec['type']!r}")
        values, flags = [], []
        for key in ("force_limit_n", "friction", "aperture_m"):
            value = spec.get(key)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid interface capability {key}={value}")
            values.append(math.log1p(value) if value is not None else 0.0)
            flags.append(float(value is not None))
        rows.append([float(spec["type"] == "point"), float(spec["type"] == "gripper"), *values, *flags])
        specs.append(spec)
    return specs, _as_tensor(rows, device)


def _patch_counts(counts, limit=128):
    budgets = [1] * len(counts)
    for _ in range(min(sum(counts), limit) - len(counts)):
        i = max((j for j, n in enumerate(counts) if budgets[j] < n),
                key=lambda j: counts[j] / (budgets[j] + 1))
        budgets[i] += 1
    return budgets


def _patches(points, normals, budget):
    """Select well-spaced surface samples, pool and interpolate strictly on each link."""
    first = (points - points.mean(0)).square().sum(1).argmax()
    centers, closest = [], points.new_full((len(points),), float("inf"))
    for _ in range(budget):
        centers.append(first)
        closest = torch.minimum(closest, (points - points[first]).square().sum(1))
        if closest.max() <= 0:
            break
        first = closest.argmax()
    centers = torch.stack(centers)
    dist = torch.cdist(points, points[centers], compute_mode="donot_use_mm_for_euclid_dist")
    distance, neighbor = torch.topk(dist, min(3, len(centers)), largest=False)
    weight = (distance + 1e-7).reciprocal()
    weight = weight / weight.sum(1, keepdim=True)
    return points[centers], normals[centers], neighbor, weight, dist.argmin(1)


@dataclass
class Geometry:
    names: list
    point_xyz: torch.Tensor
    point_normals: torch.Tensor
    patch_xyz: torch.Tensor
    patch_normals: torch.Tensor
    nearest: torch.Tensor
    weights: torch.Tensor
    membership: torch.Tensor
    patch_links: torch.Tensor
    link_indices: dict
    units: list
    unit_xyz: torch.Tensor
    unit_normals: torch.Tensor
    unit_features: torch.Tensor
    unit_links: torch.Tensor
    contact_distances: torch.Tensor
    incidence: torch.Tensor
    context: torch.Tensor
    scene_scale: torch.Tensor


def _geometry(scene, frame, device):
    names = list(scene["links"])
    if "base" not in names or "lid" not in names:
        raise ValueError("S2 model requires base and lid geometry")
    data = scene["links"]
    to_world = {k: _as_tensor(frame["world_from_link"][k], device) for k in names}
    base_from_world = torch.linalg.inv(to_world["base"])
    poses = {k: base_from_world @ pose for k, pose in to_world.items()}

    def transform(link, array, *, normal=False):
        v = _as_tensor(array, device)
        xyz = v @ poses[link][:3, :3].T
        return F.normalize(xyz, dim=-1) if normal else xyz + poses[link][:3, 3]

    xyz = [transform(k, data[k]["points_m"]) for k in names]
    norm = [transform(k, data[k]["normals"], normal=True) for k in names]
    full_xyz, full_normals = torch.cat(xyz), torch.cat(norm)
    scale = (full_xyz.max(0).values - full_xyz.min(0).values).norm().clamp_min(1e-6)
    origin = full_xyz.mean(0)
    xyz = [(x - origin) / scale for x in xyz]
    full_xyz = torch.cat(xyz)

    patch_xyz, patch_normals, patches_by_link = [], [], []
    nearest, weights, membership, link_indices = [], [], [], {}
    patch_offset = point_offset = 0
    for i, (k, n) in enumerate(zip(names, _patch_counts([len(x) for x in xyz]))):
        centers, normals, near, weight, assigned = _patches(xyz[i], norm[i], n)
        if near.shape[1] < 3:
            extra = 3 - near.shape[1]
            near = torch.cat([near, near[:, :1].expand(-1, extra)], dim=1)
            weight = F.pad(weight, (0, extra))
        nearest.append(patch_offset + near)
        weights.append(weight)
        membership.append(patch_offset + assigned)
        patch_xyz.append(centers)
        patch_normals.append(normals)
        patches_by_link.extend([i] * len(centers))
        link_indices[k] = torch.arange(point_offset, point_offset + len(xyz[i]), device=device)
        patch_offset += len(centers)
        point_offset += len(xyz[i])

    units = frame["units"]
    unit_points, unit_normals, unit_features = [], [], []
    unit_links, distances, incidence = [], [], []
    history = frame.get("history", [])
    for u in units:
        k = u["link"]
        k_idx = names.index(k)
        observations = _as_tensor(u["points_m"], device)
        observed = (transform(k, observations) - origin) / scale
        u_normals = transform(k, u["normals"], normal=True)
        distance = torch.cdist(xyz[k_idx], observed).amin(1)
        row = full_xyz.new_full((len(full_xyz),), float("inf"))
        row[link_indices[k]] = distance
        distances.append(row)
        incidence_row = full_xyz.new_zeros(patch_offset)
        first = sum(len(p) for p in patch_xyz[:k_idx])
        observed_patches = torch.cdist(observed, patch_xyz[k_idx]).argmin(1)
        incidence_row[first + observed_patches.unique()] = 1.0
        incidence.append(incidence_row)
        unit_points.append(observed.mean(0))
        unit_normals.append(F.normalize(u_normals.mean(0), dim=0))
        past = []
        for snap in history[-2:]:
            hit = next((item for item in snap["units"] if
                        (item["link"], item["hand"], item["anatomy"]) == (k, u["hand"], u["anatomy"])), None)
            past.append([1.0, float(snap["dt_s"])] if hit is not None else [0.0, float(snap["dt_s"])])
        past = [[0.0, 0.0]] * (2 - len(past)) + past
        dev = (observed - observed.mean(0)).norm(dim=1).mean().item()
        unit_features.append([math.log1p(len(observed)), dev, *past[0], *past[1]])
        unit_links.append(k_idx)

    mass = [float(data[k]["mass_kg"]) for k in ("base", "lid")]
    # S2 phase is scene-level context supplied at the keyframe, not a target label for any unit.
    hinge = scene["hinge"]
    phase = [float(frame["hinge_rad"]), float(hinge["upper_rad"]) - float(frame["hinge_rad"])]
    gravity = base_from_world[:3, :3] @ _as_tensor(scene["gravity_world_m_s2"], device)
    context = [*mass, *phase, *gravity.tolist(), scale.item(),
               *poses["lid"][:3, 3].div(scale).tolist(), *poses["lid"][:3, :2].flatten().tolist(),
               *hinge["axis_parent"], float(scene["source_contact_parameters"]["hand_mu"]),
               float(scene["source_contact_parameters"]["part_mu"]),
               *[float(frame["name"] == name) for name in S2_PHASES]]
    for k in ("base", "lid"):
        motion = frame["motion"][k]
        for tag in ("linear_velocity_world_m_s", "angular_velocity_world_rad_s"):
            vel = base_from_world[:3, :3] @ _as_tensor(motion[tag], device)
            context.extend(vel.tolist())
    return Geometry(
        names, full_xyz, full_normals, torch.cat(patch_xyz), torch.cat(patch_normals),
        torch.cat(nearest), torch.cat(weights), torch.cat(membership),
        torch.tensor(patches_by_link, device=device), link_indices, units, torch.stack(unit_points),
        torch.stack(unit_normals), _as_tensor(unit_features, device), torch.tensor(unit_links, device=device),
        torch.stack(distances), torch.stack(incidence), _as_tensor(context, device), scale)


class RelationBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(256, 8, batch_first=True)
        self.norm1 = nn.LayerNorm(256)
        self.norm2 = nn.LayerNorm(256)
        self.ffn = _mlp(256, 512, 256)

    def forward(self, tokens, bias):
        h = self.norm1(tokens).unsqueeze(0)
        update, _ = self.attention(h, h, h, attn_mask=bias, need_weights=False)
        tokens = tokens + update.squeeze(0)
        return tokens + self.ffn(self.norm2(tokens))


class SharedContactModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_input = _mlp(9, 128, 256)
        self.unit_input = _mlp(12, 128, 256)
        self.anatomy = nn.Embedding(6, 256)
        self.hand = nn.Embedding(2, 256)
        self.capability = _mlp(8, 64, 128)
        self.global_input = _mlp(34 + len(S2_PHASES) + 128, 256, 256)
        self.relation = _mlp(7, 32, 8)
        self.layers = nn.ModuleList(RelationBlock() for _ in range(4))
        self.final_norm = nn.LayerNorm(256)
        self.project_context = nn.Linear(257, 128)
        self.unit_mlp = _mlp(256, 128, 128)
        self.group_mlp = _mlp(257, 128, 128)
        self.partition_score = _mlp(128, 128, 1)
        self.point_mlp = _mlp(262, 128, 128)
        self.group_project = nn.Linear(256, 128)
        self.prefix_mlp = _mlp(133, 128, 128)
        self.anchor_score = _mlp(128, 128, 1)
        self.quality_site = _mlp(256, 128, 128)
        self.quality = _mlp(256, 128, 1)
        self.distance_weight = nn.Parameter(torch.tensor(0.0))

    def encode(self, geom, capabilities):
        cap = self.capability(capabilities)
        g = geom
        x = torch.cat([g.point_xyz, g.point_normals, g.point_xyz - g.patch_xyz[g.membership]], dim=1)
        patch = x.new_zeros(len(g.patch_xyz), 256)
        patch.index_add_(0, g.membership, self.patch_input(x))
        patch = patch / g.membership.bincount(minlength=len(patch)).unsqueeze(1).clamp_min(1)
        unit = self.unit_input(torch.cat([g.unit_xyz, g.unit_normals, g.unit_features], dim=1))
        unit = unit + self.hand(torch.tensor([("left", "right").index(u["hand"]) for u in g.units], device=x.device))
        unit = unit + self.anatomy(torch.tensor([ANATOMY.index(u["anatomy"]) for u in g.units], device=x.device))
        glob = self.global_input(torch.cat([g.context, cap.sum(0)]))
        tokens = torch.cat([patch, unit, glob[None]])
        centers = torch.cat([g.patch_xyz, g.unit_xyz, x.new_zeros(1, 3)])
        normals = torch.cat([g.patch_normals, g.unit_normals, x.new_zeros(1, 3)])
        owner = torch.cat([g.patch_links, g.unit_links, g.unit_links.new_tensor([-1])])
        delta = centers[:, None, :] - centers[None, :, :]
        incidence = x.new_zeros(len(tokens), len(tokens))
        p = len(patch)
        incidence[p:-1, :p] = g.incidence
        incidence[:p, p:-1] = g.incidence.T
        rel = torch.cat([delta, delta.norm(dim=2, keepdim=True), (normals @ normals.T).unsqueeze(-1),
                         (owner[:, None] == owner[None, :]).unsqueeze(-1), incidence.unsqueeze(-1)], dim=2)
        bias = self.relation(rel).permute(2, 0, 1).contiguous()
        for layer in self.layers:
            tokens = layer(tokens, bias)
        tokens = self.final_norm(tokens)
        points = (tokens[:p][g.nearest] * g.weights[:, :, None]).sum(1)
        points = self.point_mlp(torch.cat([points, g.point_xyz, g.point_normals], dim=1))
        ctx = self.project_context(torch.cat([tokens[-1], g.scene_scale.reshape(1)]))
        return tokens[p:-1], points, ctx, cap

    def partition(self, encoded, groups):
        units, _, context, cap = encoded
        unit_features = self.unit_mlp(units)
        pooled = torch.stack([unit_features[list(g)].sum(0) for g in groups])
        sizes = units.new_tensor([len(g) for g in groups])[:, None]
        # Mix the assigned tool with that group's geometry before summing the groups.
        features = self.group_mlp(torch.cat([pooled + cap, context.expand_as(pooled), sizes], dim=1))
        pooled = features.sum(0)
        group_features = self.group_project(torch.stack([units[list(g)].sum(0) for g in groups])) + cap
        return self.partition_score(pooled).squeeze(), pooled, group_features

    def anchor_logits(self, geom, points, group, group_feature, prefix):
        link = geom.units[group[0]]["link"]
        eligible = geom.link_indices[link]
        feature = points[eligible] + group_feature
        for chosen in prefix:
            delta = geom.point_xyz[eligible] - geom.point_xyz[chosen]
            agreement = geom.point_normals[eligible] @ geom.point_normals[chosen]
            descriptor = torch.cat([delta, delta.norm(dim=1, keepdim=True), agreement[:, None]], dim=1)
            feature = feature + self.prefix_mlp(torch.cat([points[chosen].expand(len(eligible), -1), descriptor], dim=1))
        region_distance = geom.contact_distances[list(group)][:, eligible].amin(0)
        logits = self.anchor_score(feature).flatten() - F.softplus(self.distance_weight) * region_distance
        return F.log_softmax(logits, dim=0), eligible

    def log_margin(self, pooled, groups_with_tools, points, indices):
        # Preserve each selected site's assignment to its anatomical group and tool.
        assigned = self.quality_site(torch.cat((groups_with_tools, points[indices]), dim=1))
        return self.quality(torch.cat([pooled, assigned.sum(0)])).squeeze()


def _assert_search_limits(partition_budget, keep_partitions, beam_width):
    if min(partition_budget, keep_partitions, beam_width) < 1:
        raise ValueError("Search budgets must all be positive")


@torch.inference_mode()
def predict_frame(net, scene, frame, profiles, *, partition_budget=128, keep_partitions=4, beam_width=4):
    """Return alternatives within each profile; physical feasibility is evaluated downstream."""
    if not getattr(net, "_loaded_trained", False):
        raise ValueError("Inference requires trained shared PRN/CAN weights from load_trained_model")
    _assert_search_limits(partition_budget, keep_partitions, beam_width)
    if not frame["units"]:
        return []
    device = next(net.parameters()).device
    geom = _geometry(scene, frame, device)
    results = []
    for profile in profiles:
        specs, capabilities = _profile(profile, device)
        candidates = partition_candidates([u["link"] for u in geom.units], len(specs), partition_budget)
        if not candidates:
            continue
        encoded = net.encode(geom, capabilities)
        _, points, _, _ = encoded
        rows = [net.partition(encoded, g) for g in candidates]
        logp = torch.stack([row[0] for row in rows]).log_softmax(0)
        retained = torch.topk(logp, min(keep_partitions, len(rows))).indices.tolist()
        hypotheses = []
        for i in retained:
            groups = candidates[i]
            _, pooled, features = rows[i]
            beam = [(0., [], [])]
            for g, feature in zip(groups, features):
                expanded = []
                for score, prefix, local in beam:
                    probability, eligible = net.anchor_logits(geom, points, g, feature, prefix)
                    vals, indices = probability.topk(min(beam_width, len(eligible)))
                    for val, j in zip(vals.tolist(), indices.tolist()):
                        expanded.append((score + val, prefix + [int(eligible[j])], local + [j]))
                beam = sorted(expanded, key=lambda b: -b[0])[:beam_width]
            for score, prefix, local in beam:
                anchors = []
                for spec, g, j in zip(specs, groups, local):
                    link = geom.units[g[0]]["link"]
                    surface = scene["links"][link]
                    anchors.append(dict(link=link, kind={"point": "P", "gripper": "G"}[spec["type"]],
                                        point_index=j, position_local_m=list(surface["points_m"][j]),
                                        normal_local=list(surface["normals"][j])))
                partition_logp = float(logp[i])
                hypotheses.append(dict(frame=frame["name"], groups=[list(g) for g in groups],
                                       profile=specs, anchors=anchors, partition_log_prob=partition_logp,
                                       tuple_log_prob=score, log_prob=partition_logp + score,
                                       predicted_margin=math.expm1(max(0., float(net.log_margin(pooled, features, points, prefix))))))
        results.extend(sorted(hypotheses, key=lambda h: -h["log_prob"]))
    return results


def _checked_groups(frame, profile, raw_groups):
    groups = tuple(tuple(g) for g in raw_groups)
    if len(groups) != len(profile) or any(not g for g in groups):
        raise ValueError("Teacher requires one nonempty group per profile entry")
    if (any(tuple(sorted(g)) != g for g in groups) or tuple(sorted(groups, key=lambda g: g[0])) != groups
            or sorted(i for g in groups for i in g) != list(range(len(frame["units"])))):
        raise ValueError("Teacher groups must canonically partition the active frame units")
    if any(len({frame["units"][i]["link"] for i in g}) != 1 for g in groups):
        raise ValueError("Teacher groups use an invalid link")
    return groups


def _teacher(frame, profile, alternatives, scene):
    labels = {}
    for item in alternatives:
        if not item["feasible"]:
            continue
        groups = _checked_groups(frame, profile, item["groups"])
        indices = tuple(item["point_indices"])
        if len(indices) != len(groups):
            raise ValueError("Teacher requires one anchor per group")
        for g, j in zip(groups, indices):
            link = frame["units"][g[0]]["link"]
            if not isinstance(j, int) or not 0 <= j < len(scene["links"][link]["points_m"]):
                raise ValueError("Teacher uses an invalid link or point index")
        margin = float(item["margin"])
        if not math.isfinite(margin) or margin < 0:
            raise ValueError("Feasible teacher margin must be finite and nonnegative")
        bucket = labels.setdefault(groups, {})
        bucket[indices] = max(bucket.get(indices, 0.), margin)
    if not labels:
        raise ValueError("No feasible physics-labelled teacher alternative for this profile")
    return labels


def _assessed_candidates(frame, profile, labels, assessments):
    # External positive-only manifests do not establish that any missing grouping failed.
    if assessments is None:
        return list(labels)
    known = []
    seen = set()
    for row in assessments:
        g = _checked_groups(frame, profile, row["groups"])
        status = row["status"]
        if g in seen or status not in {"feasible", "all_tested_rejected", "unknown"}:
            raise ValueError("Duplicate partition assessment or unrecognized teacher status")
        seen.add(g)
        if (g in labels) != (status == "feasible"):
            raise ValueError("Teacher partition assessment does not match its feasible tuples")
        if status != "unknown":
            known.append(g)
    if not labels.keys() <= seen:
        raise ValueError("Missing partition assessment for a feasible tuple")
    return known


def supervised_loss(net, scene, frame, profile, alternatives, *, partition_assessments=None):
    """Quality-weighted PRN targets, multi-tuple CAN likelihood and log1p-margin regression."""
    labels = _teacher(frame, profile, alternatives, scene)
    device = next(net.parameters()).device
    geom = _geometry(scene, frame, device)
    _, cap = _profile(profile, device)
    encoded = net.encode(geom, cap)
    _, points, _, _ = encoded
    candidates = _assessed_candidates(frame, profile, labels, partition_assessments)
    rows = [net.partition(encoded, group) for group in candidates]
    logp = torch.stack([row[0] for row in rows]).log_softmax(0)
    w = logp.new_tensor([1 + max(labels[g].values()) if g in labels else 0. for g in candidates])
    weights = w / w.sum()
    loss = -(logp * weights).sum()
    for i, groups in enumerate(candidates):
        if groups not in labels:
            continue
        _, pooled, group_features = rows[i]
        tuple_logs, quality_losses = [], []
        for local, margin in labels[groups].items():
            prefix, selected = [], []
            for g, feature, j in zip(groups, group_features, local):
                logits, eligible = net.anchor_logits(geom, points, g, feature, prefix)
                selected.append(logits[j])
                prefix.append(int(eligible[j]))
            tuple_logs.append(torch.stack(selected).sum())
            quality_losses.append((net.log_margin(pooled, group_features, points, prefix) - math.log1p(margin)).square())
        loss = loss + weights[i] * (torch.stack(quality_losses).mean() - torch.stack(tuple_logs).logsumexp(0))
    return loss


def checkpoint_payload(net, trained_examples):
    if not isinstance(trained_examples, int) or trained_examples < 1:
        raise ValueError("Record the positive number of labelled examples used for training")
    return dict(format=CHECKPOINT_FORMAT, trained_examples=trained_examples, model=net.state_dict())


def load_trained_model(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Expected a trained {CHECKPOINT_FORMAT} checkpoint")
    if not isinstance(payload.get("trained_examples"), int) or payload["trained_examples"] < 1:
        raise ValueError("Checkpoint is missing a positive count of labelled training examples")
    model = SharedContactModel().to(device)
    model.load_state_dict(payload["model"], strict=True)
    model._loaded_trained = True
    return model.eval()
