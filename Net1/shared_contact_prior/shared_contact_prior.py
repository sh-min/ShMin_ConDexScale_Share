"""Shared-contact scoring used by Net1. Requires PyTorch."""

import torch
from torch import nn


class SharedContactPrior(nn.Module):
    """Add geometry from potential contact sites to pre-existing partition logits.

    membership[c, g, u] marks the hand units u assigned to tip g in partition c.
    Empty padded groups have all entries false. Weights have the same names and
    shapes as the original joint checkpoint's contact_prior submodule.
    """

    def __init__(self, width, membership):
        super().__init__()
        self.point_key = nn.Linear(width, 16, bias=False)
        self.group_query = nn.Linear(width, 16, bias=False)
        self.decoder_scale = nn.Parameter(torch.zeros(()))
        self.pair_score = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 1, bias=False))
        nn.init.zeros_(self.pair_score[-1].weight)

        members, inverse = membership.flatten(0, 1).unique(dim=0, return_inverse=True)
        bits = 1 << torch.arange(members.shape[-1], device=members.device)
        self.register_buffer("subset_members", members, persistent=False)
        self.register_buffer("subset_ids", (members.long() * bits).sum(-1), persistent=False)
        self.register_buffer("partition_groups", inverse.reshape(membership.shape[:2]), persistent=False)
        pairs = torch.triu_indices(membership.shape[1], membership.shape[1], offset=1)
        self.register_buffer("pair_indices", pairs, persistent=False)

    def point_scores(self, points, group_tokens):
        """Score each [group, surface point] combination before masking."""
        keys = self.point_key(points)
        queries = self.group_query(group_tokens)
        return (torch.bmm(queries, keys.transpose(1, 2)) * (keys.shape[-1] ** -0.5)).float()

    def partition_correction(self, points, group_tokens, batch):
        """Produce one residual score per candidate partition, shaped [B, C].

        points: [B, P, width], group_tokens: [B, len(subset_ids), width].
        batch supplies a boolean [B, 2**num_units, P] surface-subset mask and
        [B, P, 3] center-of-mass-relative positions in object radii and inward normals.
        """
        allowed = batch["surface_subset_mask"].index_select(1, self.subset_ids)
        present = allowed.any(-1)
        scores = self.point_scores(points, group_tokens)
        weights = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min).softmax(-1)
        weights = weights.masked_fill(~allowed, 0)
        pos, nrm = batch["cond_pos"].float(), batch["cond_nrm"].float()
        with torch.autocast(device_type=pos.device.type, enabled=False):
            moment = torch.cross(pos, nrm, dim=-1)
            representatives = torch.bmm(weights, torch.cat((pos, nrm, moment), dim=-1))
            i, j = self.pair_indices
            left_ids, right_ids = self.partition_groups[:, i], self.partition_groups[:, j]
            lp, ln, lm = representatives[:, left_ids].split(3, dim=-1)
            rp, rn, rm = representatives[:, right_ids].split(3, dim=-1)
            delta = rp - lp
            features = torch.stack((
                delta.norm(dim=-1), ((lp + rp) * .5).norm(dim=-1),
                (ln * rn).sum(-1), ((ln - rn) * delta).sum(-1),
                (ln + rn).norm(dim=-1), (lm + rm).norm(dim=-1),
            ), dim=-1)
        present_pairs = present[:, left_ids] & present[:, right_ids]
        evidence = self.pair_score(features).squeeze(-1).float()
        return (evidence * present_pairs).sum(-1) / present_pairs.sum(-1).clamp_min(1)
