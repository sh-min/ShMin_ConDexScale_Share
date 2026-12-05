"""Run a synthetic CPU forward/backward pass through the shared-contact Net1 module."""

import torch
from torch import nn

from shared_contact_prior import SharedContactPrior


def main():
    torch.manual_seed(17)
    # Each row assigns six hand units to three tips. The fourth slot is padding.
    partitions = [[[1, 0, 0, 0, 0, 0], [0, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1], [0] * 6],
                  [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 1], [0, 0, 1, 1, 1, 0], [0] * 6]]
    width, point_count = 16, 32
    prior = SharedContactPrior(width, torch.tensor(partitions, dtype=torch.bool))
    points = torch.randn(1, point_count, width)
    unit_features = torch.randn(1, 6, width)
    token_projection = nn.Linear(width, width)
    group_tokens = token_projection(prior.subset_members.float() @ unit_features)
    positions = torch.randn(1, point_count, 3)
    normals = torch.nn.functional.normalize(torch.randn_like(positions), dim=-1)
    allowed = torch.rand(1, 64, point_count) > .5
    allowed[:, 0] = False
    batch = dict(cond_pos=positions, cond_nrm=normals, surface_subset_mask=allowed)
    base_logits = torch.tensor([[.1, .2]])
    correction = prior.partition_correction(points, group_tokens, batch)
    assert torch.equal(base_logits, base_logits + correction)
    # One arbitrary example target checks gradient flow. This is not a physics trial.
    loss = torch.nn.functional.cross_entropy(base_logits + correction, torch.tensor([0]))
    loss.backward()
    assert prior.pair_score[-1].weight.grad.abs().sum().item() > 0
    print(f"partitions: {correction.shape[1]} | initial residual: {correction.tolist()} | gradient: OK")


if __name__ == "__main__":
    main()
