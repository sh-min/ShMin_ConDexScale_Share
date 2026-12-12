"""Synthetic test of the opt-in decoder mask, without any checkpoints."""
from unittest.mock import patch

import numpy as np
import torch

from predict import decode_partition


class Decoder:
    def decoder_embeddings(self, x):
        return torch.zeros(1,4,2), torch.zeros(1,3,2)

    def chain_logits(self, a, b, x, history, k_from, k_to):
        if k_from == 2:
            assert history[0].tolist() == [0,1]
        logits = torch.arange(5,dtype=torch.float32).expand(len(history),5)
        yield k_from, None, logits.masked_fill(~x["cond_mask"][:,k_from],-torch.inf).log_softmax(-1)


def test_bottom_only_changes_last_slot():
    context = dict(part="base",link_contacts=None,points_m=np.zeros((5,3)),radius_m=1)
    masks = np.eye(3,5,dtype=bool)
    inputs = dict(cond_pos=torch.zeros(1,5,3),cond_nrm=torch.zeros(1,5,3))
    with patch("predict.observed_group_masks",return_value=(masks,[])):
        for bottom,expected in [(False,2),(True,4),(False,2)]:
            result = decode_partition(Decoder(),inputs,context,[['thumb'],['index'],['middle']],
                                      np.array([False,False,False,True,True]),bottom_decode=bottom)
            assert result[-1][0] == (0,1,expected)
            assert all((p[0][2] in [3,4]) == bottom for p in result[-2])
