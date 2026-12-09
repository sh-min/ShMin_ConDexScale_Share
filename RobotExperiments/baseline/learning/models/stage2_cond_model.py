"""조건부 net2 (2026-10-17) — Stage2Net 을 상속, 기존 파일은 그대로.

몸통·net1·점 임베딩 e_p·그룹 토큰 T 는 Stage2Net 그대로. 히트맵만 그룹 순서대로 앞 자리를 보고 낸다:

  s_k(p) = sc_mlp( e_p + tok_proj(T_k) + C_k(p) ),   C_k(p) = Σ_{j<k} φ([ e_{g_j},  rel(p, g_j) ])
  rel(p, q) = [ (pos_p − pos_q) 3,  |pos_p − pos_q| 1,  n_p·n_q 1 ]   (pos = 무게중심 기준 / r_obj)
  P_k(p | 앞 자리) = 그룹 k 마스크 안 softmax(s_k)

k = 0 (첫 그룹) 은 C = 0 이다. first_partition_context를 켜면 이 그룹의 토큰에
나머지 유효 그룹별 MLP 출력의 합을 더한다. 이 경로의 초기 출력은 0이다.
first_pair_lookahead는 각 첫 점 후보에서 관측된 둘째 그룹 표면점과의 상대 기하로 첫 점 점수만 보정한다.
pair_product를 켜면 φ의 기존 입력 뒤에 e_q ⊙ e_p (선택점·후보점 특징의 채널별 곱)를 붙인다.
group_point_gate를 켜면 첫 그룹부터 e_p에 그룹별 채널 가중치 1 + tanh(W T_k + b)를 곱한다.
relation_attention은 각 후보점에서 앞선 점별 관계 벡터에 가중치를 준다. 초기에는 모두 1이다.
gravity_support는 후보점과 앞서 고른 점들의 수직 법선력·무게중심 기준 모멘트를 점수에 반영한다.
net1_group_pairs는 파티션 점수에 그룹 쌍별 관계 점수를 더한다. net1_group_bridge는
선택된 파티션의 Net1 그룹 특징을 Net2의 해당 그룹 토큰에 더한다.

렌치 특징 (2026-10-24, wrench_feat="support"):
  점 p 의 법선 렌치 w_p = [n_p ; pos_p × n_p] (6).  방향 표본 D (28 = 힘 ±축 6 + 힘 대각 8 + 토크 ±축 6 + 토크 대각 8).
  지지 함수  h_k(d) = max_{j<k} d·w_{g_j}  (앞 자리 앵커들이 d 방향으로 밀 수 있는 정도, k=0 이면 0)
  후보점 방향값  d·w_p
  s_k(p) = sc_mlp( e_p + tok_proj(T_k) + C_k(p) + ψ([h_k(d) ; d·w_p]) ),  ψ: 2|D| → ds → ds
  (앵커별 합으로 만들 수 없는 최댓값 형태의 요약을 별도 경로로 보탠다)

손실 (stage2_cond_loss):
  L_기본  = −log Σ_m P(G_m) / n,  log P(G) = Σ_k log P_k(g_k | g_<k)    (정답 벌 m = 1..K, n = 그룹 수)
  L_흔들림 = −Σ_{k≥1} log P_k(g_k^(m) | 흔들린 앞 자리) / (n−1)          (흔들린 샘플만)
  L_먼곳  = −Σ_{k≥1} log P_k(f_k | f_<k) / (n−1)                         (먼 첫 자리 조합이 있는 샘플만)
  (그룹 수로 나눔 = 기존 net2 의 그룹 평균 교차 엔트로피와 비중을 맞춤)
  전체 = L_net1 + hm_weight × (L_기본 + noise_weight × L_흔들림 + far_weight × L_먼곳)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stage1_model import stage1_loss
from .observations import N_UNIT
from .stage2_model import Stage2Net

N_REL = 5


def wrench_dirs(dtype, device):
    """고정 방향 표본 [28, 6]: 힘 ±축·대각, 토크 ±축·대각 (단위 벡터)."""
    ax = torch.eye(3, dtype=dtype, device=device)
    axes = torch.cat([ax, -ax], 0)                                        # [6,3]
    sg = torch.tensor([[a, b, c] for a in (1, -1) for b in (1, -1) for c in (1, -1)], dtype=dtype, device=device)
    diag = sg / sg.norm(dim=-1, keepdim=True)                             # [8,3]
    f = torch.cat([axes, diag], 0)                                        # [14,3]
    z = torch.zeros_like(f)
    return torch.cat([torch.cat([f, z], -1), torch.cat([z, f], -1)], 0)   # [28,6]


def normal_wrench(pos, nrm):
    """점마다 법선 렌치 [B,P,6] = [n ; pos × n]  (pos: 무게중심 기준 / r_obj)."""
    return torch.cat([nrm, torch.cross(pos, nrm, dim=-1)], -1)


def gravity_geometry(pos, nrm):
    """Upward force and COM moment per unit inward force in the benchmark's +Z-up frame."""
    return normal_wrench(pos, nrm)[..., 2:]  # (nz, tx, ty, tz)


class FirstPairLookahead(nn.Module):
    """Score first contacts using candidate-specific attention to the observed second-tip region."""

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(6, 8)
        self.key = nn.Linear(6, 8, bias=False)
        self.score = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1, bias=False))
        nn.init.zeros_(self.score[-1].weight)

    def forward(self, pos, nrm, second_mask):
        if second_mask.shape != pos.shape[:2] or second_mask.dtype != torch.bool:
            raise ValueError("lookahead_second_mask must be boolean with shape [batch, surface points]")
        with torch.autocast(device_type=pos.device.type, enabled=False):
            pos, nrm = pos.float(), nrm.float()
            geometry = torch.cat((pos, nrm), dim=-1)
            # Each channel defines a distribution over the legal second contacts. Each
            # first contact learns its own mixture of the distributions without a [P,P] matrix.
            query = self.query(geometry).softmax(dim=-1)
            legal = second_mask.unsqueeze(-1)
            keys = self.key(geometry).masked_fill(~legal, torch.finfo(pos.dtype).min)
            keys = keys.softmax(dim=1).masked_fill(~legal, 0)
            radius_sq = pos.square().sum(dim=-1, keepdim=True)
            pos_dot_normal = (pos * nrm).sum(dim=-1, keepdim=True)
            values = torch.cat((geometry, radius_sq, pos_dot_normal), dim=-1)
            moment = query.bmm(keys.transpose(1, 2).bmm(values))
            second_pos, second_nrm, second_radius_sq, second_pos_dot_nrm = moment.split((3, 3, 1, 1), dim=-1)

            # Exact expectations under the first candidate's attention weights. Positions
            # are relative to the COM in object radii, and normals point inwards.
            delta = second_pos - pos
            twice_dot = 2 * (pos * second_pos).sum(dim=-1, keepdim=True)
            radius_sum = radius_sq + second_radius_sq
            distance_sq = (radius_sum - twice_dot).clamp_min(0)
            midpoint_radius_sq = (radius_sum + twice_dot).clamp_min(0) * 0.25
            normal_alignment = (nrm * second_nrm).sum(dim=-1, keepdim=True)
            first_inward = (nrm * delta).sum(dim=-1, keepdim=True)
            second_inward = (pos * second_nrm).sum(dim=-1, keepdim=True) - second_pos_dot_nrm
            features = torch.cat((delta, distance_sq, midpoint_radius_sq, normal_alignment,
                                  first_inward, second_inward), dim=-1)
            return self.score(features).squeeze(-1).masked_fill(~second_mask.any(-1, keepdim=True), 0)


class ContactBalance(nn.Module):
    """Mix local surface geometry and inter-tip support for each candidate partition."""

    MODES = ("support_only", "local_only", "fixed", "global_gate", "gated")

    def __init__(self, mode):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unknown contact_balance: {mode!r}")
        self.mode = mode
        # These zero initializers consume no RNG, including in the two gate variants.
        self.local_weight = nn.Parameter(torch.zeros(4))
        self.gate_bias = nn.Parameter(torch.zeros(())) if mode in ("global_gate", "gated") else None
        self.gate_weight = nn.Parameter(torch.zeros(10)) if mode == "gated" else None

    @staticmethod
    def mix(local, support, fraction):
        return fraction * local + (1 - fraction) * support

    def forward(self, support, pair_features, pair_present, weights, mean_normals,
                partition_groups, present, variation, override, sweep):
        if variation.shape != (weights.size(0), weights.size(-1)):
            raise ValueError("point_normal_variation must have shape [batch, surface points]")
        roughness = torch.bmm(weights, variation.float().unsqueeze(-1)).squeeze(-1)
        # For unit surface normals, 1-|E[n]| is zero when the attended points all face alike.
        normal_spread = (1 - mean_normals.norm(dim=-1)).clamp(0, 1)
        group_features = torch.stack((roughness, normal_spread), dim=-1)[:, partition_groups]
        group_present = present[:, partition_groups].unsqueeze(-1)
        local = group_features.masked_fill(~group_present, 0)
        mean = local.sum(dim=-2) / group_present.sum(dim=-2).clamp_min(1)
        local_features = torch.cat((mean, local.amax(dim=-2)), dim=-1)
        local_score = (local_features * self.local_weight).sum(dim=-1)

        if override is not None:
            if not 0 <= override <= 1:
                raise ValueError("balance_override must be a local branch fraction in [0, 1]")
            fraction = torch.full_like(support, override)
        elif self.mode == "gated":
            pair_mask = pair_present.unsqueeze(-1)
            pair_mean = (pair_features * pair_mask).sum(dim=-2) / pair_mask.sum(dim=-2).clamp_min(1)
            gate_features = torch.cat((local_features, pair_mean), dim=-1)
            fraction = ((gate_features * self.gate_weight).sum(dim=-1) + self.gate_bias).sigmoid()
        elif self.mode == "global_gate":
            fraction = self.gate_bias.sigmoid().expand_as(support)
        else:
            fraction = torch.full_like(support, {"fixed": .5, "local_only": 1., "support_only": 0.}[self.mode])
        mixed = self.mix(local_score, support, fraction)
        if sweep is None:
            return mixed, fraction
        if not len(sweep) or any(not 0 <= value <= 1 for value in sweep):
            raise ValueError("balance_sweep needs at least one local branch fraction in [0, 1]")
        ratios = support.new_tensor(sweep).reshape(-1, 1, 1)
        return mixed, fraction, self.mix(local_score, support, ratios)


class SharedContactPrior(nn.Module):
    """Estimate contacts for partition scoring, optionally sharing the point scores with Net2."""

    def __init__(self, width, membership, *, decoder=True, triplets=False, dispersion=False, local_normal=False,
                 balance=None):
        super().__init__()
        self.point_key = nn.Linear(width, 16, bias=False)
        self.group_query = nn.Linear(width, 16, bias=False)
        self.decoder_scale = nn.Parameter(torch.zeros(())) if decoder else None
        self.local_normal_scale = nn.Parameter(torch.zeros(())) if local_normal else None
        self.pair_score = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 1, bias=False))
        nn.init.zeros_(self.pair_score[-1].weight)
        if balance is not None and (triplets or dispersion or local_normal or not decoder):
            raise ValueError("Contact balance requires the shared contact prior without other readout variants")
        self.balance = ContactBalance(balance) if balance is not None else None

        # Many partitions contain the same subset of hand units. Pool its surface only once.
        members, inverse = membership.flatten(0, 1).unique(dim=0, return_inverse=True)
        bits = 1 << torch.arange(members.shape[-1], device=members.device)
        self.register_buffer("subset_members", members, persistent=False)
        self.register_buffer("subset_ids", (members.long() * bits).sum(-1), persistent=False)
        self.register_buffer("partition_groups", inverse.reshape(membership.shape[:2]), persistent=False)
        pair_indices = torch.triu_indices(membership.shape[1], membership.shape[1], offset=1)
        self.register_buffer("pair_indices", pair_indices, persistent=False)
        self.triplet_score = None
        if triplets:
            indices = torch.combinations(torch.arange(membership.shape[1]), r=3)
            self.register_buffer("triplet_groups", self.partition_groups[:, indices], persistent=False)
            self.triplet_score = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 1, bias=False))
            nn.init.zeros_(self.triplet_score[-1].weight)
        self.dispersion_score = None
        if dispersion:
            # Keep the control's RNG state (including the subsequent data shuffle).
            self.dispersion_score = nn.utils.skip_init(nn.Linear, 6, 1, bias=False,
                                                       device=self.point_key.weight.device,
                                                       dtype=self.point_key.weight.dtype)
            nn.init.zeros_(self.dispersion_score.weight)

    def point_scores(self, points, group_tokens):
        keys = self.point_key(points)
        queries = self.group_query(group_tokens)
        return (torch.bmm(queries, keys.transpose(1, 2)) * (keys.shape[-1] ** -0.5)).float()

    @staticmethod
    def triplet_features(contacts):
        """Symmetric support-triangle geometry; input positions are COM-relative in object radii."""
        pos, normal, moment = contacts.split(3, dim=-1)
        a, b, c = pos.unbind(-2)
        plane = torch.linalg.cross(b - a, c - a)
        twice_area = plane.norm(dim=-1)
        edges2 = (b - a).square().sum(-1) + (c - b).square().sum(-1) + (a - c).square().sum(-1)
        # Triangle shape ranges from zero for a line to one for an equilateral triangle.
        shape = 2 * (3 ** .5) * twice_area / (edges2 + 1e-6)
        # These signed subareas sum to |plane|^2. Their smallest barycentric
        # coordinate is positive exactly when the projected COM lies in the interior.
        # Soft saturation and a floor also define the margin at degenerate triangles.
        subarea = (torch.linalg.cross(pos, pos.roll(-1, dims=-2)) * plane.unsqueeze(-2)).sum(-1)
        signed = subarea.amin(dim=-1)
        margin = signed / (signed.abs() + plane.square().sum(-1) + 1e-8)
        center = pos.mean(dim=-2)
        height = (center * plane).sum(-1).abs() / (twice_area + 1e-5)
        return torch.stack((twice_area, shape, margin, center.norm(dim=-1), height,
                            normal.mean(-2).norm(dim=-1), moment.mean(-2).norm(dim=-1)), dim=-1)

    def dispersion_features(self, geom, weights, allowed):
        """Mean and maximum subset variance traces for position, normal and normal moment."""
        # Shift the common origin before computing E[|x|²] - |E[x]|² in fp32.
        # One matrix multiply reuses the learned weights without expanding geometry per subset.
        observed = allowed.any(dim=1).unsqueeze(-1)
        center = (geom * observed).sum(1, keepdim=True) / observed.sum(1, keepdim=True).clamp_min(1)
        shifted = geom - center
        squared_norms = shifted.unflatten(-1, (3, 3)).square().sum(-1)
        moments = torch.bmm(weights, torch.cat((shifted, squared_norms), dim=-1))
        means, mean_squares = moments.split((9, 3), dim=-1)
        traces = (mean_squares - means.unflatten(-1, (3, 3)).square().sum(-1)).clamp_min(0)
        counts = allowed.sum(-1, dtype=torch.int32)
        traces = traces.masked_fill((counts <= 1).unsqueeze(-1), 0)
        present = (counts > 0) & self.subset_members.any(-1)
        group_present = present[:, self.partition_groups]
        values = traces[:, self.partition_groups].masked_fill(~group_present.unsqueeze(-1), 0)
        group_mean = values.sum(-2) / group_present.sum(-1, keepdim=True).clamp_min(1)
        return torch.cat((group_mean, values.amax(-2)), dim=-1)

    def partition_correction(self, points, group_tokens, batch, *, use_dispersion=True, use_local_normal=True,
                             balance_override=None, return_balance=False, balance_sweep=None):
        if balance_sweep is not None and not return_balance:
            raise ValueError("balance_sweep requires return_balance=True")
        allowed = batch["surface_subset_mask"].index_select(1, self.subset_ids)
        present = allowed.any(-1)
        if self.balance is not None:
            bits = batch["observed_unit_bits"]
            if bits.shape != (allowed.size(0),):
                raise ValueError("observed_unit_bits must have shape [batch]")
            # The decoder allows the entire surface when a group lacks observations.
            # Such a group provides no observed local geometry or pair evidence here.
            present = present & ((bits[:, None] & self.subset_ids) != 0)
        elif balance_override is not None or return_balance:
            raise ValueError("Balance controls require contact_balance")
        scores = self.point_scores(points, group_tokens)
        if self.local_normal_scale is not None and use_local_normal:
            # Bias Net1's expected contact before the observed subset mask and softmax.
            variation = batch["point_normal_variation"]
            if variation.shape != (scores.size(0), scores.size(-1)):
                raise ValueError("point_normal_variation must have shape [batch, surface points]")
            scores = scores + self.local_normal_scale * variation.float().unsqueeze(1)
        # Empty or padded subsets receive zero weight and contribute to no pair.
        weights = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min).softmax(-1)
        weights = weights.masked_fill(~allowed, 0)
        pos, nrm = batch["cond_pos"].float(), batch["cond_nrm"].float()
        with torch.autocast(device_type=pos.device.type, enabled=False):
            geom = torch.cat((pos, normal_wrench(pos, nrm)), dim=-1)
            representatives = torch.bmm(weights, geom)
            i, j = self.pair_indices
            left_ids, right_ids = self.partition_groups[:, i], self.partition_groups[:, j]
            left, right = representatives[:, left_ids], representatives[:, right_ids]
            lp, ln, lm = left.split(3, dim=-1)
            rp, rn, rm = right.split(3, dim=-1)
            delta = rp - lp
            features = torch.stack((
                delta.norm(dim=-1), ((lp + rp) * .5).norm(dim=-1),
                (ln * rn).sum(-1), ((ln - rn) * delta).sum(-1),
                (ln + rn).norm(dim=-1), (lm + rm).norm(dim=-1),
            ), dim=-1)
        pair_present = present[:, left_ids] & present[:, right_ids]
        evidence = self.pair_score(features).squeeze(-1).float()
        correction = (evidence * pair_present).sum(-1) / pair_present.sum(-1).clamp_min(1)
        if self.balance is not None:
            with torch.autocast(device_type=pos.device.type, enabled=False):
                balance_result = self.balance(
                    correction, features, pair_present, weights,
                    representatives[..., 3:6], self.partition_groups, present,
                    batch["point_normal_variation"], balance_override, balance_sweep)
            return balance_result if return_balance else balance_result[0]
        if self.triplet_score is not None:
            with torch.autocast(device_type=pos.device.type, enabled=False):
                features = self.triplet_features(representatives[:, self.triplet_groups])
            triplet_present = present[:, self.triplet_groups].all(-1)
            evidence = self.triplet_score(features).squeeze(-1).float()
            correction = correction + (evidence * triplet_present).sum(-1) / triplet_present.sum(-1).clamp_min(1)
        if self.dispersion_score is not None and use_dispersion:
            with torch.autocast(device_type=pos.device.type, enabled=False):
                features = self.dispersion_features(geom, weights, allowed)
            correction = correction + self.dispersion_score(features).squeeze(-1).float()
        return correction


class Stage2CondNet(Stage2Net):
    def __init__(self, vocab, d_score=128, wrench_feat="none", use_cond=True,
                 first_partition_context=False, pair_product=False, group_point_gate=False,
                 gravity_support=False, relation_attention=False, net1_group_pairs=False,
                 net1_group_bridge=False, shared_contact_prior=False, net1_contact_mode=None,
                 contact_dispersion=False, contact_local_normal=False, contact_balance=None,
                 first_pair_lookahead=False, **kw):
        super().__init__(vocab, d_score=d_score, **kw)
        self.use_cond = use_cond              # False = 앞 자리 조건 없이 그룹마다 독립 (2×2 비교의 기준선)
        if pair_product and not use_cond:
            raise ValueError("pair_product requires conditioning on the previously selected contacts")
        self.pair_product = pair_product
        relation_dim = d_score + N_REL + (d_score if pair_product else 0)
        self.cond_mlp = nn.Sequential(nn.Linear(relation_dim, d_score), nn.GELU(),
                                      nn.Linear(d_score, d_score))
        self.wrench_feat = wrench_feat
        if wrench_feat == "support":
            nd = wrench_dirs(torch.float32, "cpu").shape[0]
            self.wr_mlp = nn.Sequential(nn.Linear(2 * nd, d_score), nn.GELU(),
                                        nn.Linear(d_score, d_score))
        self.first_partition_context = first_partition_context
        if first_partition_context:
            self.remaining_group_mlp = nn.Sequential(nn.Linear(d_score, d_score), nn.GELU(),
                                                     nn.Linear(d_score, d_score, bias=False))
            nn.init.zeros_(self.remaining_group_mlp[-1].weight)
        self.group_point_gate = nn.Linear(d_score, d_score) if group_point_gate else None
        if self.group_point_gate is not None:
            # Start each point channel at unit scale for every group.
            nn.init.zeros_(self.group_point_gate.weight)
            nn.init.zeros_(self.group_point_gate.bias)
        self.gravity_proj = None
        if gravity_support not in (False, True, "full", "vertical_only"):
            raise ValueError(f"Unknown gravity support mode: {gravity_support!r}")
        self.gravity_vertical_only = gravity_support == "vertical_only"
        if gravity_support:
            self.gravity_proj = nn.Sequential(nn.Linear(8, d_score), nn.GELU(),
                                              nn.Linear(d_score, d_score, bias=False))
            nn.init.zeros_(self.gravity_proj[-1].weight)
        if relation_attention and not use_cond:
            raise ValueError("relation_attention requires conditioning on previous contacts")
        self.relation_attention = nn.Linear(d_score, 1, bias=False) if relation_attention else None
        if self.relation_attention is not None:
            nn.init.zeros_(self.relation_attention.weight)
        if net1_group_bridge and not net1_group_pairs:
            raise ValueError("net1_group_bridge requires net1_group_pairs")
        self.pair_mlp = None
        if net1_group_pairs:
            self.pair_mlp = nn.Sequential(nn.Linear(2 * d_score, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.pair_mlp[-1].weight)
            nn.init.zeros_(self.pair_mlp[-1].bias)
            n_groups = self.member.shape[1]
            self.register_buffer("group_pairs", torch.triu_indices(n_groups, n_groups, offset=1),
                                 persistent=False)
        self.group_bridge = nn.Linear(d_score, d_score, bias=False) if net1_group_bridge else None
        if self.group_bridge is not None:
            nn.init.zeros_(self.group_bridge.weight)
        if net1_contact_mode not in (None, "pair", "triplet"):
            raise ValueError(f"Unknown Net1 contact mode: {net1_contact_mode!r}")
        if net1_contact_mode is not None and shared_contact_prior:
            raise ValueError("Choose a Net1-only contact mode or a shared contact prior")
        if contact_dispersion and not shared_contact_prior:
            raise ValueError("contact_dispersion requires shared_contact_prior")
        if contact_local_normal and not shared_contact_prior:
            raise ValueError("contact_local_normal requires shared_contact_prior")
        if contact_local_normal and contact_dispersion:
            raise ValueError("contact_local_normal and contact_dispersion are mutually exclusive")
        if contact_balance is not None and not shared_contact_prior:
            raise ValueError("contact_balance requires shared_contact_prior")
        self.contact_prior = None
        if shared_contact_prior or net1_contact_mode is not None:
            self.contact_prior = SharedContactPrior(d_score, self.member, decoder=shared_contact_prior,
                                                    triplets=net1_contact_mode == "triplet",
                                                    dispersion=contact_dispersion, local_normal=contact_local_normal,
                                                    balance=contact_balance)
        self.first_pair_lookahead = FirstPairLookahead() if first_pair_lookahead else None

    def add_relation(self, pooled, history, relation):
        """Update the per-candidate context when another selected contact becomes known."""
        if self.relation_attention is None:
            return pooled + relation
        history.append(relation)
        if len(history) == 1:
            return relation
        # Normalize across previous contacts only, separately for each candidate point.
        logits = torch.cat([self.relation_attention(value) for value in history], dim=-1)
        weights = (logits.float().softmax(dim=-1) * len(history)).to(relation.dtype)
        pooled = history[0] * weights[..., :1]
        for j, value in enumerate(history[1:], 1):
            pooled = pooled + value * weights[..., j:j + 1]
        return pooled

    def gravity_term(self, geometry, prefix, dtype):
        """Candidate and prior contacts under unit inward normal forces; +Z is up."""
        if not self.use_cond:
            prefix = prefix[:, :0]
        if self.gravity_vertical_only:
            # Keep the same projection and initial weights while removing torque from both inputs.
            geometry = F.pad(geometry[..., :1], (0, 3))
        selected = prefix.clamp_min(0).unsqueeze(-1).expand(-1, -1, 4)
        previous = geometry.gather(1, selected).masked_fill((prefix < 0).unsqueeze(-1), 0).sum(1)
        inputs = torch.cat((geometry, previous[:, None, :].expand_as(geometry)), dim=-1)
        return self.gravity_proj(inputs.to(dtype))

    def fuse_point_group(self, e_p, group_token):
        """Combine point features [B,P,D] with the current group token [B,D]."""
        if self.group_point_gate is not None:
            scale = 1 + self.group_point_gate(group_token).tanh()
            e_p = e_p * scale[:, None, :]
        return e_p + group_token[:, None, :]

    def group_tokens(self, unit_features, unit_to_group, context=None):
        """Build CAN tokens in contact-decoding order from the selected unit assignments."""
        membership = F.one_hot(unit_to_group.clamp(min=0), 4).to(unit_features.dtype)
        membership = membership * (unit_to_group >= 0)[..., None]
        unit_sum = torch.einsum("bug,buh->bgh", membership, unit_features)
        tokens = self.tok_proj(unit_sum)
        if self.group_bridge is not None:
            if context is None:
                raise ValueError("The Net1 group bridge needs the projected grasp context")
            sizes = membership.sum(dim=1).to(unit_sum.dtype).unsqueeze(-1)
            inputs = torch.cat((unit_sum, context[:, None].expand_as(unit_sum), sizes), dim=-1)
            selected_groups = self.phi_g(inputs)
            residual = self.group_bridge(selected_groups) * (sizes > 0)
            tokens = tokens + residual.to(tokens.dtype)
        if not self.first_partition_context:
            return tokens
        remaining = tokens[:, 1:]
        present = membership[:, :, 1:].any(dim=1)
        # Transform each group separately so regrouping the same units can change the sum.
        context = (self.remaining_group_mlp(remaining) * present[..., None]).sum(dim=1, keepdim=True)
        # Under CUDA autocast the sum accumulates in float32. Keep the decoder
        # in its original dtype, including groups that never use this residual.
        return torch.cat((tokens[:, :1] + context.to(tokens.dtype), remaining), dim=1)

    def partition_logits(self, fu, context, valid=None, *, points=None, batch=None,
                         use_dispersion=True, use_local_normal=True, balance_override=None, return_balance=False,
                         balance_sweep=None):
        """Score partitions from unit features and projected grasp context, optionally masking candidates."""
        T = torch.einsum("cgu,bud->bcgd", self.member.to(fu.dtype), fu)
        ctx = context[:, None, None, :].expand_as(T)
        size = self.gsize.to(fu.dtype)[None, :, :, None].expand(fu.shape[0], -1, -1, -1)
        g = self.phi_g(torch.cat([T, ctx, size], -1))
        g = g * self.gmask.to(fu.dtype)[None, :, :, None]
        logits = self.psi(g.sum(2)).squeeze(-1)
        if self.pair_mlp is not None:
            # Training uses only a few eligible partitions per grasp. Apply the pair MLP to
            # those candidates; inference without a mask computes the entire vocabulary.
            mask = self.gmask
            if valid is not None:
                rows, cols = valid.nonzero(as_tuple=True)
                g, mask = g[rows, cols], mask[cols]
            i, j = self.group_pairs.unbind()
            left, right = g[..., i, :], g[..., j, :]
            pair_inputs = torch.cat((left + right, (left - right).abs()), dim=-1)
            scores = self.pair_mlp(pair_inputs).squeeze(-1)
            delta = (scores * (mask[..., i] * mask[..., j]).to(scores.dtype)).sum(dim=-1)
            if valid is None:
                logits = logits + delta.to(logits.dtype)
            else:
                logits = logits.index_put((rows, cols), logits[rows, cols] + delta.to(logits.dtype))
        if self.contact_prior is not None:
            if points is None or batch is None:
                raise ValueError("Shared contact prior needs surface observations; use partition_scores_from_observations")
            unit_sums = torch.matmul(self.contact_prior.subset_members.to(fu.dtype), fu)
            group_tokens = self.tok_proj(unit_sums)
            correction = self.contact_prior.partition_correction(
                points, group_tokens, batch, use_dispersion=use_dispersion, use_local_normal=use_local_normal,
                balance_override=balance_override, return_balance=return_balance, balance_sweep=balance_sweep)
            if return_balance:
                if balance_sweep is not None:
                    correction, fraction, sweep_corrections = correction
                    sweep_logits = logits + sweep_corrections.to(logits.dtype)
                    if valid is not None:
                        sweep_logits = sweep_logits.masked_fill(~valid, float("-inf"))
                else:
                    correction, fraction = correction
            logits = logits + correction.to(logits.dtype)
        elif balance_override is not None or return_balance or balance_sweep is not None:
            raise ValueError("Balance controls require contact_balance")
        if valid is not None:
            logits = logits.masked_fill(~valid, float("-inf"))
        if balance_sweep is not None:
            return logits, fraction, sweep_logits
        return (logits, fraction) if return_balance else logits

    def partition_scores_from_observations(self, batch, valid=None, *, use_dispersion=True, use_local_normal=True,
                                          balance_override=None, return_balance=False, balance_sweep=None):
        """Optionally return local fractions [B,C] and logits for an override sweep [num_fractions,B,C]."""
        x, h = self.encode(batch)
        fu = self.phi_u(x[:, self.n_patch:self.n_patch + N_UNIT])
        points = self.point_embeddings(x, batch) if self.contact_prior is not None else None
        return self.partition_logits(fu, self.ctx_proj(h), valid, points=points, batch=batch,
                                     use_dispersion=use_dispersion, use_local_normal=use_local_normal,
                                     balance_override=balance_override, return_balance=return_balance,
                                     balance_sweep=balance_sweep)

    def point_embeddings(self, x, batch):
        if "point_patch3" in batch:
            xs = x[:, :self.n_patch]
            i3, w3 = batch["point_patch3"], batch["point_patch3_w"].to(x.dtype)
            xp = sum(torch.gather(xs, 1, i3[..., j, None].expand(-1, -1, x.shape[-1]))
                     * w3[..., j, None] for j in range(i3.shape[-1]))
        else:
            xp = torch.gather(x[:, :self.n_patch], 1,
                              batch["point_patch"][..., None].expand(-1, -1, x.shape[-1]))
        return self.pt_mlp(torch.cat([xp, batch["point_feat"]], -1))

    def decoder_embeddings(self, batch):
        """Embed an already selected partition without evaluating Net1 or any other partition."""
        x, h = self.encode(batch)
        fu = self.phi_u(x[:, self.n_patch:self.n_patch + N_UNIT])
        return self.point_embeddings(x, batch), self.group_tokens(fu, batch["cond_ug"], self.ctx_proj(h))

    # ── 공통 부분: 몸통 → net1 출력, 점 임베딩, 그룹 토큰 (규칙 순서) ──
    def embed(self, batch):
        x, h = self.encode(batch)
        fu = self.phi_u(x[:, self.n_patch:self.n_patch + N_UNIT])
        context = self.ctx_proj(h)
        valid = None
        if self.pair_mlp is not None and "valid_n3" in batch and "valid_n4" in batch:
            valid = batch["valid_n3"] | batch["valid_n4"]
        e_p = self.point_embeddings(x, batch)
        logits = self.partition_logits(fu, context, valid, points=e_p, batch=batch)
        reg = self.reg_head(h)
        Tg = self.group_tokens(fu, batch["cond_ug"], context)               # [B,4,ds]
        return logits, reg, e_p, Tg

    def phi(self, e_p, pos, nrm, q):
        """앞 자리 점 q [B] 하나가 모든 점 p 에 주는 조건 φ([e_q, rel(p,q)]) → [B,P,ds]."""
        ar = torch.arange(e_p.shape[0], device=e_p.device)
        q = q.clamp(min=0)
        dpos = pos - pos[ar, q][:, None]
        rel = torch.cat([dpos, dpos.norm(dim=-1, keepdim=True),
                         (nrm * nrm[ar, q][:, None]).sum(-1, keepdim=True)], -1)
        eq = e_p[ar, q][:, None].expand(-1, e_p.shape[1], -1)
        features = [eq, rel.to(eq.dtype)]
        if self.pair_product:
            features.append(eq * e_p)
        return self.cond_mlp(torch.cat(features, dim=-1))

    def wrench_proj(self, batch):
        """후보점 방향값 d·w_p [B,P,|D|] (파지당 1회)."""
        pos, nrm = batch["cond_pos"], batch["cond_nrm"]
        D = wrench_dirs(pos.dtype, pos.device)
        return normal_wrench(pos, nrm) @ D.T

    def support_term(self, proj, h, e_p):
        """ψ([h_k(d) ; d·w_p]) [B,P,ds].  proj [B,P,|D|], h [B,|D|] (앞 자리 지지 함수)."""
        hb = h[:, None].expand(-1, proj.shape[1], -1)
        return self.wr_mlp(torch.cat([hb, proj], -1).to(e_p.dtype))

    def support_update(self, h, proj, q):
        """앞 자리에 점 q [B] 가 추가될 때 지지 함수 갱신: h ← max(h, d·w_q)."""
        ar = torch.arange(proj.shape[0], device=proj.device)
        return torch.maximum(h, proj[ar, q.clamp(min=0)])

    def chain_scores(self, e_p, Tg, batch, prefix, k_from=0, k_to=4):
        """앞 자리 prefix를 차례로 읽어 현재 그룹에서 유효한 점의 점수를 반환한다.

        그룹 수를 넘는 행은 마스크를 전부 열어 NaN 기울기를 막는다 (손실에서는 0 으로 뺀다).
        """
        pos, nrm, mask, n_g = batch["cond_pos"], batch["cond_nrm"], batch["cond_mask"], batch["cond_n"]
        cum = torch.zeros_like(e_p)
        relations = []
        geometry = gravity_geometry(pos, nrm) if self.gravity_proj is not None else None
        sup = self.wrench_feat == "support"
        if sup:
            proj = self.wrench_proj(batch)
            h = torch.zeros(proj.shape[0], proj.shape[2], dtype=proj.dtype, device=proj.device)
        prior = None
        if self.contact_prior is not None and self.contact_prior.decoder_scale is not None and k_to > 1:
            prior = self.contact_prior.point_scores(e_p, Tg[:, 1:k_to]) * self.contact_prior.decoder_scale
        for k in range(k_to):
            if k > 0 and self.use_cond:
                relation = self.phi(e_p, pos, nrm, prefix[:, k - 1])
                cum = self.add_relation(cum, relations, relation)
                if sup:
                    h = self.support_update(h, proj, prefix[:, k - 1])
            if k < k_from:
                continue
            rows = n_g > k
            if not rows.any():
                break
            z = self.fuse_point_group(e_p, Tg[:, k]) + cum
            if sup:
                z = z + self.support_term(proj, h, e_p)
            if geometry is not None:
                z = z + self.gravity_term(geometry, prefix[:, :k], e_p.dtype)
            lg = self.sc_mlp(z).squeeze(-1).float()
            if k == 0 and self.first_pair_lookahead is not None:
                # Training cond_mask may contain injected GT anchors. Only an explicitly
                # observation-derived second region is available to the first decision.
                observed = batch["lookahead_second_mask"] & (n_g > 1)[:, None]
                lg = lg + self.first_pair_lookahead(pos, nrm, observed)
            if prior is not None and k > 0:
                lg = lg + prior[:, k - 1]
            mk = mask[:, k] | (~rows)[:, None]
            yield k, rows, lg.masked_fill(~mk, float("-inf"))

    def chain_logits(self, e_p, Tg, batch, prefix, k_from=0, k_to=4):
        for k, rows, scores in self.chain_scores(e_p, Tg, batch, prefix, k_from, k_to):
            yield k, rows, scores.log_softmax(-1)

    def chain_logp(self, e_p, Tg, batch, prefix, target, k_from=0):
        """Σ_k log P_k(target_k | prefix_<k) [B] (그룹 수까지)."""
        total = e_p.new_zeros(e_p.shape[0], dtype=torch.float32)
        for k, rows, logp in self.chain_logits(e_p, Tg, batch, prefix, k_from):
            v = logp.gather(1, target[:, k:k + 1].clamp(min=0))[:, 0]
            total = total + torch.where(rows, v, torch.zeros_like(v))
        return total

    def forward(self, batch):
        logits, reg, e_p, Tg = self.embed(batch)
        return logits, reg, e_p, Tg


def stage2_cond_loss(model, out, batch, hm_weight=1.0, noise_weight=0.5, far_weight=0.0):
    logits, reg, e_p, Tg = out
    total, metrics = stage1_loss(logits, reg, None, batch)
    n_g, K = batch["cond_n"], batch["cond_k"]
    tgt = batch["cond_tgt"]                                               # [B,MAX_K,4]
    B = tgt.shape[0]
    ar = torch.arange(B, device=tgt.device)

    # ① 기본: 정답 벌들의 확률 합  −log Σ_m P(G_m)
    lps = []
    for m in range(tgt.shape[1]):
        if not (K > m).any():
            break
        lp = model.chain_logp(e_p, Tg, batch, tgt[:, m], tgt[:, m])
        lps.append(torch.where(K > m, lp, torch.full_like(lp, float("-inf"))))
    # 그룹 수로 나눠 기존 net2(그룹 평균 교차 엔트로피)와 net1 손실 대비 비중을 맞춘다
    l_main = -torch.logsumexp(torch.stack(lps, 1), 1) / n_g.float()       # [B]
    loss_hm = l_main.mean()
    metrics["hm_main"] = float(l_main.mean())
    metrics["cnt_hm"] = B

    # ② 작은 흔들림: 흔들린 앞 자리 + 원래 짝 (첫 자리 항 없음)
    on = batch["cond_noise_on"].any(-1)
    if noise_weight > 0 and on.any():
        orig = tgt[ar, batch["cond_noise_m"]]
        lp = model.chain_logp(e_p, Tg, batch, batch["cond_noise"], orig, k_from=1)
        l_noise = -(lp / (n_g - 1).clamp(min=1).float())[on].mean()
        loss_hm = loss_hm + noise_weight * l_noise
        metrics["hm_noise"] = float(l_noise)

    # ③ 먼 첫 자리: 그 조합 자신의 앞 자리 + 짝 (첫 자리 항 없음)
    fon = batch["cond_far_on"]
    if far_weight > 0 and fon.any():
        far = batch["cond_far"]
        lp = model.chain_logp(e_p, Tg, batch, far, far, k_from=1)
        l_far = -(lp / (n_g - 1).clamp(min=1).float())[fon].mean()
        loss_hm = loss_hm + far_weight * l_far
        metrics["hm_far"] = float(l_far)

    total = total + hm_weight * loss_hm
    return total, metrics


@torch.no_grad()
def eval_metrics(model, out, batch):
    """검증 지표 (정답 첫 벌 기준):
      tf_top8_g{k} : 앞 자리에 정답을 넣었을 때 그룹 k 의 정답이 상위 8 안
      gr_hit_g{k}  : 탐욕 디코딩(앞 자리 = 모델 1등)에서 그룹 k 1등이 어느 정답 벌의 그 자리와 같음
    반환: {이름: (값, 표본 수)}, 탐욕 조합 [B,4]
    """
    _, _, e_p, Tg = out
    tgt_all, K = batch["cond_tgt"], batch["cond_k"]
    tgt = tgt_all[:, 0]
    res = {}
    for k, rows, logp in model.chain_logits(e_p, Tg, batch, tgt):
        top8 = logp.topk(8, -1).indices
        res[f"tf_top8_g{k}"] = (float((top8 == tgt[:, k:k + 1]).any(-1)[rows].float().mean()), int(rows.sum()))
    greedy = torch.full_like(tgt, -1)
    for k, rows, scores in model.chain_scores(e_p, Tg, batch, greedy):
        greedy[:, k] = scores.argmax(-1)
        valid_m = torch.arange(tgt_all.shape[1], device=K.device)[None] < K[:, None]
        hit = ((tgt_all[:, :, k] == greedy[:, k:k + 1]) & valid_m).any(-1)
        res[f"gr_hit_g{k}"] = (float(hit[rows].float().mean()), int(rows.sum()))
    return res, greedy
