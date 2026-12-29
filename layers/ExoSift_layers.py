"""Target encoding and covariate response layers for ExoSift."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_positions(count, width):
    """Return sinusoidal position coordinates with shape [1, count, width]."""
    position = torch.arange(count, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        -math.log(10000.0)
        * torch.arange(0, width, 2, dtype=torch.float32) / float(width))
    coordinates = torch.zeros(count, width, dtype=torch.float32)
    coordinates[:, 0::2] = torch.sin(position * div_term)
    if width > 1:
        coordinates[:, 1::2] = torch.cos(
            position * div_term[:coordinates[:, 1::2].shape[1]])
    return coordinates.unsqueeze(0)


class ConvFFN(nn.Module):
    """Position-wise feed-forward network implemented with pointwise Conv1d layers."""

    def __init__(self, d_model, d_ff, dropout, activation='gelu'):
        super(ConvFFN, self).__init__()
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.activation = {'gelu': nn.GELU, 'relu': nn.ReLU}[activation]()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)

    def forward(self, x):
        # x: [B, L, D]
        x = self.conv1(x.transpose(1, 2))
        x = self.dropout(self.activation(x))
        return self.conv2(x).transpose(1, 2)


class EncoderLayer(nn.Module):
    """Post-norm self-attention encoder layer with a position-wise feed-forward network."""

    def __init__(self, d_model, n_heads, d_ff, dropout, activation='gelu'):
        super(EncoderLayer, self).__init__()
        reference_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, dropout=dropout, activation=activation,
            batch_first=True, norm_first=False)
        self.self_attn = reference_layer.self_attn
        self.norm1 = reference_layer.norm1
        self.norm2 = reference_layer.norm2
        self.dropout1 = reference_layer.dropout1
        self.dropout2 = reference_layer.dropout2

        # Keep Transformer initialization while using the Conv1d FFN layout.
        with torch.random.fork_rng(devices=[]):
            self.ffn = ConvFFN(d_model, d_ff, dropout, activation)
        with torch.no_grad():
            self.ffn.conv1.weight.copy_(reference_layer.linear1.weight.unsqueeze(-1))
            self.ffn.conv1.bias.copy_(reference_layer.linear1.bias)
            self.ffn.conv2.weight.copy_(reference_layer.linear2.weight.unsqueeze(-1))
            self.ffn.conv2.bias.copy_(reference_layer.linear2.bias)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        del is_causal
        # src: [B, L, D]; src_mask broadcasts over heads as an additive mask.
        attended = self.self_attn(
            src,
            src,
            src,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=False,
        )[0]
        src = self.norm1(src + self.dropout1(attended))
        return self.norm2(src + self.dropout2(self.ffn(src)))


def sparsemax(logits):
    """Project scores onto the probability simplex along the last axis."""
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    ordered = shifted.sort(dim=-1, descending=True).values
    rank = torch.arange(1, logits.shape[-1] + 1, device=logits.device)
    if ordered.is_cuda and torch.are_deterministic_algorithms_enabled():
        # CUDA cumsum is unavailable under strict determinism in PyTorch 2.3.
        prefix_mask = rank[:, None] <= rank[None, :]
        prefix_sum = ordered @ prefix_mask.to(ordered.dtype)
    else:
        prefix_sum = ordered.cumsum(dim=-1)
    support_size = (1 + rank * ordered > prefix_sum).sum(dim=-1, keepdim=True)
    threshold = (prefix_sum.gather(-1, support_size - 1) - 1) / support_size
    return (shifted - threshold).clamp_min(0)


class CovariateResponse(nn.Module):
    """Select historical sources and condition their pooled features on each forecast state."""

    def __init__(self, configs):
        super(CovariateResponse, self).__init__()
        self.patch_len = configs.patch_len
        self.num_covariates = configs.enc_in - 1
        d_model = configs.d_model
        history_patches = configs.seq_len // self.patch_len
        future_patches = configs.pred_len // self.patch_len

        # Source embedding and lag-specific relation
        self.patch_embedding = nn.Linear(self.patch_len, d_model, bias=False)
        self.covariate_embedding = nn.Embedding(self.num_covariates, d_model)
        self.relation = nn.Sequential(
            nn.Linear(2 * d_model, d_model, bias=False),
            nn.GELU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        self.lag_projection = nn.Linear(d_model, history_patches + future_patches - 1, bias=False)
        lag_indices = torch.arange(future_patches)[:, None] + torch.arange(history_patches).flip(0)
        self.register_buffer('lag_indices', lag_indices.repeat(1, self.num_covariates))

        # Future-conditioned response
        self.query_projection = nn.Linear(d_model, d_model, bias=False)
        self.value_projection = nn.Linear(d_model, self.patch_len, bias=False)

    def source_selection(self, sources, history_states):
        # Match each variable's patches to the same historical target positions.
        history = history_states.detach().repeat(1, self.num_covariates, 1)
        keys = self.relation(torch.cat([sources, history], dim=-1))
        scores = self.lag_projection(keys).transpose(1, 2)
        scores = scores.gather(1, self.lag_indices.expand(sources.size(0), -1, -1))
        logits = torch.cat([scores, torch.ones_like(scores[..., :1])], dim=-1)
        return logits, sparsemax(logits)

    def forward(self, covariates, history_states, query_states, return_values=False):
        # [B, L, C] -> [B, C, M, P] -> [B, C*M, D]
        patches = covariates.transpose(1, 2).unfold(-1, self.patch_len, self.patch_len)
        sources = self.patch_embedding(patches) + self.covariate_embedding.weight[:, None, :]
        sources = F.gelu(sources).flatten(1, 2)

        # Preserve the mass assigned to NULL by leaving the real weights unnormalized.
        logits, route = self.source_selection(sources, history_states)
        weights = route[..., :-1]
        context = torch.matmul(weights, sources)  # [B, F, D]
        gate = 1 + torch.tanh(self.query_projection(query_states.detach()))
        delta = self.value_projection(context * gate)  # [B, F, P]

        # Only the training objective needs individual response endpoints.
        values = None
        if return_values:
            closed = weights.eq(0).all(dim=-1, keepdim=True)
            source = sources[:, None]
            source = torch.where(closed.unsqueeze(-1), source.detach(), source)
            values = self.value_projection(source * gate.unsqueeze(2))
        return delta, logits, route, values


@torch.no_grad()
def refine_route(route, values, residual):
    """Refine route weights locally; the final vertex represents keeping Base."""
    delta = (route[..., None] * values).sum(-2)
    direction = values - delta.unsqueeze(-2)
    slope = ((residual - delta).unsqueeze(-2) * direction).mean(-1)
    energy = direction.square().mean(-1)
    step_size = (slope / torch.where(energy > 0, energy, 1.)).clamp(0, 1)
    improvement = step_size * (2 * slope - step_size * energy)
    # Average exact ties without preferring a source order or recency.
    best_sources = improvement == improvement.amax(-1, keepdim=True)
    moved_weight = best_sources * step_size / best_sources.sum(-1, keepdim=True)
    return (1 - moved_weight.sum(-1, keepdim=True)).clamp_min(0) * route + moved_weight


@torch.no_grad()
def route_target(base, target, candidate_route, values):
    """Assign NULL when the candidate does not improve patch MSE."""
    padded_values = F.pad(values, (0, 0, 0, 1))
    delta = (candidate_route[..., None] * padded_values).sum(-2)
    residual = (target - base).reshape_as(delta)
    gain = (delta * (2 * residual - delta)).mean(-1, keepdim=True)
    null_route = torch.zeros_like(candidate_route)
    null_route[..., -1] = 1
    refined_route = refine_route(candidate_route, padded_values, residual)
    return torch.where(gain > 0, refined_route, null_route)


def relation_loss(logits, target_route, projection=sparsemax, margin=1.0):
    """Compute the cost-augmented sparsemax loss for router supervision."""
    target_route = target_route.detach()
    rejected = target_route[..., :-1].eq(0).all(-1, keepdim=True)
    scores = logits + margin * rejected * (1 - target_route)
    current_route = projection(scores.detach())
    return ((current_route - target_route)
            * (scores - 0.5 * (current_route + target_route))).sum(-1).mean()
