"""ExoSift: Selective Utilization of Historical Covariates for Electricity Price Forecasting."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.ExoSift_layers import (
    CovariateResponse,
    EncoderLayer,
    relation_loss,
    route_target,
    sinusoidal_positions,
    sparsemax,
)


class Model(nn.Module):
    """Forecast the last channel of [B, seq_len, C] as [B, pred_len, 1]."""

    def __init__(self, configs):
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.patch_len = configs.patch_len
        if self.enc_in < 2:
            raise ValueError("ExoSift requires at least one historical covariate.")
        if min(self.seq_len, self.pred_len, self.patch_len) <= 0:
            raise ValueError("History, horizon and patch lengths must be positive.")
        if self.seq_len % self.patch_len or self.pred_len % self.patch_len:
            raise ValueError("patch_len must divide seq_len and pred_len.")
        self.history_patches = self.seq_len // self.patch_len
        self.future_patches = self.pred_len // self.patch_len

        width = configs.d_model
        # Target branch
        self.target_embedding = nn.Linear(self.patch_len, width, bias=False)
        history_position = sinusoidal_positions(self.history_patches, width).flip(1)
        history_position[..., 0::2].neg_()
        self.register_buffer('history_position', history_position)
        self.target_encoder = nn.TransformerEncoder(
            EncoderLayer(
                width, configs.n_heads, configs.d_ff, configs.dropout,
                activation=configs.activation,
            ),
            configs.e_layers,
            norm=None,
            enable_nested_tensor=False,
        )
        initial_future_queries = sinusoidal_positions(self.future_patches + 1, width)
        self.register_buffer('future_position', initial_future_queries[:, 1:].clone())
        self.shared_mask = nn.Parameter(torch.zeros(1, 1, width))
        self.future_decoder = nn.Linear(width, self.patch_len)
        total_patches = self.history_patches + self.future_patches
        # History reads history. Future queries also read their own and earlier slots.
        blocked = torch.triu(
            torch.ones(total_patches, total_patches, dtype=torch.bool), diagonal=1)
        blocked[:self.history_patches, :self.history_patches] = False
        self.register_buffer('blocked_mask', blocked, persistent=False)
        self.covariate_response = CovariateResponse(configs)
        self.route_margin = float(getattr(configs, 'route_margin', 1.0))
        self.relation_weight = float(getattr(configs, 'relation_weight', 1.0))

    def forecast(self, x_enc):
        return self.forecast_components(x_enc, return_values=False)[1]

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None, *,
                return_training_outputs=False):
        if return_training_outputs:
            return self.forecast_components(x_enc)
        return self.forecast(x_enc)

    def forecast_components(self, x_enc, return_values=True):
        """Return Base, Full, relation scores, weights and optional training endpoints."""
        target = x_enc[..., -1:]
        means = target.mean(1, keepdim=True).detach()
        stdev = target.var(1, keepdim=True, unbiased=False).sqrt().clamp_min(1e-5).detach()
        dec_out, history_states, query_states = self.encode_target((target - means) / stdev)
        base = dec_out * stdev + means

        # Covariate embedding and fusion
        covariates = x_enc[..., :-1]
        covariate_means = covariates.mean(1, keepdim=True).detach()
        covariate_var = covariates.var(1, unbiased=False, keepdim=True)
        covariates = (covariates - covariate_means) / (covariate_var + 1e-5).sqrt().detach()
        delta, logits, route, values = self.covariate_response(
            covariates, history_states, query_states, return_values=return_values
        )

        blocks = self._blocks(base.detach())
        prediction = (dec_out.detach().reshape_as(delta) + delta) * stdev + means
        closed = route[..., :-1].eq(0).all(dim=-1, keepdim=True)
        full = self._unblock(torch.where(closed, blocks, prediction))
        if return_values:
            values = values * stdev.unsqueeze(-1)
        return base, full, logits, route, values

    def _blocks(self, x):
        return x.reshape(x.size(0), self.future_patches, self.patch_len)

    def _unblock(self, x):
        return x.flatten(1).unsqueeze(-1)

    def training_loss(self, outputs, target):
        """Train the target with MAE and the covariate branch with MSE and relation loss."""
        base, full, logits, route, values = outputs
        aux_loss = F.l1_loss(base, target)

        # Retry closed patches without NULL for supervision only.
        with torch.no_grad():
            closed = route[..., :-1].eq(0).all(dim=-1, keepdim=True)
            trial_weights = sparsemax(logits[..., :-1])
            candidate = torch.where(closed, F.pad(trial_weights, (0, 1)), route)
            target_route = route_target(self._blocks(base), self._blocks(target), candidate, values)

        change = (trial_weights.unsqueeze(-1) * values).sum(dim=2)
        trial = self._blocks(base.detach()) + change
        prediction = torch.where(closed, trial, self._blocks(full))
        mse_loss = F.mse_loss(self._unblock(prediction), target)
        rel_loss = relation_loss(logits, target_route, margin=self.route_margin)
        return aux_loss + mse_loss + self.relation_weight * rel_loss

    def encode_target(self, target):
        """Encode normalized price history and the learned future queries."""
        patches = target.transpose(1, 2).unfold(-1, self.patch_len, self.patch_len).squeeze(1)
        history_states = self.target_embedding(patches) + self.history_position
        future_queries = (self.future_position + self.shared_mask).expand(
            target.shape[0], -1, -1)
        tokens = torch.cat([history_states, future_queries], dim=1)

        blocked = self.blocked_mask.to(tokens.device)
        attention_mask = torch.zeros(
            blocked.shape, dtype=tokens.dtype, device=tokens.device,
        ).masked_fill(blocked, -torch.inf)
        enc_out = self.target_encoder(tokens, mask=attention_mask)
        history_states = enc_out[:, :self.history_patches]
        future_states = enc_out[:, self.history_patches:]
        dec_out = self.future_decoder(future_states)
        dec_out = dec_out.reshape(target.shape[0], -1, 1)
        return dec_out, history_states, future_states.detach()
