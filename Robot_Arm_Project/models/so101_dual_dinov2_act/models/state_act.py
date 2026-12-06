"""
[Stage 4] 14차원 저차원 상태 기반 경량 State-ACT 정책 (Perception-Policy 정보 병목 분리)
========================================================================================
600개의 원본 이미지 패치를 차단하고, 최근 history_len(기본 4) 프레임의 14차원 상태:
  [qpos_norm (6) | p_vis_L, u_L, v_L, area_L (4) | p_vis_R, u_R, v_R, area_R (4)]
만을 입력받아 미래 chunk_size(기본 100) 스텝의 6축 관절 목표 궤적을 예측하는 CVAE-Transformer입니다.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_pos_embed(seq_len: int, dim: int, device: torch.device) -> torch.Tensor:
    pe = torch.zeros(seq_len, dim, device=device)
    pos = torch.arange(0, seq_len, dtype=torch.float32, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe  # (seq_len, dim)


class StateACTPolicy(nn.Module):
    """4 x 14-D 상태 히스토리 -> (chunk_size, 6) 관절 궤적 CVAE-Transformer."""

    def __init__(
        self,
        state_dim: int = 14,
        action_dim: int = 6,
        history_len: int = 4,
        chunk_size: int = 100,
        hidden_dim: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 1024,
        latent_dim: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.history_len = history_len
        self.chunk_size = chunk_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # CVAE Posterior Encoder (학습 시 미래 액션 시퀀스 -> 잠재변수 z)
        self.cls_embed = nn.Embedding(1, hidden_dim)
        self.cvae_state_proj = nn.Linear(state_dim, hidden_dim)
        self.cvae_action_proj = nn.Linear(action_dim, hidden_dim)
        cvae_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.cvae_encoder = nn.TransformerEncoder(cvae_layer, num_layers=3)
        self.latent_proj = nn.Linear(hidden_dim, latent_dim * 2)

        # Policy Encoder (잠재 z + 4프레임 상태 히스토리)
        self.latent_out_proj = nn.Linear(latent_dim, hidden_dim)
        self.state_in_proj = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.hist_pos_embed = nn.Parameter(torch.randn(1, history_len + 1, hidden_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers)

        # Policy Decoder (100개 액션 쿼리)
        self.query_embed = nn.Parameter(torch.randn(1, chunk_size, hidden_dim) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def encode_latent(self, state_curr: torch.Tensor, actions: torch.Tensor, is_pad: torch.Tensor):
        bs = state_curr.shape[0]
        device = state_curr.device
        cls_tok = self.cls_embed.weight.unsqueeze(0).expand(bs, 1, -1)
        st_tok = self.cvae_state_proj(state_curr).unsqueeze(1)
        act_tok = self.cvae_action_proj(actions)  # (B, chunk, D)
        seq = torch.cat([cls_tok, st_tok, act_tok], dim=1)
        pos = sinusoidal_pos_embed(seq.shape[1], self.hidden_dim, device).unsqueeze(0)
        seq = seq + pos

        pad_prefix = torch.zeros((bs, 2), dtype=torch.bool, device=device)
        src_key_padding_mask = torch.cat([pad_prefix, is_pad], dim=1)
        out = self.cvae_encoder(seq, src_key_padding_mask=src_key_padding_mask)
        stats = self.latent_proj(out[:, 0])
        mu = stats[:, : self.latent_dim]
        logvar = stats[:, self.latent_dim :]
        return mu, logvar

    def forward(
        self,
        state_hist: torch.Tensor,
        actions: torch.Tensor = None,
        is_pad: torch.Tensor = None,
    ):
        """
        Args:
            state_hist: (B, history_len, 14)
            actions:    (B, chunk_size, 6) or None
            is_pad:     (B, chunk_size) bool or None
        """
        bs = state_hist.shape[0]
        device = state_hist.device

        if actions is not None and is_pad is not None:
            mu, logvar = self.encode_latent(state_hist[:, -1], actions, is_pad)
            std = torch.exp(0.5 * logvar)
            z = mu + torch.randn_like(std) * std
        else:
            mu = torch.zeros((bs, self.latent_dim), device=device)
            logvar = torch.zeros((bs, self.latent_dim), device=device)
            z = mu

        z_tok = self.latent_out_proj(z).unsqueeze(1)  # (B, 1, D)
        hist_tok = self.state_in_proj(state_hist)     # (B, H, D)
        enc_in = torch.cat([z_tok, hist_tok], dim=1) + self.hist_pos_embed
        memory = self.encoder(enc_in)                 # (B, H+1, D)

        tgt = self.query_embed.expand(bs, -1, -1)
        dec_out = self.decoder(tgt, memory)           # (B, chunk, D)
        a_hat = self.action_head(dec_out)             # (B, chunk, 6)
        return a_hat, (mu, logvar)
