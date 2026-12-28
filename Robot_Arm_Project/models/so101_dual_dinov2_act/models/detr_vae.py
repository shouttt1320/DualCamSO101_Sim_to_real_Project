"""양안(Dual Eyes) 카메라 및 DINOv2 백본 기반 ACT (DETR-VAE) 아키텍처."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .backbone import build_backbone
from .transformer import build_transformer, TransformerEncoder, TransformerEncoderLayer


def reparametrize(mu, logvar):
    std = logvar.div(2).exp()
    eps = torch.randn_like(std)
    return mu + eps * std


def get_sinusoid_encoding_table(n_position, d_hid):
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.zeros((n_position, d_hid))
    for i in range(n_position):
        sinusoid_table[i, 0::2] = np.sin(get_position_angle_vec(i)[0::2])
        sinusoid_table[i, 1::2] = np.cos(get_position_angle_vec(i)[1::2])
    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


def kl_divergence(mu, logvar):
    mu = mu.float()
    logvar = logvar.float()
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)
    return total_kld, dimension_wise_kld, mean_kld


class DETRVAE(nn.Module):
    """양안 카메라 및 DINOv2 기반 SO-101 (6-DOF) 액션 청킹 CVAE 트랜스포머 모델."""

    def __init__(
        self,
        backbone: nn.Module,
        transformer: nn.Module,
        encoder: nn.Module,
        state_dim: int = 6,
        num_queries: int = 50,
        camera_names: list = None,
        latent_dim: int = 32,
        use_cube_aux: bool = True,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.num_queries = num_queries
        self.camera_names = camera_names or ["cam_left", "cam_right"]
        self.transformer = transformer
        self.encoder = encoder
        self.latent_dim = latent_dim
        self.use_cube_aux = bool(use_cube_aux)

        hidden_dim = transformer.d_model

        # 액션 및 패딩 예측 헤드 (6차원 관절)
        self.action_head = nn.Linear(hidden_dim, state_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        # 이미지 백본 투영 (num_channels -> hidden_dim 512) 및 6차원 로봇 상태 투영
        self.input_proj = nn.Conv2d(backbone.num_channels, hidden_dim, kernel_size=1)
        self.backbone = backbone
        self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)

        if self.use_cube_aux:
            # 보조 헤드 (v4): 동결 백본 특징(num_channels)에 직결하여 시뮬 배경 과적합 차단
            self.cube_heatmap_head = nn.Conv2d(backbone.num_channels, 1, kernel_size=1)
            # Spatial Softmax 온도 파라미터 beta (초기값 1.5, softplus로 양수 보장)
            self.heatmap_temp_raw = nn.Parameter(torch.tensor(math.log(math.exp(1.5) - 1.0), dtype=torch.float32))
            # 큐브 요약 토큰용 좌표/보임 투영 MLP ([p_vis, u, v] -> hidden_dim, 마지막 층 0 초기화)
            self.cube_coord_proj = nn.Sequential(
                nn.Linear(3, hidden_dim // 4),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim // 4, hidden_dim),
            )
            nn.init.zeros_(self.cube_coord_proj[-1].weight)
            nn.init.zeros_(self.cube_coord_proj[-1].bias)
            num_extra = len(self.camera_names)
        else:
            self.cube_heatmap_head = None
            self.heatmap_temp_raw = None
            self.cube_coord_proj = None
            num_extra = 0
        self.last_aux = None

        # CVAE 인코더 파라미터
        self.cls_embed = nn.Embedding(1, hidden_dim)
        self.encoder_action_proj = nn.Linear(state_dim, hidden_dim)
        self.encoder_joint_proj = nn.Linear(state_dim, hidden_dim)
        self.latent_proj = nn.Linear(hidden_dim, latent_dim * 2)
        self.register_buffer("pos_table", get_sinusoid_encoding_table(1 + 1 + num_queries, hidden_dim))

        # 디코더 잠재 변수 / 로봇 상태 / (선택적) 카메라별 큐브 요약 토큰 위치 임베딩
        self.latent_out_proj = nn.Linear(latent_dim, hidden_dim)
        self.additional_pos_embed = nn.Embedding(2 + num_extra, hidden_dim)
        if self.use_cube_aux and num_extra > 0:
            with torch.no_grad():
                self.additional_pos_embed.weight[2:].zero_()

    def forward(self, qpos, image, actions=None, is_pad=None, patch_mask=None, gt_vis_per_cam=None):
        """
        qpos: (bs, 6)
        image: (bs, num_cam, 3, H, W)
        actions: (bs, chunk_size, 6) - 학습 시에만 제공
        is_pad: (bs, chunk_size) - 마스크
        patch_mask: (bs, num_cam, H_p, W_p) bool - True인 배경 패치 토큰 마스킹 (학습 전용)
        gt_vis_per_cam: (bs, num_cam) float - 카메라별 큐브 보임 정답 (학습 시 오탐 대비 주입용)
        """
        is_training = actions is not None
        bs = qpos.shape[0]
        device = qpos.device

        # 1. CVAE 인코더 (학습 시: 액션 시퀀스를 잠재 변수 z로 압축 / 추론 시: z=0)
        if is_training:
            action_embed = self.encoder_action_proj(actions)
            qpos_embed = self.encoder_joint_proj(qpos).unsqueeze(1)
            cls_embed = self.cls_embed.weight.unsqueeze(0).repeat(bs, 1, 1)

            encoder_input = torch.cat([cls_embed, qpos_embed, action_embed], axis=1)
            encoder_input = encoder_input.permute(1, 0, 2)

            cls_joint_is_pad = torch.full((bs, 2), False).to(device)
            is_pad_full = torch.cat([cls_joint_is_pad, is_pad], axis=1)

            pos_embed = self.pos_table.clone().detach().permute(1, 0, 2)
            encoder_output = self.encoder(encoder_input, pos=pos_embed, src_key_padding_mask=is_pad_full)
            encoder_output = encoder_output[0]  # [CLS] 토큰 출력

            latent_info = self.latent_proj(encoder_output)
            mu = latent_info[:, :self.latent_dim]
            logvar = latent_info[:, self.latent_dim:]
            latent_sample = reparametrize(mu, logvar)
            latent_input = self.latent_out_proj(latent_sample)
        else:
            mu = logvar = None
            latent_sample = torch.zeros([bs, self.latent_dim], dtype=torch.float32, device=device)
            latent_input = self.latent_out_proj(latent_sample)

        # 2. 멀티카메라(좌/우 양안) 특징 추출 (+ 선택적 히트맵 보조 헤드 / 큐브 요약 토큰)
        all_cam_features = []
        all_cam_pos = []
        all_cam_heatmaps = []
        all_cam_vis_logits = []
        all_cam_cube_tokens = []
        all_cam_uv = []

        beta = F.softplus(self.heatmap_temp_raw).clamp(min=0.5, max=10.0) if self.use_cube_aux else None
        gx = gy = None

        for cam_id in range(len(self.camera_names)):
            features, pos = self.backbone(image[:, cam_id])
            features = features[0]  # (bs, C, H_p, W_p)
            pos = pos[0]
            proj_feat = self.input_proj(features)  # (bs, hidden_dim, H_p, W_p)
            all_cam_features.append(proj_feat)
            all_cam_pos.append(pos)

            if self.use_cube_aux:
                # 동결 백본 출력에서 직접 15x20 큐브 히트맵 로짓 예측
                hm_logit = self.cube_heatmap_head(features).squeeze(1)  # (bs, H_p, W_p)
                all_cam_heatmaps.append(hm_logit)
                cam_vis_logit = hm_logit.flatten(1).max(dim=1).values  # (bs,)
                all_cam_vis_logits.append(cam_vis_logit)

                _, hp, wp = hm_logit.shape
                if gx is None or gx.shape != (hp, wp):
                    xs = torch.linspace(-1.0 + 1.0 / wp, 1.0 - 1.0 / wp, wp, device=device, dtype=hm_logit.dtype)
                    ys = torch.linspace(-1.0 + 1.0 / hp, 1.0 - 1.0 / hp, hp, device=device, dtype=hm_logit.dtype)
                    gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # (H_p, W_p)

                # hm_logit은 detach하여 액션 손실이 히트맵 위치 예측을 망치지 못하도록 차단
                hm_det = hm_logit.detach()
                attn_map = F.softmax(beta * hm_det.flatten(1), dim=1).view(bs, 1, hp, wp)
                p_vis = torch.sigmoid(hm_det.flatten(1).max(dim=1).values)  # (bs,)
                u = (attn_map[:, 0] * gx).sum(dim=(1, 2))  # (bs,)
                v = (attn_map[:, 0] * gy).sum(dim=(1, 2))  # (bs,)
                all_cam_uv.append(torch.stack([u, v], dim=-1))

                # proj_feat 경로는 gradient 유지 (파지에 필요한 큐브 특징 학습)
                cube_feat = (attn_map * proj_feat).sum(dim=(2, 3))  # (bs, hidden_dim)

                # 학습 전용: 지름길 학습 방지 + 이상치/오탐 대비 정규화
                if self.training:
                    # 1) (u, v) 기본 가우시안 노이즈(±0.05) + 5% 확률 큰 이상치 노이즈(±0.25)
                    u_noise = torch.randn_like(u) * 0.05
                    v_noise = torch.randn_like(v) * 0.05
                    outlier_mask = torch.rand_like(u) < 0.05
                    u_noise = torch.where(outlier_mask, torch.randn_like(u) * 0.25, u_noise)
                    v_noise = torch.where(outlier_mask, torch.randn_like(v) * 0.25, v_noise)
                    u_in = (u + u_noise).clamp(-1.0, 1.0)
                    v_in = (v + v_noise).clamp(-1.0, 1.0)
                    p_vis_in = p_vis

                    # 2) 오탐(False Positive) 대비: 큐브 없는 프레임 중 12% 확률로 가짜 큐브 신호 주입
                    if gt_vis_per_cam is not None:
                        fp_mask = (gt_vis_per_cam[:, cam_id] < 0.5) & (torch.rand(bs, device=device) < 0.12)
                        if fp_mask.any():
                            fake_p = torch.empty_like(p_vis_in).uniform_(0.60, 0.95)
                            fake_u = torch.empty_like(u_in).uniform_(-0.90, 0.90)
                            fake_v = torch.empty_like(v_in).uniform_(-0.90, 0.90)
                            p_vis_in = torch.where(fp_mask, fake_p, p_vis_in)
                            u_in = torch.where(fp_mask, fake_u, u_in)
                            v_in = torch.where(fp_mask, fake_v, v_in)
                            # 가짜 큐브 위치에 해당하는 무작위 배경 패치 특징으로 치환
                            flat_proj = proj_feat.flatten(2)  # (bs, hidden_dim, H_p*W_p)
                            rand_idx = torch.randint(0, hp * wp, (bs,), device=device)
                            rand_feat = flat_proj[torch.arange(bs, device=device), :, rand_idx]
                            cube_feat = torch.where(fp_mask.unsqueeze(-1), rand_feat, cube_feat)

                    coord_vec = torch.stack([p_vis_in, u_in, v_in], dim=-1)
                    cube_tok = cube_feat + self.cube_coord_proj(coord_vec)

                    # 3) 미탐(False Negative) 및 지름길 방지: 15% 확률로 큐브 요약 토큰 전체 0 마스킹
                    drop_mask = torch.rand(bs, 1, device=device) < 0.15
                    cube_tok = torch.where(drop_mask, torch.zeros_like(cube_tok), cube_tok)
                else:
                    coord_vec = torch.stack([p_vis, u, v], dim=-1)
                    cube_tok = cube_feat + self.cube_coord_proj(coord_vec)

                all_cam_cube_tokens.append(cube_tok)

        src = torch.cat(all_cam_features, axis=3)
        pos = torch.cat(all_cam_pos, axis=3)
        proprio_input = self.input_proj_robot_state(qpos)

        if self.use_cube_aux:
            # 보조 출력: 카메라별 히트맵/보임 로짓 + 양안 통합 MaxPool 보임 로짓(배포 호환)
            heatmap_logits = torch.stack(all_cam_heatmaps, dim=1)  # (bs, num_cam, H_p, W_p)
            vis_logits_per_cam = torch.stack(all_cam_vis_logits, dim=1)  # (bs, num_cam)
            vis_logit = vis_logits_per_cam.max(dim=1).values  # (bs,)
            cube_uv = torch.stack(all_cam_uv, dim=1)  # (bs, num_cam, 2)
            self.last_aux = {
                "heatmap_logits": heatmap_logits,
                "vis_logits_per_cam": vis_logits_per_cam,
                "vis_logit": vis_logit,
                "cube_uv": cube_uv,
                "beta": float(beta.detach().item()),
            }
            extra_tokens = torch.stack(all_cam_cube_tokens, dim=0)  # (num_cam, bs, hidden_dim)
            prefix_len = 2 + len(self.camera_names)
        else:
            self.last_aux = None
            extra_tokens = None
            prefix_len = 2

        transformer_mask = None
        if self.training and patch_mask is not None:
            # patch_mask: (bs, num_cam, H_p, W_p) -> width 축 결합 후 [latent, proprio, (optional extra...), patches...]
            cat_mask = torch.cat([patch_mask[:, c] for c in range(patch_mask.shape[1])], dim=2)
            flat_patch_mask = cat_mask.flatten(1).to(dtype=torch.bool, device=device)
            prefix_mask = torch.zeros((bs, prefix_len), dtype=torch.bool, device=device)
            transformer_mask = torch.cat([prefix_mask, flat_patch_mask], dim=1)

        # 3. DETR 트랜스포머 디코더 (미래 액션 청크 일괄 예측)
        hs = self.transformer(
            src, transformer_mask, self.query_embed.weight, pos,
            latent_input, proprio_input, self.additional_pos_embed.weight,
            extra_tokens=extra_tokens,
        )[0]

        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)

        return a_hat, is_pad_hat, [mu, logvar]


def build_encoder(hidden_dim: int = 512, enc_layers: int = 4, nheads: int = 8, dim_feedforward: int = 3200):
    encoder_layer = TransformerEncoderLayer(
        d_model=hidden_dim,
        nhead=nheads,
        dim_feedforward=dim_feedforward,
        dropout=0.1,
        activation="relu",
    )
    return TransformerEncoder(encoder_layer, num_layers=enc_layers)


def build_act_model(
    state_dim: int = 6,
    num_queries: int = 50,
    camera_names: list = None,
    backbone_name: str = "dinov2_vits14",
    hidden_dim: int = 512,
    dim_feedforward: int = 3200,
    enc_layers: int = 4,
    dec_layers: int = 7,
    nheads: int = 8,
    latent_dim: int = 32,
    train_backbone: bool = False,
    unfreeze_blocks: int = 0,
    use_cube_aux: bool = True,
) -> DETRVAE:
    """양안 카메라 ACT 모델 인스턴스 생성 (DINOv2 / ResNet-18, Vanilla E2E / Aux)."""
    camera_names = camera_names or ["cam_left", "cam_right"]
    backbone = build_backbone(
        backbone_name=backbone_name,
        hidden_dim=hidden_dim,
        train_backbone=train_backbone,
        unfreeze_blocks=unfreeze_blocks,
    )
    transformer = build_transformer(
        hidden_dim=hidden_dim,
        nheads=nheads,
        enc_layers=enc_layers,
        dec_layers=dec_layers,
        dim_feedforward=dim_feedforward,
    )
    encoder = build_encoder(
        hidden_dim=hidden_dim,
        enc_layers=enc_layers,
        nheads=nheads,
        dim_feedforward=dim_feedforward,
    )

    model = DETRVAE(
        backbone=backbone,
        transformer=transformer,
        encoder=encoder,
        state_dim=state_dim,
        num_queries=num_queries,
        camera_names=camera_names,
        latent_dim=latent_dim,
        use_cube_aux=use_cube_aux,
    )
    return model
