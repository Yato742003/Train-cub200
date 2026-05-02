"""
model_cub200.py
===============
Adapter kết nối train_cub200.py với CiPR model structure.
File này được import từ train_cub200.py qua sys.path CiPR.

Nếu CiPR repo chưa có file models/model.py đúng chuẩn,
file này cung cấp class CiPR compatible wrapper.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial


# ── Import ViT từ CiPR repo ──────────────────────────────────
def _get_vit(arch='vit_base', pretrain_path=None):
    """Load ViT backbone từ CiPR repo."""
    try:
        from models.vision_transformer import vit_base, vit_small
    except ImportError:
        # Fallback: load từ timm
        import timm
        if arch == 'vit_base':
            model = timm.create_model('vit_base_patch16_224', pretrained=False)
            model.head = nn.Identity()
            return model, 768
        else:
            model = timm.create_model('vit_small_patch16_224', pretrained=False)
            model.head = nn.Identity()
            return model, 384

    if arch == 'vit_base':
        backbone = vit_base(patch_size=16)
        embed_dim = 768
    else:
        backbone = vit_small(patch_size=16)
        embed_dim = 384

    if pretrain_path and os.path.exists(pretrain_path):
        _load_dino_weights(backbone, pretrain_path)

    return backbone, embed_dim


def _load_dino_weights(model, path):
    """Load DINO pretrained weights với prefix cleaning."""
    state = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'model' in state:
        state = state['model']

    clean = {}
    for k, v in state.items():
        for prefix in ('module.backbone.', 'backbone.', 'module.'):
            if k.startswith(prefix):
                k = k[len(prefix):]
                break
        clean[k] = v

    msg = model.load_state_dict(clean, strict=False)
    print(f'  [DINO] Loaded. Missing={len(msg.missing_keys)}, '
          f'Unexpected={len(msg.unexpected_keys)}')


# ── CiPR Model ───────────────────────────────────────────────
class CiPR(nn.Module):
    """
    CiPR model cho CUB-200-2011.

    Architecture:
        Backbone (ViT-B/16 DINO) → [CLS token 768-dim]
        → Projection Head (768 → 256) → z (for contrastive loss)
        → Classifier Head (256 → 100) → logits (for supervised loss)

    Theo CiPR paper:
        - Projection head: 3-layer MLP, BN, ReLU
        - Temperature: 0.1
        - sup_weight: 0.35 cho CUB-200
    """

    def __init__(self, arch='vit_base', pretrain_path=None,
                 num_classes=100, proj_dim=256):
        super().__init__()

        self.backbone, embed_dim = _get_vit(arch, pretrain_path)
        self.embed_dim = embed_dim
        self.proj_dim  = proj_dim

        # ── Projection head (3-layer MLP) ─────────────────────
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
        )

        # ── Classification head (for supervised loss) ─────────
        self.classifier = nn.Linear(proj_dim, num_classes, bias=False)

        # Weight initialization
        self._init_weights()

    def _init_weights(self):
        for m in self.projector.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, return_cls=False):
        """
        Args:
            x:          (B, 3, H, W) input images
            return_cls: if True, also return raw CLS token

        Returns:
            z: (B, proj_dim) normalized projection
        """
        # Backbone → CLS token
        cls_token = self.backbone(x)   # (B, embed_dim)

        # Projection
        z = self.projector(cls_token)  # (B, proj_dim)
        z = F.normalize(z, dim=1)

        if return_cls:
            return z, cls_token
        return z

    def forward_classifier(self, x):
        """Trả về logits cho supervised classification."""
        z = self.forward(x)
        return self.classifier(z)

    def get_features(self, x):
        """Trả về raw CLS token (dùng cho SNC/evaluation)."""
        with torch.no_grad():
            return self.backbone(x)


# ── Wrapping cho DataParallel compatibility ───────────────────
def build_cipr_model(arch, pretrain_path, num_classes=100,
                     proj_dim=256, device=None):
    """
    Build và return CiPR model.
    Dùng DataParallel nếu có nhiều GPU.
    """
    model = CiPR(
        arch=arch,
        pretrain_path=pretrain_path,
        num_classes=num_classes,
        proj_dim=proj_dim,
    )

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)

    n_gpu = torch.cuda.device_count()
    if n_gpu > 1:
        print(f'  Using DataParallel on {n_gpu} GPUs')
        model = nn.DataParallel(model)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  CiPR model: {n_params/1e6:.1f}M params | '
          f'embed={model.module.embed_dim if n_gpu > 1 else model.embed_dim} → '
          f'{proj_dim}d projection')

    return model


if __name__ == '__main__':
    import sys
    # Quick test
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    pretrain = os.path.expanduser(
        '~/cipr_cub200/CiPR/pretrain/dino_vitbase16_pretrain.pth')

    print('Building CiPR model...')
    model = build_cipr_model('vit_base', pretrain, device=device)

    # Test forward pass
    dummy = torch.randn(4, 3, 224, 224).to(device)
    with torch.no_grad():
        z = model(dummy)
    print(f'Output shape: {z.shape}')   # expected: (4, 256)
    print('Model OK!')
