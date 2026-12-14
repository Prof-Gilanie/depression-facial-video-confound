"""Models (paper 3.3 and 3.4).

Proposed: time-distributed ConvNeXt-Tiny -> SE -> CBAM -> global pool (frame embedding)
          -> LSTM(256) -> fully connected head -> softmax over {normal, mild, moderate, severe}.

temporal mode
  "frame"  frame-level classifier: each frame is classified on its own (spatial only); a
           sequence score is the mean of its frames' softmax.  Baselines + ablation row 1.
  "mean"   time-distributed encoder, frame embeddings averaged over time, then the head.
  "lstm"   time-distributed encoder, LSTM over frame embeddings, then the head (full model).

Input: [B, T, 3, H, W] with pixels in [0, 1] (paper 3.2). ImageNet mean/std normalisation is
applied inside the model because the backbones are ImageNet-pretrained.
"""
import timm
import torch
import torch.nn as nn

import config as C


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (paper 3.3.3): GAP squeeze -> MLP excitation -> channel scaling."""

    def __init__(self, ch, r=C.SE_REDUCTION):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(ch, ch // r), nn.ReLU(inplace=True),
                                nn.Linear(ch // r, ch), nn.Sigmoid())

    def forward(self, x):                       # x: N,C,H,W
        w = self.fc(x.mean(dim=(2, 3)))
        return x * w[:, :, None, None]


class CBAM(nn.Module):
    """Convolutional Block Attention Module (paper 3.3.4): channel attention (avg+max pool,
    shared MLP, sum, sigmoid) followed by spatial attention (channel-wise avg+max, concat,
    conv, sigmoid)."""

    def __init__(self, ch, r=C.SE_REDUCTION, k=C.CBAM_KERNEL):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(ch, ch // r), nn.ReLU(inplace=True), nn.Linear(ch // r, ch))
        self.spatial = nn.Conv2d(2, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x):
        ca = torch.sigmoid(self.mlp(x.mean(dim=(2, 3))) + self.mlp(x.amax(dim=(2, 3))))
        x = x * ca[:, :, None, None]
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        return x * sa


class FrameEncoder(nn.Module):
    """Spatial encoder applied to single frames. SE/CBAM are inserted on the final feature map
    (only for backbones that return a C x H x W map, i.e. the CNNs)."""

    def __init__(self, backbone, use_se=False, use_cbam=False, pretrained=True):
        super().__init__()
        self.net = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.dim = self.net.num_features
        self.se = SEBlock(self.dim) if use_se else None
        self.cbam = CBAM(self.dim) if use_cbam else None
        if (use_se or use_cbam) and backbone.startswith(("vit", "swin")):
            raise ValueError("SE/CBAM need a convolutional feature map")
        cfg = self.net.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1))

    def forward(self, x):                       # x: N,3,H,W in [0,1]
        x = (x - self.mean) / self.std
        f = self.net.forward_features(x)        # CNNs: N,C,h,w ; ViT/Swin: tokens
        if self.se is not None:
            f = self.se(f)
        if self.cbam is not None:
            f = self.cbam(f)
        return self.net.forward_head(f, pre_logits=True)   # N, dim


class DepressionNet(nn.Module):
    def __init__(self, backbone="convnext_tiny", use_se=True, use_cbam=True, temporal="lstm",
                 lstm_units=C.LSTM_UNITS, head_units=C.HEAD_UNITS, dropout=C.DROPOUT,
                 n_classes=len(C.CLASS_DIRS), pretrained=True):
        super().__init__()
        assert temporal in ("frame", "mean", "lstm")
        self.temporal = temporal
        self.encoder = FrameEncoder(backbone, use_se, use_cbam, pretrained)
        d = self.encoder.dim
        if temporal == "lstm":
            self.lstm = nn.LSTM(d, lstm_units, batch_first=True)
            d = lstm_units
        layers = []
        for h in head_units:
            layers += [nn.Linear(d, h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))   # softmax is applied in the loss / at inference
        self.head = nn.Sequential(*layers)

    def forward(self, x):
        """x: B,T,3,H,W -> logits. 'frame' returns B,T,K (per-frame); others return B,K."""
        B, T = x.shape[:2]
        emb = self.encoder(x.flatten(0, 1)).view(B, T, -1)   # time-distributed, shared weights
        if self.temporal == "frame":
            return self.head(emb)                            # B,T,K
        if self.temporal == "mean":
            return self.head(emb.mean(1))
        out, _ = self.lstm(emb)
        return self.head(out[:, -1])                         # last hidden state summarises the sequence


def build_model(name, pretrained=True, **overrides):
    backbone, se, cbam, temporal = C.EXPERIMENTS[name]
    return DepressionNet(backbone, se, cbam, temporal, pretrained=pretrained, **overrides)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
