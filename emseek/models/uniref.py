"""Unified EM segmentation network: direct and reference-guided segmentation with one set of weights."""
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .unetpp_ref import UnetPlusPlus

IMAGE_TYPES = ("atom", "wse2", "nanoparticle", "irradiated_alloy", "single_atom_catalyst")


class _Context:
    """Image-type mixture (B, K) and pass (0: direct, 1: guided) shared by the conditional layers."""

    def __init__(self):
        self.gate = None
        self.mode = 0


class Refine(nn.Module):
    """Correct one encoder level with similarity maps to the references and to the previous prediction."""

    def __init__(self, ch: int, dim: int = 64, groups: int = 8):
        super().__init__()
        self.g = groups
        self.q = nn.Conv2d(ch, dim, 1, bias=False)
        self.k = nn.Conv2d(ch, dim, 1, bias=False)
        self.att = nn.Conv2d(ch, 1, 1)
        hidden = max(ch // 2, 64)
        self.film = nn.Sequential(nn.Linear(ch + 2, hidden), nn.GELU(), nn.Linear(hidden, 2 * ch))
        self.norm = nn.GroupNorm(8, ch)
        self.mix = nn.Sequential(
            nn.Conv2d(ch + 4 * groups + 1, ch // 2, 1), nn.GELU(),
            nn.Conv2d(ch // 2, ch // 2, 3, padding=1, groups=ch // 2), nn.GELU(),
            nn.Conv2d(ch // 2, ch, 1),
        )

    def _sim(self, q, p):
        return torch.einsum("bgdhw,bgd->bghw", q, F.normalize(p.reshape(len(p), self.g, -1), dim=2))

    def forward(self, feat, refs, prev, size):
        # feat: B,C,H,W; refs: B,N,C,h,w; prev: B,1,h0,w0 probability; size: B,N,2
        b, n = refs.shape[:2]
        p = refs.flatten(0, 1)
        a = self.att(p).flatten(2).softmax(-1)
        key = (self.k(p).flatten(2) * a).sum(-1).view(b, n, -1)
        proto = (p.flatten(2) * a).sum(-1).view(b, n, -1).mean(1)

        q = self.q(feat)
        qn = F.normalize(q.view(b, self.g, -1, *feat.shape[2:]), dim=2)
        sims = torch.stack([self._sim(qn, key[:, i]) for i in range(n)], 1)
        mean, peak = sims.mean(1), sims.amax(1)
        mask = F.adaptive_avg_pool2d(prev, feat.shape[2:])
        fg, bg = mask * torch.sigmoid(6 * mean.mean(1, keepdim=True)), 1 - mask

        def pool(w):
            return (q * w).sum((2, 3)) / (w.sum((2, 3)) + 1e-3)

        s1, s0 = self._sim(qn, pool(fg)), self._sim(qn, pool(bg))
        scale, shift = self.film(torch.cat([proto, size.mean(1)], 1))[:, :, None, None].chunk(2, 1)
        return feat * (1 + scale) + shift + self.mix(torch.cat([self.norm(feat), mean, peak, s1, s0, mask], 1))


class CondNorm(nn.Module):
    """Batch norm followed by a scale and shift that depend on the image type and the pass."""

    def __init__(self, bn: nn.BatchNorm2d, types: int, ctx: _Context):
        super().__init__()
        self.bn = bn
        self.ctx = ctx
        self.cn_a = nn.Parameter(torch.zeros(2, types, bn.num_features))
        self.cn_b = nn.Parameter(torch.zeros(2, types, bn.num_features))

    def forward(self, x):
        g, m, bn = self.ctx.gate, self.ctx.mode, self.bn
        scale, shift = 1 + g @ self.cn_a[m], g @ self.cn_b[m]
        if len(x) == 1 and not self.training:
            return F.batch_norm(x, bn.running_mean, bn.running_var, bn.weight * scale[0],
                                bn.bias * scale[0] + shift[0], False, 0.0, bn.eps)
        return bn(x) * scale[:, :, None, None] + shift[:, :, None, None]


class CondConv(nn.Module):
    """Shared convolution plus a low-rank correction that depends on the image type and the pass."""

    def __init__(self, conv: nn.Conv2d, types: int, ctx: _Context, rank: int):
        super().__init__()
        self.conv = conv
        self.ctx = ctx
        r = min(rank, max(conv.out_channels // 4, types))
        n = conv.weight[0].numel()
        self.low_a = nn.Parameter(torch.randn(r, n) / n ** 0.5)
        self.low_b = nn.Parameter(torch.zeros(conv.out_channels, r))
        self.low_c = nn.Parameter(torch.zeros(2, types, r))

    def forward(self, x):
        c = self.conv
        q = self.ctx.gate @ self.low_c[self.ctx.mode]
        if len(x) == 1 and not self.training:
            weight = c.weight + ((self.low_b * q) @ self.low_a).view_as(c.weight)
            return F.conv2d(x, weight, c.bias, c.stride, c.padding, c.dilation)
        h = F.conv2d(x, self.low_a.view(-1, *c.weight.shape[1:]), None, c.stride, c.padding, c.dilation)
        return c(x) + F.conv2d(h * q[:, :, None, None], self.low_b[:, :, None, None])


class Router(nn.Module):
    """Predict the image type from the image itself."""

    def __init__(self, types: int, widths: Sequence[int] = (24, 48, 64, 96, 128)):
        super().__init__()
        layers, c = [], 1
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, 2, 1), nn.GroupNorm(8, w), nn.GELU()]
            c = w
        self.body = nn.Sequential(*layers)
        self.out = nn.Sequential(nn.LayerNorm(2 * c), nn.Linear(2 * c, types))

    def forward(self, x):
        g = F.avg_pool2d(x[:, :1], 2)
        g = (g - g.mean((2, 3), keepdim=True)) / (g.std((2, 3), keepdim=True) + 1e-3)
        h = self.body(g)
        return self.out(torch.cat([h.mean((2, 3)), h.std((2, 3))], 1))


class UniRef(nn.Module):
    """One network for direct segmentation (no reference) and guided segmentation (one or more references)."""

    def __init__(self, encoder_name: str = "resnet18", levels: int = 4, types: int = len(IMAGE_TYPES), rank: int = 24):
        super().__init__()
        self.net = UnetPlusPlus(encoder_name=encoder_name, prompt=True, classes=2, pretrained=False)
        channels = self.net.encoder_channels[1:]
        self.ref = nn.ModuleList(
            Refine(c) if i >= len(channels) - levels else nn.Identity() for i, c in enumerate(channels)
        )
        self.ctx = _Context()
        for part in (self.net.encoder, self.net.decoder):
            self._condition(part, types, rank)
        self.router = Router(types)

    def _condition(self, module: nn.Module, types: int, rank: int) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                setattr(module, name, CondNorm(child, types, self.ctx))
            elif isinstance(child, nn.Conv2d):
                setattr(module, name, CondConv(child, types, self.ctx, rank))
            else:
                self._condition(child, types, rank)

    @staticmethod
    def matches(state_dict) -> bool:
        """True if a checkpoint belongs to this network."""
        return any(k.startswith("router.") for k in state_dict) and any(k.startswith("ref.") for k in state_dict)

    # ---- building blocks ----
    def encode(self, x: torch.Tensor):
        self.ctx.gate, self.ctx.mode = (2 * self.router(x)).softmax(1), 0
        return self.net.encoder(x), self.ctx.gate

    def decode(self, feats: List[torch.Tensor]) -> torch.Tensor:
        return self.net.segmentation_head(self.net.decoder(feats))

    def direct(self, state) -> torch.Tensor:
        feats, self.ctx.gate = state
        self.ctx.mode = 0
        return self.decode(feats)

    def guided(self, state, refs: torch.Tensor, prev: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        """refs: B,N,3,64,64; prev: B,1,H,W foreground probability; size: B,N,2 scaled log size of the reference boxes."""
        feats, self.ctx.gate = state
        self.ctx.mode = 1
        b, n = refs.shape[:2]
        prompts = [None] + [t.view(b, n, *t.shape[1:]) for t in self.net.visual_prompt(refs.flatten(0, 1))[1:]]
        out = [feats[0]]
        for f, p, fuse, ref in zip(feats[1:], prompts[1:], self.net.multi_scale_prompt_fusion.fusion_layers, self.ref):
            h = fuse(f, p.mean(1))
            out.append(ref(h, p, prev, size) if isinstance(ref, Refine) else h)
        return self.decode(out)

    # ---- full prediction ----
    @staticmethod
    def crop_references(x: torch.Tensor, boxes: torch.Tensor, pad: float = 0.25):
        """boxes: B,N,4 (x0,y0,x1,y1 in 0..1) -> B,N,C,64,64 patches with a margin, and the scaled log box size."""
        b, n = boxes.shape[:2]
        eps = 2 / x.shape[-1]
        wh = (boxes[..., 2:] - boxes[..., :2]).clamp_min(eps)
        lo = (boxes[..., :2] - pad * wh).clamp(0, 1 - eps)
        hi = torch.maximum((boxes[..., 2:] + pad * wh).clamp(0, 1), lo + eps)
        c, s = lo + hi - 1, hi - lo
        zero = torch.zeros_like(c[..., 0])
        theta = torch.stack([torch.stack([s[..., 0], zero, c[..., 0]], -1),
                             torch.stack([zero, s[..., 1], c[..., 1]], -1)], -2).flatten(0, 1)
        grid = F.affine_grid(theta, (b * n, 1, 64, 64), align_corners=False).view(b, n * 64, 64, 2)
        patches = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
        return patches.view(b, x.shape[1], n, 64, 64).transpose(1, 2), wh.log() / 3

    def forward(self, x: torch.Tensor, boxes: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: B,3,H,W normalized image; boxes: B,N,4 reference boxes or None. Returns B,2,H,W logits."""
        state = self.encode(x)
        out = self.direct(state)
        if boxes is None:
            return out
        for i in range(boxes.shape[1]):
            refs, size = self.crop_references(x, boxes[:, :i + 1])
            out = self.guided(state, refs, out.softmax(1)[:, 1:], size)
        return out
