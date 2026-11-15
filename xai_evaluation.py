"""
Saliency methods and faithfulness metrics for the DeiT classifier.

Methods
-------
- ``attention_rollout``: Abnar & Zuidema (2020). Per-layer attention averaged
  over heads, mixed with the identity for the residual path, row-normalised and
  multiplied through the layers; the CLS row over the patch tokens is the map.
- ``input_gradient``: |d logit / d input| averaged over channels (vanilla
  gradient saliency). Earlier versions of this repo called this "attention
  rollout"; it is not.
- GradCAM comes from ``pytorch_grad_cam`` in explainable_model.py.

Metrics
-------
- ``calculate_entropy``: Shannon entropy of the normalised map (lower = more
  concentrated).
- ``deletion_insertion_aopc``: remove (deletion) or reveal (insertion) pixels in
  order of saliency and track the softmax probability of the target class.
  AUCs use the trapezoid rule over the fraction of pixels changed, so they lie
  in [0, 1]. AOPC is the mean drop from the original probability over the
  deletion steps. A faithful map has lower deletion AUC, higher insertion AUC
  and higher AOPC than a random pixel order, which ``random_order`` provides.
"""

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import entropy as scipy_entropy


def calculate_entropy(heatmap: np.ndarray) -> float:
    """Shannon entropy (nats) of the heatmap normalised to sum to 1."""
    probs = np.clip(np.asarray(heatmap, dtype=np.float64).ravel(), 0, None)
    total = probs.sum()
    if total <= 0:
        return float(np.log(probs.size))
    return float(scipy_entropy(probs / total))


def _normalise(m: np.ndarray) -> np.ndarray:
    m = m - m.min()
    return m / (m.max() + 1e-12)


def input_gradient(model: torch.nn.Module, image: torch.Tensor, target_class: int) -> np.ndarray:
    """|gradient of the target logit w.r.t. the input|, mean over channels, in [0, 1]."""
    model.eval()
    x = image.unsqueeze(0).clone().requires_grad_(True)
    with torch.enable_grad():
        model(x)[0, target_class].backward()
    return _normalise(x.grad.detach().abs()[0].mean(0).cpu().numpy())


def attention_rollout(model: torch.nn.Module, image: torch.Tensor,
                      residual_weight: float = 0.5) -> np.ndarray:
    """Attention rollout for a timm VisionTransformer / DeiT, upsampled to the image size.

    timm's fused attention never materialises the attention matrix, so it is
    switched off for the forward pass and restored afterwards.
    """
    model.eval()
    blocks = list(model.blocks)
    captured: list = []
    saved_fused = []
    hooks = []
    for blk in blocks:
        saved_fused.append(getattr(blk.attn, "fused_attn", None))
        if saved_fused[-1] is not None:
            blk.attn.fused_attn = False
        # attn_drop receives the softmaxed attention (identity in eval mode)
        hooks.append(blk.attn.attn_drop.register_forward_hook(
            lambda _m, _inp, out: captured.append(out.detach())))
    try:
        with torch.no_grad():
            model(image.unsqueeze(0))
    finally:
        for h in hooks:
            h.remove()
        for blk, fused in zip(blocks, saved_fused):
            if fused is not None:
                blk.attn.fused_attn = fused

    if len(captured) != len(blocks):
        raise RuntimeError(f"captured {len(captured)} attention maps for {len(blocks)} blocks")

    n_tokens = captured[0].shape[-1]
    rollout = torch.eye(n_tokens)
    for attn in captured:
        a = attn[0].mean(0).cpu()                                   # (N, N), heads averaged
        a = residual_weight * a + (1 - residual_weight) * torch.eye(n_tokens)
        a = a / a.sum(-1, keepdim=True)
        rollout = a @ rollout

    n_prefix = getattr(model, "num_prefix_tokens", 1)
    cls_to_patches = rollout[0, n_prefix:]
    side = int(round(cls_to_patches.numel() ** 0.5))
    if side * side != cls_to_patches.numel():
        raise ValueError(f"{cls_to_patches.numel()} patch tokens do not form a square grid")
    grid = cls_to_patches.reshape(1, 1, side, side)
    H, W = image.shape[-2:]
    up = F.interpolate(grid, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return _normalise(up.numpy())


def random_order(n_pixels: int, seed: int = 0) -> np.ndarray:
    """A random pixel ranking, the baseline every saliency map should beat."""
    return np.random.default_rng(seed).permutation(n_pixels)


def deletion_insertion_aopc(model: torch.nn.Module, image_tensor: torch.Tensor,
                            heatmap: Optional[np.ndarray], device, target_class: Optional[int] = None,
                            steps: int = 20, order: Optional[Sequence[int]] = None,
                            baseline_value: float = 0.0, batch_size: int = 32) -> dict:
    """Deletion / insertion AUC and AOPC for one image.

    ``heatmap`` must have the image's spatial shape (H, W). Pass ``order``
    instead to rank pixels another way (e.g. ``random_order``). Removed pixels
    are set to ``baseline_value`` in the normalised input space (0 = dataset
    mean colour after ImageNet normalisation).
    """
    model.eval()
    image = image_tensor.to(device)
    C, H, W = image.shape
    n_pixels = H * W

    if order is None:
        if heatmap is None:
            raise ValueError("pass a heatmap or an explicit order")
        heatmap = np.asarray(heatmap)
        if heatmap.shape != (H, W):
            raise ValueError(
                f"heatmap shape {heatmap.shape} must match the image's spatial shape {(H, W)}; "
                "upsample patch-level maps before scoring")
        order = np.argsort(-heatmap.ravel(), kind="stable")
    order = np.asarray(order)
    if order.shape != (n_pixels,):
        raise ValueError(f"order must rank all {n_pixels} pixels")

    with torch.no_grad():
        if target_class is None:
            target_class = int(model(image.unsqueeze(0)).argmax(1).item())

        # Pixel boundaries for each step; the last step covers any remainder.
        bounds = np.linspace(0, n_pixels, steps + 1).round().astype(int)
        flat = image.reshape(C, -1)
        deleted, inserted = [], []
        for k in range(steps + 1):
            mask = torch.zeros(n_pixels, dtype=torch.bool, device=device)
            mask[torch.as_tensor(order[:bounds[k]], device=device)] = True
            d = flat.clone()
            d[:, mask] = baseline_value
            i = torch.full_like(flat, baseline_value)
            i[:, mask] = flat[:, mask]
            deleted.append(d.reshape(C, H, W))
            inserted.append(i.reshape(C, H, W))

        def probs(batch):
            out = []
            for s in range(0, len(batch), batch_size):
                logits = model(torch.stack(batch[s:s + batch_size]))
                out.extend(torch.softmax(logits, 1)[:, target_class].tolist())
            return np.array(out)

        deletion_scores = probs(deleted)
        insertion_scores = probs(inserted)

    x = bounds / n_pixels
    base_conf = deletion_scores[0]
    return {
        "target_class": target_class,
        "deletion_auc": float(np.trapezoid(deletion_scores, x)),
        "insertion_auc": float(np.trapezoid(insertion_scores, x)),
        "aopc": float(np.mean(base_conf - deletion_scores[1:])),
        "deletion_curve": deletion_scores.tolist(),
        "insertion_curve": insertion_scores.tolist(),
    }
