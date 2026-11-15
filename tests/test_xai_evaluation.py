"""Metric sanity checks on small models whose correct behaviour is known."""

import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cm_metrics import COMMITTED_CONFUSION_MATRIX, derived_metrics, wilson_interval  # noqa: E402
from xai_evaluation import (  # noqa: E402
    attention_rollout,
    calculate_entropy,
    deletion_insertion_aopc,
    input_gradient,
    random_order,
)

H = W = 16


class PixelModel(nn.Module):
    """Class-0 logit is a weighted sum of pixels; only a 4x4 patch matters."""

    def __init__(self):
        super().__init__()
        weights = torch.zeros(H, W)
        weights[2:6, 3:7] = 1.0
        self.register_buffer("weights", weights)

    def forward(self, x):
        evidence = (x.mean(1) * self.weights).sum((1, 2))
        return torch.stack([evidence, torch.zeros_like(evidence), -evidence], dim=1)


@pytest.fixture
def setup():
    torch.manual_seed(0)
    model = PixelModel().eval()
    image = torch.ones(3, H, W)          # every pixel is positive evidence
    return model, image, model.weights.numpy()


def test_true_saliency_beats_random_order(setup):
    model, image, truth = setup
    good = deletion_insertion_aopc(model, image, truth, "cpu", target_class=0, steps=16)
    rand = deletion_insertion_aopc(model, image, None, "cpu", target_class=0, steps=16,
                                   order=random_order(H * W, seed=1))
    assert good["deletion_auc"] < rand["deletion_auc"]
    assert good["insertion_auc"] > rand["insertion_auc"]
    assert good["aopc"] > rand["aopc"] > 0


def test_curves_start_and_end_at_the_right_images(setup):
    model, image, truth = setup
    res = deletion_insertion_aopc(model, image, truth, "cpu", target_class=0, steps=8)
    full = torch.softmax(model(image.unsqueeze(0)), 1)[0, 0].item()
    blank = torch.softmax(model(torch.zeros(1, 3, H, W)), 1)[0, 0].item()
    assert res["deletion_curve"][0] == pytest.approx(full)
    assert res["deletion_curve"][-1] == pytest.approx(blank)
    assert res["insertion_curve"][0] == pytest.approx(blank)
    assert res["insertion_curve"][-1] == pytest.approx(full)
    assert len(res["deletion_curve"]) == 9
    assert 0 <= res["deletion_auc"] <= 1 and 0 <= res["insertion_auc"] <= 1


def test_patch_level_map_is_rejected(setup):
    model, image, _ = setup
    with pytest.raises(ValueError, match="spatial shape"):
        deletion_insertion_aopc(model, image, np.ones((4, 4)), "cpu", target_class=0)


def test_input_gradient_finds_the_relevant_patch(setup):
    model, image, truth = setup
    sal = input_gradient(model, image, target_class=0)
    assert sal.shape == (H, W)
    assert sal[truth > 0].min() > sal[truth == 0].max()


def test_entropy_bounds():
    assert calculate_entropy(np.ones((8, 8))) == pytest.approx(np.log(64))
    one_hot = np.zeros((8, 8))
    one_hot[3, 3] = 1
    assert calculate_entropy(one_hot) == pytest.approx(0.0)


def test_attention_rollout_on_a_small_vit():
    timm = pytest.importorskip("timm")
    from timm.models.vision_transformer import VisionTransformer

    torch.manual_seed(0)
    model = VisionTransformer(img_size=32, patch_size=8, embed_dim=32, depth=2,
                              num_heads=2, num_classes=3).eval()
    before = [blk.attn.fused_attn for blk in model.blocks]
    image = torch.randn(3, 32, 32)
    heat = attention_rollout(model, image)
    assert heat.shape == (32, 32)
    assert heat.min() >= 0 and heat.max() == pytest.approx(1.0)
    assert [blk.attn.fused_attn for blk in model.blocks] == before
    # the map is directly usable by the faithfulness metric
    res = deletion_insertion_aopc(model, image, heat, "cpu", steps=4)
    assert len(res["deletion_curve"]) == 5


def test_derived_metrics_on_committed_matrix():
    m = derived_metrics(COMMITTED_CONFUSION_MATRIX)
    assert m["n"] == 435
    assert m["accuracy"] == pytest.approx(421 / 435)
    assert m["per_class"]["COVID"]["sensitivity"] == pytest.approx(144 / 145)
    assert m["per_class"]["COVID"]["specificity"] == pytest.approx(282 / 290)
    sklearn = pytest.importorskip("sklearn.metrics")
    y_true, y_pred = [], []
    for t, row in enumerate(COMMITTED_CONFUSION_MATRIX):
        for p, count in enumerate(row):
            y_true += [t] * count
            y_pred += [p] * count
    assert m["cohen_kappa"] == pytest.approx(sklearn.cohen_kappa_score(y_true, y_pred))
    assert m["mcc"] == pytest.approx(sklearn.matthews_corrcoef(y_true, y_pred))


def test_wilson_interval_contains_estimate():
    lo, hi = wilson_interval(421, 435)
    assert lo < 421 / 435 < hi
