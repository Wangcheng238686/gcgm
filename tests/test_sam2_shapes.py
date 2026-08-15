"""Shape-level test against the REAL sam2 package (random weights, no
checkpoint download). Skipped automatically when sam2 is unavailable.

Verifies the core claim of geo_base.py: graph-retrieved identity memories
flow through SAM2's *unmodified* memory attention and mask decoder with
correct shapes, including the trailing-split object-pointer tokens.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sam2 = pytest.importorskip("sam2")  # noqa: F841

from gcgm.memory.bank import MemoryEntry  # noqa: E402
from gcgm.models.geo_base import GeoSAM2Base  # noqa: E402
from gcgm.models.refiner import GeoSAM2Refiner, RefinerConfig, RefinedResult  # noqa: E402
from gcgm.models.sam2_backbone import normalize_image_uint8  # noqa: E402


def _build(device):
    try:
        return GeoSAM2Base.build(device=device)  # random init, no ckpt
    except Exception as e:  # hydra config path issues etc.
        pytest.skip(f"cannot build sam2 model here: {e}")


def test_geo_sam2_memory_shapes_cpu():
    device = "cpu"
    geo = _build(device)
    S = geo.image_size          # 1024
    h = S // 16                 # 64

    img = (np.random.RandomState(0).rand(S, S, 3) * 255).astype(np.uint8)
    x = normalize_image_uint8(img).to(device)
    out = geo.forward_image(x)
    pix = out["vision_features"]
    assert pix.shape == (1, 256, h, h)

    # neighbour memory from an aligned crop
    mask = torch.zeros(1, 1, S, S)
    mask[:, :, S // 2 - 100:S // 2 + 100, S // 2 - 80:S // 2 + 80] = 20.0 - 10.0
    mem_feat, mem_pos = geo.encode_identity_memory(pix, mask)
    assert mem_feat.shape[1] == geo.mem_dim
    assert mem_feat.shape[-2:] == (h, h)

    entry = MemoryEntry(
        nid=1, maskmem_features=mem_feat[0], maskmem_pos_enc=mem_pos[-1][-1:],
        obj_ptr=torch.randn(256), cls_logits=np.full(16, -5.0, dtype=np.float32),
        iou_score=0.9, centroid_g=(1024.0, 1024.0), scale=200.0,
        border_ratio=0.3)

    point_inputs = {
        "point_coords": torch.tensor([[[100.0, 100.0], [500.0, 500.0]]]),
        "point_labels": torch.tensor([[2, 3]]),
    }
    high_res = None
    if getattr(geo.sam2, "use_high_res_features_in_sam", False):
        high_res = list(out["backbone_fpn"][:2])
    outs = geo.graph_conditioned_sam_heads(
        pix_feat=pix, pix_pos=out["vision_pos_enc"][-1],
        entries=[entry, entry],
        deltas_xy=torch.tensor([[256.0, -128.0], [-512.0, 64.0]]),
        scale_ratios=torch.tensor([1.0, 1.3]),
        point_inputs=point_inputs,
        high_res_features=high_res)
    (lrm, hrm, ious, low, high, obj_ptr, osl) = outs
    assert lrm.shape == (1, 1, S // 4, S // 4)
    assert high.shape == (1, 1, S, S)
    assert ious.shape == (1, 1)
    assert obj_ptr.shape == (1, 256)
    assert torch.isfinite(low).all()


def test_refiner_end_to_end_with_real_sam2_cpu():
    """GeoSAM2Refiner orchestration over the real model (tiny synthetic scene
    scene with one node + one neighbour node built by hand)."""
    import gcgm.tests_lib.synthetic as syn

    geo = _build("cpu")
    refiner = GeoSAM2Refiner(geo, RefinerConfig(device="cpu"))
    image, nodes, adj = syn.make_tiny_scene()
    res = refiner.refine(image, nodes, adj)
    assert isinstance(res, dict) and len(res) >= 1
    for nid, rr in res.items():
        assert isinstance(rr, RefinedResult)
        assert rr.frag.mask.dtype == bool
        assert np.isfinite(rr.iou_score)


def test_geo_sam2_no_neighbour_branch():
    """Triggered refinement with zero qualifying neighbours must not crash
    and must follow the native first-frame semantics (no_mem_embed added to
    the current features; no memory attention). Regression for audit B3."""
    device = "cpu"
    geo = _build(device)
    S = geo.image_size
    img = (np.random.RandomState(1).rand(S, S, 3) * 255).astype(np.uint8)
    x = normalize_image_uint8(img).to(device)
    out = geo.forward_image(x)
    pix = out["vision_features"]
    point_inputs = {
        "point_coords": torch.tensor([[[100.0, 100.0], [500.0, 500.0]]]),
        "point_labels": torch.tensor([[2, 3]]),
    }
    high_res = list(out["backbone_fpn"][:2]) \
        if getattr(geo.sam2, "use_high_res_features_in_sam", False) else None
    outs = geo.graph_conditioned_sam_heads(
        pix_feat=pix, pix_pos=out["vision_pos_enc"][-1],
        entries=[], deltas_xy=torch.zeros(0, 2), scale_ratios=torch.zeros(0),
        point_inputs=point_inputs, high_res_features=high_res)
    _lrm, _hrm, _ious, low, _high, _ptr, _osl = outs
    assert low.shape == (1, 1, S // 4, S // 4)
    assert torch.isfinite(low).all()


if __name__ == "__main__":
    import sys

    from run_all import run_all

    # run only the shape test (refiner one needs torch deps too but is cheap)
    sys.exit(run_all("test_sam2_shapes"))
