"""End-to-end integration test: full two-pass GCGMPipeline on a synthetic
scene, driven by a deterministic stub detector and a duck-typed stub GeoSAM2
(same signatures as the real classes; no sam2/mmdet/GPU required).

Scene (2048x2048, tiles 1024 / overlap 256 / context 64 -> 3x3 grid):
  object A [896,1000,1152,1200] crosses the x=1024 core boundary
           -> observed (clipped) in tile (r1,c0), fully in tile (r1,c1)
  object B [150,1200,400,1450]  fully inside tile (r1,c0) core
Expected: E_corr links A's two observations; both A observations trigger
refinement (border_ratio / high edge score); B does not; final instances = 2
with correct global geometry; duplicate rate 0; corr P/R = 1.
"""

import numpy as np
import torch

from gcgm.evaluation.corr_metrics import corr_precision_recall
from gcgm.evaluation.duplicates import duplicate_rate
from gcgm.graph.node import InstancePred
from gcgm.models.refiner import GeoSAM2Refiner, RefinerConfig
from gcgm.pipeline.full_pipeline import GCGMPipeline, PipelineConfig
from gcgm.pipeline.sequential_baseline import SequentialVideoBaseline
from gcgm.tiling.tile_generator import TileGrid
from gcgm.utils.geometry import MaskFragment, box_iou, mask_iou_global

GT_OBJECTS = {
    1: (896, 1000, 1152, 1200, 3),   # x0, y0, x1, y1, class
    2: (150, 1200, 400, 1450, 8),
}
K = 15
IMAGE_HW = (2048, 2048)


def _token(gid):
    return (np.sin(np.linspace(0, 6, 256) * gid).astype(np.float32))


def _logits(cls, noisy=False):
    z = np.full(K + 1, -5.0, dtype=np.float32)
    z[cls] = 10.0
    if noisy:
        z[(cls + 1) % K] = 8.0
    return z


class StubDetector:
    """Deterministic 'detector': reports every GT object whose intersection
    with the tile window covers >= 50% of the object and whose centroid lies
    inside the window; boxes/masks are clipped to the window."""

    def __init__(self, noisy_second_obs=False):
        self.noisy = noisy_second_obs

    def _detectables(self, t):
        """(gid, clipped global box, class) for objects observable in tile t,
        in a fixed order shared by __call__ and gt_gids."""
        out = []
        for gid, (x0, y0, x1, y1, cls) in GT_OBJECTS.items():
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if not (t.x0 <= cx < t.x0 + t.win_w
                    and t.y0 <= cy < t.y0 + t.win_h):
                continue
            ix0, iy0 = max(x0, t.x0), max(y0, t.y0)
            ix1, iy1 = min(x1, t.x0 + t.win_w), min(y1, t.y0 + t.win_h)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            if inter < 0.5 * (x1 - x0) * (y1 - y0):
                continue
            out.append((gid, (ix0, iy0, ix1, iy1), cls))
        return out

    def gt_gids(self, grid):
        return {t.tile_id: [gid for gid, _, _ in self._detectables(t)]
                for t in grid}

    def __call__(self, window, tile):
        t = tile
        preds = []
        for gid, (ix0, iy0, ix1, iy1), cls in self._detectables(t):
            mask = np.zeros((t.win_h, t.win_w), dtype=bool)
            mask[iy0 - t.y0:iy1 - t.y0, ix0 - t.x0:ix1 - t.x0] = True
            noisy = self.noisy and t.tile_id % 2 == 1
            preds.append(InstancePred(
                bbox=[float(ix0 - t.x0), float(iy0 - t.y0),
                      float(ix1 - t.x0), float(iy1 - t.y0)],
                score=0.9, cls_logits=_logits(cls, noisy=noisy),
                mask=mask, obj_token=_token(gid)))
        return preds


class StubGeoSAM2:
    """Duck-typed GeoSAM2Base: right shapes, geometry-aware mask output
    (fills the box-prompt region), everything else random-but-fixed."""

    def __init__(self):
        self.image_size = 1024

        class _S:
            use_high_res_features_in_sam = False

        self.sam2 = _S()
        self._g = torch.Generator().manual_seed(7)

    def forward_image(self, x):
        b, c, h, w = x.shape
        hh, ww = h // 16, w // 16
        r = lambda *s: torch.randn(*s, generator=self._g)
        return {"vision_features": r(b, 256, hh, ww),
                "vision_pos_enc": [r(b, 256, hh, ww)],
                "backbone_fpn": [r(b, 256, h // 4, w // 4),
                                 r(b, 256, h // 8, w // 8),
                                 r(b, 256, hh, ww)]}

    def encode_identity_memory(self, pix, mask_hr):
        b, c, h, w = pix.shape
        r = lambda *s: torch.randn(*s, generator=self._g)
        return r(b, 64, h, w), [r(1, 64, h, w)]

    def encode_object_pointer(self, pix, pix_pos, mask_hr,
                              high_res_features=None):
        """Stub of the Q11 path: pass-2 pointers come from the pass-2 model."""
        return torch.randn(pix.shape[0], 256, generator=self._g)

    def graph_conditioned_sam_heads(self, pix_feat, pix_pos, entries,
                                    deltas_xy, scale_ratios, point_inputs,
                                    high_res_features=None,
                                    use_obj_ptr=True):
        S = 1024
        box = point_inputs["point_coords"][0].cpu().numpy()
        low = np.full((256, 256), -10.0, dtype=np.float32)
        s = 256.0 / S
        x1, y1, x2, y2 = (box[0, 0] * s, box[0, 1] * s,
                          box[1, 0] * s, box[1, 1] * s)
        low[int(y1):int(y2) + 1, int(x1):int(x2) + 1] = 10.0
        low_t = torch.from_numpy(low)[None, None]
        high = torch.nn.functional.interpolate(
            low_t, size=(S, S), mode="nearest")
        ious = torch.tensor([[0.9]])
        n = pix_feat.shape[0]
        return (low_t.expand(n, -1, -1, -1).contiguous(),
                high.expand(n, -1, -1, -1).contiguous(),
                ious, low_t, high,
                torch.randn(n, 256, generator=self._g),
                torch.tensor([10.0]))


def _gt_frags():
    out = {}
    for gid, (x0, y0, x1, y1, _) in GT_OBJECTS.items():
        out[gid] = MaskFragment(
            mask=np.ones((y1 - y0, x1 - x0), dtype=bool),
            x0=x0, y0=y0)
    return out


def _run_pipeline(mode="refine", traversal="raster", noisy=False):
    detector = StubDetector(noisy_second_obs=noisy)
    refiner = None
    if mode == "refine":
        refiner = GeoSAM2Refiner(StubGeoSAM2(),
                                 RefinerConfig(device="cpu"))
    pipe = GCGMPipeline(detector, refiner=refiner,
                        cfg=PipelineConfig(mode=mode, traversal=traversal))
    image = np.zeros((*IMAGE_HW, 3), dtype=np.uint8)
    from gcgm.tiling.tile_generator import TileGrid

    grid = TileGrid(IMAGE_HW, tile_size=1024, overlap=256, context=64)
    return pipe.run(image, gt_gids=detector.gt_gids(grid))


def test_full_pipeline_geometry():
    res = _run_pipeline()
    assert res.stats["n_nodes"] == 3
    assert res.stats["n_components"] == 2
    assert res.stats["n_edges"] == 1
    assert res.stats["n_refined"] == 2      # both A observations triggered
    assert res.stats["n_instances"] == 2

    # correspondence perfect on this scene
    m = corr_precision_recall(res.edges, res.nodes)
    assert m["corr_precision"] == 1.0 and m["corr_recall"] == 1.0

    # final instances match GT geometry
    gt = _gt_frags()
    best = {}
    for inst in res.instances:
        for gid, gf in gt.items():
            iou = mask_iou_global(inst.frag, gf)
            if iou > best.get(gid, 0.0):
                best[gid] = iou
    assert best[1] > 0.7, best   # A: refined from its two observations
    assert best[2] > 0.95, best  # B: untouched observation

    # no duplicates
    frags = [i.frag for i in res.instances]
    dup = duplicate_rate(frags, list(gt.values()))
    assert dup["duplicate_rate"] == 0.0


def test_posthoc_mode_skips_refinement():
    res = _run_pipeline(mode="posthoc")
    assert res.stats["n_refined"] == 0
    assert res.stats["n_instances"] == 2
    # without refinement the boundary object uses its best (least truncated)
    # observation: the full-extent observation of A must be the chosen one
    inst_a = _instance_near(res, 1024, 1100)
    assert inst_a.frag.global_bbox[2] >= 1150


def _instance_near(res, gx, gy, tol=300):
    best, best_d = None, 1e9
    for i in res.instances:
        cx, cy = i.frag.centroid()
        d = abs(cx - gx) + abs(cy - gy)
        if d < best_d:
            best, best_d = i, d
    assert best is not None and best_d < tol
    return best


def test_traversal_order_invariance():
    base = _run_pipeline(mode="posthoc", traversal="raster")
    for order in ("reverse", "snake", "random"):
        other = _run_pipeline(mode="posthoc", traversal=order)
        assert other.stats["n_instances"] == base.stats["n_instances"]
        # match instances by bbox centre and compare masks
        def sig(r):
            return sorted((round(i.frag.centroid()[0]),
                           round(i.frag.centroid()[1]), i.cls_id,
                           round(i.frag.area())) for i in r.instances)
        assert sig(other) == sig(base)


def test_class_posterior_fusion_across_observations():
    res = _run_pipeline(noisy=True)
    # object A observed with a noisy class vote in one tile: fused class must
    # still be the majority class 3
    inst_a = _instance_near(res, 1024, 1100)
    assert inst_a.cls_id == 3


def test_sequential_baseline_runs():
    baseline = SequentialVideoBaseline(StubDetector(),
                                       GeoSAM2Refiner(
                                           StubGeoSAM2(),
                                           RefinerConfig(device="cpu")))
    res = baseline.run(np.zeros((*IMAGE_HW, 3), dtype=np.uint8), order="raster")
    assert len(res.instances) == 2
    assert res.stats["n_refined"] >= 1


if __name__ == "__main__":
    import sys

    from run_all import run_all

    sys.exit(run_all("test_integration"))
