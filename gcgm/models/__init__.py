"""Model layer. Heavy imports (sam2, mmdet) stay inside the submodules that
need them; importing `gcgm.models` itself is cheap."""

from gcgm.models.feature_adapter import FPNLevelAdapter
from gcgm.models.anchor_prompter import PointPromptEmbedder, SAM2MaskPromptHead

__all__ = [
    "FPNLevelAdapter",
    "PointPromptEmbedder",
    "SAM2MaskPromptHead",
    # lazy-available (import explicitly when deps present):
    #   gcgm.models.sam2_backbone.SAM2BackboneWrapper / SAM2Feat
    #   gcgm.models.geo_base.GeoSAM2Base
    #   gcgm.models.refiner.GeoSAM2Refiner / RefinerConfig / RefinedResult
    #   gcgm.models.mmdet_heads.GeoPromptRoIHead / GeoPromptMaskHead (mmdet)
    #   gcgm.models.detector.GCGMDetector (mmdet)
]
