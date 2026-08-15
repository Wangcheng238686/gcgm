"""GCGM: Graph-Conditioned Geospatial Memory for SAM2.

Two-pass, scan-order invariant multi-class instance segmentation on
ultra-large remote sensing imagery.

Package layout (see MODULES.md for details):
    tiling      sliding-window tiles with overlap + global coordinates
    graph       unified instance graph, E_corr correspondence edges, reconciliation
    memory      spatial memory bank + 2D geospatial positional encoding
    models      SAM2 wrappers, anchor prompter (RSPrompter port), GeoSAM2 refiner
    stitch      class-posterior fusion + global stitching
    pipeline    first-pass engine, full two-pass pipeline, sequential baseline
    evaluation  boundary/duplicate/consistency/correspondence metrics

Heavy optional deps (sam2 / mmdet / scipy / pycocotools) are imported lazily so
that the geometry & orchestration layers stay testable everywhere.
"""

__version__ = "0.1.0"
