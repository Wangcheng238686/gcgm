"""Unit tests: GeoPE (torch) + memory bank admission/retrieval (torch)."""

import numpy as np
import torch

from gcgm.graph.corr_builder import CorrEdge
from gcgm.memory.bank import MemoryEntry, SpatialMemoryBank, default_admission
from gcgm.memory.geo_pe import GeoPositionalEncoding


def test_geo_pe_shapes():
    pe = GeoPositionalEncoding(out_dim=64)
    d = torch.zeros(3, 2)
    s = torch.ones(3)
    assert pe.for_memory(d, s).shape == (3, 64)
    assert pe.for_pointer(d, s).shape == (3, 64)


def test_geo_pe_zero_delta_bias():
    pe = GeoPositionalEncoding(out_dim=64)
    z = torch.zeros(1, 2)
    one = torch.ones(1)
    m0 = pe.for_memory(z, one)
    m0b = pe.for_memory(z, one)
    assert torch.allclose(m0, m0b)  # deterministic
    far = pe.for_memory(torch.tensor([[2000.0, -3000.0]]), one)
    assert not torch.allclose(m0, far)  # position-dependent


def test_geo_pe_symmetry_in_distance():
    pe = GeoPositionalEncoding(out_dim=64)
    one = torch.ones(1)
    a = pe.for_memory(torch.tensor([[100.0, 0.0]]), one)
    b = pe.for_memory(torch.tensor([[-100.0, 0.0]]), one)
    # directions differ but magnitudes comparable: features must differ
    assert not torch.allclose(a, b)


def _entry(nid, iou=0.8, ambiguous=False, K=15):
    cls = np.full(K + 1, -5.0, dtype=np.float32)
    if ambiguous:
        # near-uniform over all classes -> entropy close to ln(K)
        cls[:K] = 0.0
    else:
        cls[2] = 10.0
    return MemoryEntry(
        nid=nid,
        maskmem_features=torch.randn(64, 64, 64),
        maskmem_pos_enc=torch.randn(1, 64, 64, 64),
        obj_ptr=torch.randn(256),
        cls_logits=cls, iou_score=iou,
        centroid_g=(float(nid * 100), 0.0), scale=50.0, border_ratio=0.2)


def test_admission_filters():
    assert default_admission(_entry(0, iou=0.8), 15)
    assert not default_admission(_entry(1, iou=0.1), 15)            # low quality
    assert not default_admission(_entry(2, iou=0.8, ambiguous=True), 15)  # high entropy


def test_bank_add_retrieve():
    bank = SpatialMemoryBank(capacity=10)
    assert bank.add(_entry(0))
    assert bank.add(_entry(1))
    assert not bank.add(_entry(2, iou=0.05))  # rejected by admission
    assert len(bank) == 2

    bank.set_adjacency([CorrEdge(i=0, j=1, p=0.9,
                                 feats=np.zeros(7, dtype=np.float32))])
    nbrs = bank.neighbours(0, top_k=2)
    assert [e.nid for e, _ in nbrs] == [1]
    nbrs = bank.neighbours(1, top_k=2)
    assert [e.nid for e, _ in nbrs] == [0]
    assert bank.neighbours(99) == []


def test_bank_capacity_eviction():
    bank = SpatialMemoryBank(capacity=3)
    for nid in range(6):
        bank.add(_entry(nid))
    assert len(bank) == 3
    assert 0 not in bank and 5 in bank  # FIFO evicted oldest


def test_bank_stats():
    bank = SpatialMemoryBank()
    for nid in range(3):
        bank.add(_entry(nid))
    bank.set_adjacency([CorrEdge(i=0, j=2, p=0.7,
                                 feats=np.zeros(7, dtype=np.float32))])
    s = bank.stats()
    assert s["entries"] == 3 and s["with_neighbours"] == 2


if __name__ == "__main__":
    import sys

    from run_all import run_all

    sys.exit(run_all("test_memory"))
