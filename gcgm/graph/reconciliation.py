"""Global reconciliation: Union-Find over E_corr edges -> instance components."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence

from gcgm.graph.corr_builder import CorrEdge


class DisjointSet:
    def __init__(self):
        self.parent: Dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # attach under the smaller id for determinism
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


@dataclass
class Component:
    """A reconciled global instance: the set of node observations that were
    linked (transitively) by E_corr edges."""
    cid: int
    members: List[int]  # node nids, sorted

    def __len__(self) -> int:
        return len(self.members)


def reconcile(nodes: Sequence, edges: Sequence[CorrEdge]) -> List[Component]:
    """Union-Find over E_corr; singleton nodes form their own components.

    Single-step reconciliation only (no iterative re-estimation) to avoid the
    transitive mega-segment failure mode observed with contact-based merges.
    """
    dsu = DisjointSet()
    for n in nodes:
        dsu.find(n.nid)
    for e in edges:
        dsu.union(e.i, e.j)
    groups: Dict[int, List[int]] = {}
    for n in nodes:
        groups.setdefault(dsu.find(n.nid), []).append(n.nid)
    comps = [Component(cid=k, members=sorted(v)) for k, v in groups.items()]
    comps.sort(key=lambda c: c.members[0])
    # renumber cids 0..C-1 by first member for determinism
    for i, c in enumerate(comps):
        c.cid = i
    return comps
