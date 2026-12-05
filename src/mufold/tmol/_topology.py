from collections.abc import Sequence

import numpy as np

from .completion import completion_database


class ProteinTopology:
    def __init__(
        self,
        residue_types: Sequence[str],
        atom_maps: Sequence[np.ndarray],
        connections: Sequence[tuple[int, str, int, str]],
    ) -> None:
        self.residue_types = tuple(residue_types)
        self.atom_maps = tuple(atom_maps)
        self.templates = completion_database()["residues"]
        self.peers = {}
        for a, port_a, b, port_b in connections:
            self.peers[a, port_a] = (b, port_b)
            self.peers[b, port_b] = (a, port_a)

    def resolve(self, residue: int, uaid: Sequence[int]) -> int:
        local, connection, separation = uaid
        if local < 0:
            spec = self.templates[self.residue_types[residue]]
            if connection < 0 or connection >= len(spec["connections"]):
                return -1
            peer = self.peers.get((residue, spec["connections"][connection]))
            if peer is None:
                return -1
            residue, port = peer
            spec = self.templates[self.residue_types[residue]]
            local = spec["downstream"][spec["connections"].index(port)][separation]
        return int(self.atom_maps[residue][local]) if local >= 0 else -1

    def torsion(self, residue: int, uaids: Sequence[Sequence[int]]) -> list[int]:
        indices = [self.resolve(residue, uaid) for uaid in uaids]
        return indices if min(indices) >= 0 else [-1] * 4
