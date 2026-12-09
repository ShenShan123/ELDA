#!/usr/bin/env python3
"""Normalize the real-partition pool to the ELDA candidate storage format (format only; content unchanged).

Real training partitions store every cell-net edge in both directions; ELDA candidates store it once, cell -> net.
The frozen splice code assumes the ELDA convention. For each pool partition this keeps the cell -> net half (with its
edge_attr / edge_role / edge_pin_id), verifies that the dropped half is exactly the reverse of the kept half, and keeps
only the fields ELDA candidates carry. Writes realpart_pool/graphs/<name>.pt and rewrites profile paths in the cache
(profiles are direction-agnostic and are recomputed to confirm they are unchanged)."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
POOL = HERE / "realpart_pool"
SB = Path("/path/to/eda_synthesis_baselines")


def main():
    sys.path[:0] = [str(SB / "scripts"), "/path/to/ELDA", "/path/to/ELDA"]
    import torch
    from torch_geometric.data import Data
    import prepare_random100_medium_scaffold_experiment as prepare
    import run_scaffold_matching_protocol_v2 as proto
    arities = prepare.load_pin_arities(prepare.load_label_to_cell(prepare.MAPPING))
    cache = torch.load(POOL / "cache/candidate_profiles.pt", map_location="cpu", weights_only=False)
    (POOL / "graphs").mkdir(exist_ok=True)
    new_profiles = []
    for p in cache["v61"]["profiles"]:
        g = torch.load(p["path"], map_location="cpu", weights_only=False)
        lab = [int(v) for v in g.x.reshape(-1).tolist()]
        ei = g.edge_index.t().tolist()
        fwd = [k for k, (a, b) in enumerate(ei) if 0 <= lab[a] < 139 and not (0 <= lab[b] < 139)]
        rev = {(b, a) for k, (a, b) in enumerate(ei) if k not in set(fwd)}
        assert len(fwd) * 2 == len(ei) and {tuple(ei[k]) for k in fwd} == rev, f"not a clean bidirected graph: {p['path']}"
        idx = torch.tensor(fwd, dtype=torch.long)
        out = Data(x=g.x, edge_index=g.edge_index[:, idx], edge_attr=g.edge_attr.reshape(-1)[idx],
                   edge_role=g.edge_role.reshape(-1)[idx], edge_pin_id=g.edge_pin_id.reshape(-1)[idx],
                   pin_id_to_name=list(g.pin_id_to_name), source_net_v61_schema_version="realpart_normalized_from_v61_train")
        dst = POOL / "graphs" / Path(p["path"]).name
        torch.save(out, dst)
        q = proto.candidate_profile(dst, arities)
        for k in ("cell_count", "boundary_count", "node_count"):
            assert q[k] == p[k], (k, q[k], p[k])
        q["candidate_index"] = p["candidate_index"]; q["source_path"] = p["path"]
        new_profiles.append(q)
    torch.save({"v61": dict(cache["v61"], profiles=new_profiles)}, POOL / "cache/candidate_profiles.pt")
    print(f"normalized {len(new_profiles)} partitions; profiles unchanged in cell/boundary/node counts")


if __name__ == "__main__":
    main()
