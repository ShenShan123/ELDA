from __future__ import annotations

import hashlib
import json


def canonical_object_value(payload: dict) -> dict:
    cells = list(payload.get("cells", []))
    demands = list(payload.get("demands", []))
    sources = list(payload.get("sources", []))
    source_index = {str(row["source_id"]): index for index, row in enumerate(sources)}
    demand_index = {str(row["demand_id"]): index for index, row in enumerate(demands)}
    loads = [[] for _ in sources]
    for record in payload.get("source_nets", []):
        index = source_index[str(record["source_id"])]
        for chunk in record.get("chunks", []):
            loads[index].extend(
                demand_index[str(demand_id)] for demand_id in chunk.get("demand_ids", [])
            )
    return {
        "cells": [str(row["cell_type"]) for row in cells],
        "demands": [
            [str(row["load_cell_id"]), str(row["load_pin"])] for row in demands
        ],
        "sources": [
            {
                "source_kind": str(row["source_kind"]),
                "source_cell_id": row.get("source_cell_id"),
                "source_pin": str(row["source_pin"]),
                "source_role": str(row["source_role"]),
                "fanout_bucket": str(row["fanout_bucket"]),
                "max_fanout": int(row["max_fanout"]),
                "used_fanout": int(row["used_fanout"]),
                "remaining_fanout": int(row["remaining_fanout"]),
            }
            for row in sources
        ],
        "source_load_demand_indices": loads,
    }


def canonical_object_hash(payload: dict) -> str:
    encoded = json.dumps(
        canonical_object_value(payload), sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()
