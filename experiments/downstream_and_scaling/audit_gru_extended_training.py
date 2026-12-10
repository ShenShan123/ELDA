"""Independently reconstruct GRU training coverage and validation-only decisions."""
from __future__ import annotations

import hashlib
import random

import torch

from audit_frozen import read, sha, write
from gru_sd_extended import OUT, PILOT, SEEDS, check_sources, seed_root


def run():
    p = check_sources()
    cfg = p["training"]
    cache = torch.load(PILOT / "tokens.pt", weights_only=False, map_location="cpu")
    lengths = [len(s) for s in cache["train"]]
    sequence_hash = lambda s: hashlib.sha256(s.numpy().tobytes()).hexdigest()
    train_hashes = {sequence_hash(s) for s in cache["train"]}
    assert not any(sequence_hash(s) in train_hashes for s in cache["val"])
    available_paths = read(PILOT / "frozen_protocol.json")["train_paths"]
    audits = []
    for seed in SEEDS:
        directory = seed_root(seed)
        record = read(directory / "training_complete.json")
        trace = read(directory / "training_trace.json")
        final_step = record["completed_step"]
        assert [r["step"] for r in trace] == list(range(0, final_step + 1, 500))
        rng = random.Random(seed)
        order = list(range(len(lengths)))
        rng.shuffle(order)
        cursor, active, positions, seen, tokens_seen = 0, [None] * 4, [0] * 4, set(), 0
        selected_seen, selected_tokens = set(), 0
        for step in range(1, final_step + 1):
            for i in range(4):
                if active[i] is None or positions[i] >= lengths[active[i]] - 1:
                    if cursor == len(order):
                        rng.shuffle(order)
                        cursor = 0
                    active[i], positions[i] = order[cursor], 0
                    cursor += 1
                    seen.add(active[i])
                count = min(256, lengths[active[i]] - 1 - positions[i])
                assert count > 0
                positions[i] += count
                tokens_seen += count
            if step % 500 == 0:
                row = trace[step // 500]
                assert row["training_tokens_seen"] == tokens_seen
                assert row["distinct_training_objects_seen"] == len(seen)
            if step == record["best_step"]:
                selected_seen, selected_tokens = set(seen), tokens_seen
        assert tokens_seen == record["training_tokens_seen"] and len(seen) == record["distinct_training_objects_seen"]
        state = torch.load(directory / "last.pt", weights_only=False, map_location="cpu")
        assert state["step"] == final_step and state["tokens_seen"] == tokens_seen
        assert state["cursor"] == cursor and state["positions"] == positions and state["active"] == active
        assert state["order"] == order and set(state["seen"]) == seen and state["python_rng"] == rng.getstate()
        significant, stall = trace[0]["validation_NLL"], 0
        for row in trace[1:]:
            if row["validation_NLL"] < significant * .995:
                significant, stall = row["validation_NLL"], 0
            else:
                stall += 1
            assert row["checks_without_significant_improvement"] == stall
            eligible = row["step"] >= 8000 and row["distinct_training_objects_seen"] >= 1000 and stall >= 5
            if row["step"] < final_step:
                assert not eligible, "Training should have stopped at the predeclared earlier validation boundary"
        if record["stop_reason"] != "max_updates":
            assert eligible
        else:
            assert final_step == cfg["max_updates"]
        best = min(trace, key=lambda row: row["validation_NLL"])
        assert best["step"] == record["best_step"] and best["validation_NLL"] == record["best_validation_NLL"]
        checkpoint = torch.load(directory / "best.pt", weights_only=False, map_location="cpu")
        assert checkpoint["step"] == best["step"] and checkpoint["validation"]["validation_NLL"] == best["validation_NLL"]
        assert sha(directory / "best.pt") == record["checkpoint_sha256"]
        actual_paths = [available_paths[i] for i in sorted(seen)]
        write(directory / "actual_training_objects.json", {"count": len(seen), "indices": sorted(seen), "paths": actual_paths,
              "source_cache_sha256": p["sources_sha256"][str(PILOT / "tokens.pt")]})
        write(directory / "selected_checkpoint_exposure.json", {"selected_step": record["best_step"],
              "selected_checkpoint_training_tokens": selected_tokens, "selected_checkpoint_distinct_training_objects": len(selected_seen),
              "selected_training_indices": sorted(selected_seen), "selected_training_paths": [available_paths[i] for i in sorted(selected_seen)],
              "terminal_training_tokens": tokens_seen, "terminal_training_objects": len(seen),
              "note": "Selected checkpoint exposure can be smaller than the total training run; report both without conflating them."})
        audits.append({"seed": seed, "updates": final_step, "tokens_seen": tokens_seen, "distinct_objects_seen": len(seen),
                       "selected_step": record["best_step"], "selected_tokens_seen": selected_tokens, "selected_distinct_objects_seen": len(selected_seen),
                       "all_validation_boundary_coverage_counts_reconstructed": True,
                       "terminal_sampler_state_and_rng_reconstructed": True,
                       "validation_only_checkpoint_and_stop_rule_reconstructed": True})
    write(OUT / "training_independent_audit.json", {"passed": True, "seeds": audits,
          "validation_exact_serialization_overlap_with_available_train": 0,
          "auditor_sha256": sha(__file__), "source_hashes_unchanged": True})
    print(audits, flush=True)


if __name__ == "__main__":
    run()
