"""I/O-only adapter: execute the frozen GRU training loop with lazy token caches.

The complete20k tokenization runs separately. Every accessed sequence is checked
against that complete cache afterwards; model/data/order/updates stay unchanged.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

import gru_endpoint_pilot as pilot
from audit_frozen import read, sha, write

ROOT = pilot.OUT
STAGE = ROOT / "streaming_training"


class LazySequences:
    def __init__(self, paths, folder):
        self.paths, self.folder, self.accessed = paths, str(folder), set()
        self.memory = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self))) ]
        self.accessed.add(index)
        if index not in self.memory:
            path = Path(self.folder) / f"{index:05d}.pt"
            meta_path = path.with_suffix(".json")
            if path.exists():
                seq = torch.load(path, weights_only=False, map_location="cpu")
            else:
                threads = torch.get_num_threads()
                try:
                    row = pilot.tokenize_one(self.paths[index])
                finally:
                    torch.set_num_threads(threads)
                assert "error" not in row, row
                seq = torch.frombuffer(bytearray(row["sequence_bytes"]), dtype=torch.int32).clone()
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(seq, path)
                write(meta_path, {k: row[k] for k in ("path", "token_count", "source_sha256")})
            self.memory[index] = seq
        return self.memory[index]


def run():
    assert not (ROOT / "training_complete.json").exists()
    STAGE.mkdir(exist_ok=True)
    p = pilot.source_check()
    protocol = ROOT / "frozen_protocol.json"
    (STAGE / protocol.name).write_bytes(protocol.read_bytes())
    obj = {"reason": "Avoid waiting for cold reads of20k available objects before training only a subset at fixed2000updates",
        "scope": "I/O/path adapter only; run original frozen train() unchanged",
        "same_research_protocol_sha256": sha(protocol), "adapter_sha256": sha(Path(__file__)),
        "original_train_code_sha256": sha(Path(pilot.__file__)),
        "verification": "Compare every accessed training/validation sequence to the complete independently prepared cache before reporting",
        "models_or_test_scores_examined_before_adapter": False}
    write(ROOT / "streaming_execution.json", {**obj, "created_utc": pilot.now()})
    stores = {key: LazySequences(p[f"{key}_paths"] if key == "train" else p["validation_paths"], STAGE / f"{key}_cache") for key in ("train", "val")}
    torch.save(stores, STAGE / "tokens.pt")
    write(STAGE / "tokenization_audit.json", {"cache_sha256": sha(STAGE / "tokens.pt"), "lazy": True,
          "available_training_objects": 20000, "validation_objects": 64})
    pilot.OUT = STAGE
    pilot.train()
    for name in ("best.pt", "training_trace.json", "training_complete.json"):
        link = ROOT / name
        assert not link.exists()
        link.symlink_to(STAGE / name)
    write(ROOT / "streaming_training_complete.json", {"created_utc": pilot.now(), "completed": True,
          "adapter_sha256": sha(Path(__file__)), "stage_training_sha256": sha(STAGE / "training_complete.json")})


def verify():
    assert read(ROOT / "streaming_training_complete.json")["adapter_sha256"] == sha(Path(__file__))
    main = torch.load(ROOT / "tokens.pt", weights_only=False, map_location="cpu")
    checked = {}
    for key in ("train", "val"):
        paths = sorted((STAGE / f"{key}_cache").glob("*.pt"))
        for path in paths:
            index = int(path.stem)
            value = torch.load(path, weights_only=False, map_location="cpu")
            assert torch.equal(value, main[key][index]), (key, index)
        checked[key] = len(paths)
    assert checked["val"] == 64
    write(ROOT / "streaming_cache_parity.json", {"passed": True, "checked_sequences": checked,
          "maximum_token_difference": 0, "complete_cache_sha256": sha(ROOT / "tokens.pt"),
          "adapter_sha256": sha(Path(__file__))})
    print(checked, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "verify"))
    args = parser.parse_args()
    {"run": run, "verify": verify}[args.action]()
