from __future__ import annotations

from pathlib import Path

import torch

from elda.datamodules.circuit_meta_dataset import CircuitPartitionDataset


def test_split_entries_resolve_relative_to_dataset_root(tmp_path: Path):
    graph_dir = tmp_path / "partitions" / "graphs"
    graph_dir.mkdir(parents=True)
    graph_path = graph_dir / "sample.pt"
    graph_path.touch()

    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    (split_dir / "train.txt").write_text(
        "partitions/graphs/sample.pt\n", encoding="utf-8"
    )
    torch.save(
        {"split_file_lists": {"train": "splits/train.txt"}},
        tmp_path / "meta.pt",
    )

    dataset = object.__new__(CircuitPartitionDataset)
    dataset.dataset_root = str(tmp_path)
    dataset.root = str(tmp_path / "partitions")
    dataset.split = "train"
    assert dataset._select_files() == [str(graph_path)]
