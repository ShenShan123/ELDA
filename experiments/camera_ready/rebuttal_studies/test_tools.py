"""Semantic checks for metric units and independent STA labeling."""
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from audit_frozen import interface_probe, w1
from stitch_sta_pilot import LIBERTY, label_sta, library_cells, read_module, stitch
from build_downstream import load_specs, stitch_graph
import random


class AuditTests(unittest.TestCase):
    def test_flattened_feature_graph_matches_buffer_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "buf.v"
            source.write_text("module unit(a,z);\ninput a;\noutput z;\nBUF_X1 u0(.A(a),.Z(z));\nendmodule\n")
            known, sequential = library_cells(LIBERTY)
            module = read_module(source, known, sequential)
            module["provenance"] = {"source": "unit_test"}
            graph, recipe = stitch_graph([module] * 2, root / "design.v", load_specs(), random.Random(0), 64)
            self.assertEqual(graph["cell_types"], ["BUF_X1", "BUF_X1"])
            self.assertEqual(graph["edges"], [[0, 1, "Z", "A"]])
            self.assertEqual(graph["globals"][:5], [2, 1, 1, 1, 2])
            self.assertEqual(graph["globals"][7], 1)
            self.assertEqual([f[6] for f in graph["node_features"]], [1, 2])

    def test_wasserstein_support_and_unequal_populations(self):
        self.assertEqual(w1([0], [1]), 1)
        self.assertAlmostEqual(w1([0, 1], [0]), .5)
        self.assertEqual(w1([.2, .2], [.2]), 0)
        self.assertAlmostEqual(w1([10], [30]) / 10, 2)

    def test_original_exporter_does_not_preserve_shared_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            interface_probe(Path(tmp))
            result = json.loads((Path(tmp) / "interface_probe.json").read_text())
            self.assertFalse(result["production_shared_source_exported_as_PO"])
            self.assertFalse(result["supplement_shared_source_exported_as_PO"])

    def test_sta_series_delay_and_yosys_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "buf.v"
            source.write_text("module unit(a,z);\ninput a;\noutput z;\nBUF_X1 u0(.A(a),.Z(z));\nendmodule\n")
            known, sequential = library_cells(LIBERTY)
            module = read_module(source, known, sequential)
            module["provenance"] = {"source": "unit_test"}
            delays = []
            for n in (1, 4):
                folder = root / str(n)
                folder.mkdir()
                recipe = stitch([module] * n, folder / "design.v", bridge_width=1)
                result = label_sta(folder / "design.v", LIBERTY, folder)
                self.assertEqual(result["status"], "ok", (folder / "sta.log").read_text())
                self.assertEqual(result["critical_path_stages"], n)
                self.assertEqual(len(recipe["seams"]), n - 1)
                self.assertGreater(result["max_arrival_ns"], 0)
                self.assertLess(result["max_arrival_ns"], 10)
                delays.append(result["max_arrival_ns"])
                run = subprocess.run(["/opt/OpenROAD/oss-cad-suite/bin/yosys", "-p",
                    f"read_liberty -lib {LIBERTY}; read_verilog {folder / 'design.v'}; hierarchy -check -top rebuttal_stitch; check"],
                    capture_output=True, text=True, timeout=30)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertNotRegex(run.stdout + run.stderr, r"(?im)^ERROR:")
            self.assertGreater(delays[1], delays[0])


if __name__ == "__main__":
    unittest.main()
