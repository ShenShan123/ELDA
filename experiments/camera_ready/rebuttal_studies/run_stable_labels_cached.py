"""Execution optimization: cache the immutable Liberty pin-spec parse once."""
from functools import lru_cache
from pathlib import Path
import sys
import stable_wirelength_followup as stable
from audit_frozen import sha, write

if __name__=='__main__':
 stable.original.load_specs=lru_cache(maxsize=1)(stable.original.load_specs)
 specs=stable.original.load_specs()
 assert stable.original.load_specs() is specs
 write(stable.OUT/'execution_optimization.json',{'reason':'Avoid reparsing the same immutable Liberty library for every circuit; no changes to labeling algorithm, seeds, membership or original source hashes. Completed label.json caches reused only when netlist/protocol hashes match.','launcher_sha256':sha(Path(__file__)),'liberty_sha256':sha(stable.original.old.LIBERTY),'frozen_label_source_sha256':sha(Path(stable.__file__))})
 stable.label(int(sys.argv[1]) if len(sys.argv)>1 else 18)
