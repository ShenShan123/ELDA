from dataclasses import dataclass
from typing import Optional


@dataclass
class EvalRecord:
    method_name: str
    sample_id: str
    graph_path: Optional[str] = None
    sequence_path: Optional[str] = None
    verilog_path: Optional[str] = None
    source_design_context: Optional[str] = None
    skeleton_class: Optional[str] = None
    partition_id: Optional[str] = None
    generation_mode: str = "baseline"
    adapter_used: bool = True
    adapter_notes: str = "evaluation-format conversion only"
    can_run_decode: bool = False
    can_run_strict: bool = False
    can_run_yosys: bool = False
    can_run_assembly_eval: bool = False


EVAL_SCHEMA_FIELDS = list(EvalRecord.__dataclass_fields__)
