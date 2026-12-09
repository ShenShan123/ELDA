"""Repeat the same compute-only preflight with the factorized tiny model."""
import ast
from pathlib import Path

import torch
import elda_tiny_preflight as baseline
import elda_tiny_factorized_model as model
from audit_frozen import HERE, read, sha, write

ROOT = HERE/'run_20261028_tiny_factorized_search'


def main():
    baseline.OUT = ROOT
    baseline.config = model.config
    baseline.LlamaForCausalLM = model.build_model
    limit = torch.cuda.set_per_process_memory_fraction
    def capped(fraction, device=0):
        return limit(min(fraction, 12*2**30/torch.cuda.get_device_properties(device).total_memory), device)
    torch.cuda.set_per_process_memory_fraction = capped
    node = next(n for n in ast.parse(Path(baseline.__file__).read_text()).body if isinstance(n, ast.FunctionDef) and n.name=='main')
    class Count(ast.NodeTransformer):
        def visit_Constant(self, node):
            return ast.copy_location(ast.Constant(413264), node) if node.value==413238 else node
    namespace = dict(vars(baseline))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[Count().visit(node)],type_ignores=[])),str(Path(baseline.__file__)),'exec'),namespace)
    namespace['main']()
    r = read(ROOT/'preflight.json')
    r.update(driver_sha256=sha(Path(__file__)), model_sha256=sha(Path(model.__file__)),
             allocator_cap_GiB=12, architectural_adaptation='Shared rank8 vocabulary matrix; hidden64,FF300,two layers,four heads',
             allocation=model.allocation(model.build_model()))
    write(ROOT/'preflight.json',r)


if __name__=='__main__':
    main()
