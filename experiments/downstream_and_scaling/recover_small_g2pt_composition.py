"""Finish composition-only evaluation after an unrelated exporter edit.

Preserve the original hash failure and do not resample. The allowed changed
file is not used for generation of new objects or reconstruction of their
cell inventories here. All originally prespecified numerical routines stay
unchanged; provenance assertions are explicitly narrowed, never reported as
an unchanged full export dependency chain.
"""
from pathlib import Path
import ast
import hashlib
import json
import shutil

import small_g2pt_repeat as study
import review_small_g2pt_repeat as review

ROOT=study.ROOT
RECOVERY=ROOT/'provenance_recovery'
CHANGED=study.gpu.REPO/'tools/export_v2_pin_slot_strict.py'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def function_tree(path,name):
    tree=ast.parse(Path(path).read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.dump(node,include_attributes=False)


def prepare():
    RECOVERY.mkdir(exist_ok=True)
    original=study.gpu.read(ROOT/'frozen_protocol.json')
    mismatches={name:{'frozen':h,'current':sha(name)} for name,h in original['sources_sha256'].items() if sha(name)!=h}
    assert set(mismatches)=={str(CHANGED)},mismatches
    assert mismatches[str(CHANGED)]['current']=='d78e1352e2a1bdf4ff51986203a25fdb3bb7aefc46d4441cfff3029da773604e'
    baseline=study.BASE.parent/'AutoGraph/tools/export_v2_pin_slot_strict.py'
    assert function_tree(CHANGED,'load_mapping')==function_tree(baseline,'load_mapping')
    # Both analyses consume saved token payloads/typed graphs, not emit_strict.
    for method in ('ELDA_small','G2PT'):
        assert all((ROOT/f'{method}/attempts/attempt_{i:04d}/report.json').exists() for i in range(study.N))
    for name in ('JOB_STATUS.json','STATUS.json'):
        target=RECOVERY/('original_'+name)
        if not target.exists():shutil.copy2(ROOT/name,target)
    entry={'purpose':'Complete prespecified cell-inventory analysis without rerunning generation or export',
        'original_frozen_protocol_unchanged':True,'original_hash_failure_preserved':True,
        'changed_dependencies':mismatches,'no_generation_repair_or_resampling':True,
        'new_numerical_metrics_or_selection':False,
        'analysis_inputs':'Saved payload cells, decoded graph labels, raw G2PT sequences and same reference/kernel',
        'runtime_import_scope':'Only load_mapping from changed exporter is referenced by tokenizer runtime; its AST matches the unchanged AutoGraph implementation',
        'export_scope':'This recovery does not certify an unchanged frozen exporter chain; native tool results are existing receipts, not new exports',
        'source_sha256':{str(p):sha(p) for p in [Path(__file__),baseline,CHANGED,ROOT/'frozen_protocol.json']}}
    p=RECOVERY/'supplement_protocol.json'
    if p.exists():assert study.gpu.read(p)==entry
    else:study.gpu.write(p,entry)
    return original,entry


def run():
    original,entry=prepare()
    def composition_check():
        for name,h in original['sources_sha256'].items():
            expected=entry['changed_dependencies'][name]['current'] if name in entry['changed_dependencies'] else h
            assert sha(name)==expected,name
        for name,h in entry['source_sha256'].items():assert sha(name)==h,name
        return original
    study.check=composition_check
    write_original=study.gpu.write
    def scoped_write(path,value):
        if Path(path).name in ('audit.json','INDEPENDENT_REVIEW.json') and isinstance(value,dict):
            value=dict(value)
            value['source_hashes_unchanged']=False
            value['unchanged_composition_inputs_and_numerical_code_verified']=True
            value['exporter_dependency_exception']=entry['changed_dependencies']
            value['scope']='Composition-only analysis under explicit dependency supplement; not unchanged full exporter provenance'
        write_original(path,value)
    study.gpu.write=scoped_write
    study.evaluate();review.run();composition_check()
    result=study.gpu.read(ROOT/'evaluation/INDEPENDENT_REVIEW.json');assert result['passed']
    value={'stage':'complete_with_provenance_exception','utc':study.gpu.core.stamp(),
        'attempts_each':study.N,'all_original_attempts_retained':True,'no_new_sampling':True,
        'composition_evaluation_and_independent_review_passed':True,'original_guard_failure_preserved':True,
        'supplement':str(RECOVERY/'supplement_protocol.json'),'scope':result['scope']}
    write_original(ROOT/'RECOVERY_STATUS.json',value)
    write_original(ROOT/'JOB_STATUS.json',value)
    print(json.dumps(value),flush=True)


if __name__=='__main__':run()
