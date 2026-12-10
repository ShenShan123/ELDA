"""Frozen ELDA objects across Liberty targets and two ABC recipes.

This tests downstream technology realization, not native cross-library LM output.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import re
import statistics
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from pathlib import Path

from audit_frozen import HERE, HF, REPO, read, sha, write, write_csv

OUT=HERE/'run_20261029_multilib_transfer'
YOSYS=Path('/opt/OpenROAD/oss-cad-suite/bin/yosys')
PLAT=Path('/opt/OpenROAD-flow-scripts/flow/platforms')
TARGETS={
    'nangate45':{'lib':PLAT/'nangate45/lib/NangateOpenCellLibrary_typical.lib','latch':PLAT/'nangate45/cells_latch.v'},
    'sky130hd':{'lib':PLAT/'sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib','latch':PLAT/'sky130hd/cells_latch_hd.v'},
    'ihp130':{'lib':PLAT/'ihp-sg13g2/lib/sg13g2_stdcell_typ_1p20V_25C.lib','latch':PLAT/'ihp-sg13g2/cells_latch.v'},
}
N=128
RECIPES=('default','fast')


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def status(stage,**kw):
    value={'stage':stage,'updated_utc':now(),**kw};temp=OUT/'STATUS.tmp';write(temp,value);temp.replace(OUT/'STATUS.json')


@lru_cache(None)
def specifications(target):
    # Use the standard frontend, including both quoted/unquoted Liberty names.
    # Keep the original Nangate-only parser and all frozen experiments unchanged.
    folder=OUT/'library_interfaces'/target;folder.mkdir(parents=True,exist_ok=True)
    path=folder/'library.json'
    if not path.exists():
        receipt=launch(folder/'read_library.ys',[f'read_liberty -lib {TARGETS[target]["lib"]}',f'write_json {path}'],60)
        write(folder/'receipt.json',receipt);assert receipt['returncode']==0
    modules=read(path)['modules'];specs={}
    for name,module in modules.items():
        ports=module['ports'];specs[name]={kind+'s':[p for p,data in ports.items() if data['direction']==kind] for kind in ('input','output','inout')}
    return specs


def launch(script,commands,timeout):
    script.write_text('\n'.join(commands)+'\n');begin=time.perf_counter()
    try:
        proc=subprocess.run([str(YOSYS),'-Q','-T','-s',str(script)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout,
                            env={'PATH':str(YOSYS.parent)+':/usr/bin:/bin','LANG':'C.UTF-8','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        text=proc.stdout;code=proc.returncode;timedout=False
    except subprocess.TimeoutExpired as error:
        text=error.stdout or '';text=text.decode(errors='replace') if isinstance(text,bytes) else text;code=None;timedout=True
    log=script.with_suffix('.log');log.write_text(text)
    return {'returncode':code,'timeout':timedout,'seconds':time.perf_counter()-begin,'log_sha256':sha(log),'script_sha256':sha(script)}


def map_commands(source,top,target,recipe,folder):
    lib=TARGETS[target]['lib'];source_lib=TARGETS['nangate45']['lib']
    return [f'read_verilog {source}',f'read_liberty -ignore_miss_func -overwrite {source_lib}',f'hierarchy -check -top {top}',
        'flatten','proc','opt','check -assert',f'write_rtlil {folder}/gold.il',f'write_json {folder}/gold.json',
        f'synth -top {top} -noabc','dffunmap',f'dfflibmap -liberty {lib}',f'techmap -map {TARGETS[target]["latch"]}',
        f'abc {"-fast " if recipe=="fast" else ""}-liberty {lib}','clean',f'read_liberty -lib {lib}',
        f'hierarchy -check -top {top}','check -assert',f'stat -liberty {lib}',
        f'write_verilog -noattr {folder}/mapped.v',f'write_json {folder}/mapped.json']


def equiv_commands(top,target,folder,gate_json=None):
    lib=TARGETS[target]['lib']
    gate_read=f'read_json {gate_json}' if gate_json else f'read_verilog {folder}/mapped.v'
    return [f'read_rtlil {folder}/gold.il',f'hierarchy -top {top}',f'rename {top} gold','design -stash gold',
        gate_read,f'read_liberty -ignore_miss_func -overwrite {lib}',f'hierarchy -check -top {top}',
        'flatten','proc','opt',f'write_json {folder}/gate_lowered.json',f'rename {top} gate','design -stash gate',
        'design -copy-from gold -as gold gold','design -copy-from gate -as gate gate','equiv_make gold gate equiv',
        'hierarchy -top equiv','equiv_simple -seq 5','equiv_status -assert']


def pin_audit(target,payload,top):
    cells=payload['modules'][top]['cells'];specs=specifications(target)
    issues=Counter();types=Counter();input_demands=output_endpoints=0
    for name,cell in cells.items():
        ctype=cell['type'];types[ctype]+=1
        if ctype not in specs:
            issues['not_in_target_library']+=1;continue
        spec=specs[ctype];ports=cell['connections'];known=set(spec['inputs'])|set(spec['outputs'])|set(spec.get('inouts',[]))
        issues['unknown_pin']+=len(set(ports)-known)
        for pin in spec['inputs']:
            input_demands+=1
            if pin not in ports or len(ports[pin])!=1:issues['missing_or_nonscalar_input']+=1
        for pin in spec['outputs']:
            output_endpoints+=1
            if pin in ports and len(ports[pin])>1:issues['nonscalar_output']+=1
        for pin in set(ports)&known:
            if cell.get('port_directions',{}).get(pin) not in ('input','output','inout'):issues['missing_direction']+=1
    return {'passed':not any(issues.values()),'cell_count':len(cells),'cell_type_hist':dict(types),'input_demands':input_demands,
            'Liberty_output_endpoints':output_endpoints,'issues':dict(issues)}


def closure(payload,top):
    return [cell['type'] for cell in payload['modules'][top]['cells'].values() if not cell['type'].startswith('$')]


def one(task):
    attempt,target,recipe=task;folder=OUT/'cases'/target/recipe/f'attempt_{attempt:04d}';folder.mkdir(parents=True,exist_ok=True)
    destination=folder/'result.json'
    if destination.exists():return read(destination)
    source=HF/'attempts/ELDA/attempts'/f'attempt_{attempt:04d}'/'candidate.verify_only.v'
    top=re.findall(r'\bmodule\s+(\w+)\s*\(',source.read_text())[-1]
    result={'attempt':attempt,'target':target,'recipe':recipe,'status':'failed','source_path':str(source),'source_sha256':sha(source),
            'mapping_pass':False,'target_pin_audit_pass':False,'equivalence_pass':False,'failure_stage':None}
    try:
        result['mapping']=launch(folder/'map.ys',map_commands(source,top,target,recipe,folder),120)
        if result['mapping']['returncode']!=0:result['failure_stage']='mapping';write(destination,result);return result
        result['mapping_pass']=True
        result['source_functional_model_unresolved_cells']=closure(read(folder/'gold.json'),top)
        result['pin_audit']=pin_audit(target,read(folder/'mapped.json'),top)
        result['target_pin_audit_pass']=result['pin_audit']['passed']
        if result['source_functional_model_unresolved_cells']:
            result['failure_stage']='source_functional_model';write(destination,result);return result
        result['equivalence']=launch(folder/'equiv.ys',equiv_commands(top,target,folder),120)
        if (folder/'gate_lowered.json').exists():
            result['target_functional_model_unresolved_cells']=closure(read(folder/'gate_lowered.json'),top)
        else:result['target_functional_model_unresolved_cells']=['no_lowered_model']
        log=(folder/'equiv.log').read_text()
        proof=re.search(r'Of those cells (\d+) are proven and (\d+) are unproven',log)
        result['proven_equiv_points']=int(proof[1]) if proof else 0
        result['unproven_equiv_points']=int(proof[2]) if proof else None
        result['equivalence_pass']=bool(result['equivalence']['returncode']==0 and proof and int(proof[1])>0 and int(proof[2])==0
            and not result['target_functional_model_unresolved_cells'] and 'Equivalence successfully proven!' in log)
        result['status']='success' if result['target_pin_audit_pass'] and result['equivalence_pass'] else 'failed'
        if not result['target_pin_audit_pass']:result['failure_stage']='target_pin_audit'
        elif not result['equivalence_pass']:result['failure_stage']='equivalence_unproven'
        result['mapped_verilog_sha256']=sha(folder/'mapped.v');result['mapped_json_sha256']=sha(folder/'mapped.json')
    except Exception as error:
        import traceback
        result.update({'status':'exception','failure_stage':'exception','exception':repr(error),'traceback':traceback.format_exc()})
    write(destination,result);return result


def negative_control():
    target='sky130hd';folder=OUT/'negative_control';folder.mkdir(exist_ok=True)
    source=HF/'attempts/ELDA/attempts/attempt_0000/candidate.verify_only.v';top=re.findall(r'\bmodule\s+(\w+)\s*\(',source.read_text())[-1]
    good=launch(folder/'map.ys',map_commands(source,top,target,'default',folder),120);assert good['returncode']==0
    mapped=read(folder/'mapped.json');module=mapped['modules'][top]
    output=next(k for k,v in module['ports'].items() if v['direction']=='output');old=module['ports'][output]['bits'][0]
    new=max(x for item in module['netnames'].values() for x in item['bits'] if isinstance(x,int))+1
    module['ports'][output]['bits']=[new];module['netnames'][output]['bits']=[new]
    module['cells']['negative_flip']={'type':'$not','parameters':{'A_SIGNED':0,'A_WIDTH':1,'Y_WIDTH':1},'attributes':{},
        'port_directions':{'A':'input','Y':'output'},'connections':{'A':[old],'Y':[new]}}
    write(folder/'corrupted.json',mapped)
    bad=launch(folder/'equiv.ys',equiv_commands(top,target,folder,folder/'corrupted.json'),120)
    assert bad['returncode']!=0 and 'unproven' in (folder/'equiv.log').read_text()
    write(OUT/'NEGATIVE_CONTROL.json',{'passed':True,'purpose':'Known output inversion must fail equivalence; avoids vacuous success',
        'flipped_output':output,'mapping':good,'equivalence':bad})


def freeze():
    OUT.mkdir(exist_ok=True)
    sources=[]
    for i in range(N):
        base=HF/'attempts/ELDA/attempts'/f'attempt_{i:04d}';report=read(base/'report.json')
        # Eligibility isn't a filter: all first128 frozen attempts must exist and are retained.
        assert report['strict_pass'] and report['yosys_valid']
        sources.append({'attempt':i,'path':str(base/'candidate.verify_only.v'),'sha256':sha(base/'candidate.verify_only.v'),
            'payload_sha256':sha(base/'payload.json'),'cells':report['cell_count'],'sequence_length':report['sequence_length']})
    files=[Path(__file__),YOSYS,YOSYS.parent/'yosys-abc']
    for info in TARGETS.values():files.extend(info.values())
    for target in TARGETS:
        assert specifications(target)
        files.append(OUT/'library_interfaces'/target/'library.json')
    protocol={'created_utc':now(),'purpose':'Downstream realization portability of frozen Nangate-trained ELDA objects across target libraries and ABC recipes',
        'source_count':N,'source_selection':'Fixed first128 originalattempts; no resampling or outcome-based filtering',
        'sources':sources,'targets':{k:{n:str(p) for n,p in v.items()} for k,v in TARGETS.items()},'recipes':list(RECIPES),'total_cases':N*len(TARGETS)*len(RECIPES),
        'mapping':'Expand source Liberty functional models, flatten/proc/opt, synth-noabc,dffunmap,dfflibmap,target latch map,ABC default or fast,check-assert',
        'function_models':'read_liberty-ignore_miss_func to skip unused unsupported library definitions; every actual source/gate instance must lower entirely into internal functional primitives',
        'validation':'All mapped cell types/pins must belong to chosen Liberty via standard YosysLiberty interface import, supporting quoted/unquoted names; each required input explicitly connected; no unresolved technology primitives; Yosys check-assert',
        'equivalence':'equiv_make;equiv_simple-seq5;equiv_status-assert; everyequiv point must be proven. No equiv_induct or weak induction, no output exclusions, no successful-state subset reporting',
        'negative_control':'Flip one top-level output on a separate preserved pilot and require proof rejection',
        'timeouts_seconds_each':{'mapping':120,'equivalence':120},'workers':8,'no_retry_or_sample_replacement':True,
        'pilot_scope':'First source previously tested on two libraries; parser flag adaptation and all pilot failures preserved. Engineering confirmation, not an independent blind test.',
        'claim_scope':'No native zero-shot crosslibrary generation, new training, independent synthesis-tool family, physical PPA, or target-spec functional correctness claim. Both recipes use Yosys/ABC; library corners differ.',
        'yosys_version':subprocess.run([str(YOSYS),'-V'],capture_output=True,text=True,check=True).stdout.strip(),
        'source_sha256':{str(path):sha(path) for path in files}}
    target=OUT/'frozen_protocol.json'
    if target.exists():protocol['created_utc']=read(target)['created_utc'];assert read(target)==protocol
    else:write(target,protocol)
    write(OUT/'source_samples.json',sources)


def verify():
    protocol=read(OUT/'frozen_protocol.json');assert all(sha(path)==h for path,h in protocol['source_sha256'].items())
    assert all(sha(r['path'])==r['sha256'] for r in protocol['sources'])
    return protocol


def run():
    protocol=verify();negative_control();tasks=[(i,t,r) for i in range(N) for t in TARGETS for r in RECIPES]
    results=[];status('running',completed=0,total=len(tasks))
    with ProcessPoolExecutor(max_workers=8) as executor:
        for future in as_completed([executor.submit(one,task) for task in tasks]):
            result=future.result();results.append(result)
            if len(results)%16==0:
                status('running',completed=len(results),total=len(tasks),success=sum(r['status']=='success' for r in results))
                print(json.dumps({'completed':len(results),'success':sum(r['status']=='success' for r in results)}),flush=True)
    results.sort(key=lambda r:(r['attempt'],r['target'],r['recipe']));write(OUT/'all_results.json',results);summarize()


def summarize():
    verify();results=read(OUT/'all_results.json');assert len(results)==N*len(TARGETS)*len(RECIPES)
    summary=[];flat=[]
    for target in TARGETS:
        for recipe in RECIPES:
            group=[r for r in results if r['target']==target and r['recipe']==recipe]
            assert len(group)==N
            valid=[r for r in group if r.get('status')=='success']
            maps=[r['mapping']['seconds'] for r in group if 'mapping' in r]
            proofs=[r['equivalence']['seconds'] for r in group if 'equivalence' in r]
            counts=[r['pin_audit']['cell_count'] for r in group if 'pin_audit' in r]
            summary.append({'target':target,'recipe':recipe,'attempts':N,'mapping_pass':sum(r['mapping_pass'] for r in group),
                'target_pin_audit_pass':sum(r['target_pin_audit_pass'] for r in group),'equivalence_pass':sum(r['equivalence_pass'] for r in group),
                'all_checks_pass':len(valid),'source_model_unresolved_cases':sum(bool(r.get('source_functional_model_unresolved_cells')) for r in group),
                'mapping_seconds_median':statistics.median(maps) if maps else None,'equivalence_seconds_median':statistics.median(proofs) if proofs else None,
                'mapped_cells_min':min(counts) if counts else None,'mapped_cells_median':statistics.median(counts) if counts else None,'mapped_cells_max':max(counts) if counts else None,
                'failure_breakdown':json.dumps(dict(Counter(r.get('failure_stage') for r in group if r.get('status')!='success')),sort_keys=True)})
    for r in results:
        flat.append({'attempt':r['attempt'],'target':r['target'],'recipe':r['recipe'],'status':r['status'],'failure_stage':r.get('failure_stage'),
            'mapping_pass':r['mapping_pass'],'pin_audit_pass':r['target_pin_audit_pass'],'equivalence_pass':r['equivalence_pass'],
            'mapped_cells':r.get('pin_audit',{}).get('cell_count'),'proven_equiv_points':r.get('proven_equiv_points'),
            'unproven_equiv_points':r.get('unproven_equiv_points'),'mapping_seconds':r.get('mapping',{}).get('seconds'),
            'equivalence_seconds':r.get('equivalence',{}).get('seconds')})
    write_csv(OUT/'summary.csv',summary);write_csv(OUT/'per_case.csv',flat)
    write(OUT/'failures.json',[r for r in results if r['status']!='success'])
    status('complete',completed=len(results),total=len(results),success=sum(r['status']=='success' for r in results))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('freeze','run','summarize'));args=parser.parse_args();globals()[args.action]()
