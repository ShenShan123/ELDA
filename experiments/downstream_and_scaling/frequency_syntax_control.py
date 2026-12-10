"""Complete the archived policy x mask table without changing any LM output."""
from __future__ import annotations
import argparse,ast,csv,datetime,hashlib,json,math,multiprocessing,random,sys,time,types
from pathlib import Path
from collections import OrderedDict,Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from audit_frozen import HERE,HF,read,write,sha,write_csv,complete

WORK=HERE.parents[2]
LEGACY=WORK/'AutoGraph'
DATA=WORK/'data/CIRCUIT_SOURCE_NET_PARTITION_V6_1_CLEAN_COMPACT_LOAD'
PILOT=WORK/'eda_synthesis_baselines/scripts/run_sourcenet_v61_free_run_pilot.py'
TABLE=WORK/'eda_synthesis_baselines/results/source_net_v61/d2_policy_main_n1024/field_frequency/field_frequency_table_trainlimit20000.json'
LIB=Path('/opt/OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib')
OUT=HERE/'run_20261028_frequency_syntax'
_RUNTIME=None

def status(stage,**kw):
    write(OUT/'STATUS.json',{'stage':stage,'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw})

def runtime():
    global _RUNTIME
    if _RUNTIME is not None:return _RUNTIME
    import torch
    from transformers import LogitsProcessor
    sys.path.insert(0,str(LEGACY))
    for name,rel in (('autograph','autograph'),('autograph.datamodules','autograph/datamodules'),('autograph.datamodules.data','autograph/datamodules/data'),('circuit_kahypar','circuit_kahypar')):
        if name not in sys.modules:
            module=types.ModuleType(name);module.__path__=[str(LEGACY/rel)];sys.modules[name]=module
    from elda.datamodules.data.circuit_source_net_v61_tokenizer import CircuitSourceNetV61Tokenizer
    from elda.datamodules.data.circuit_pin_slot_tokenizer import PinSlotSpec
    from circuit_kahypar.pin_spec_table import CellPinSpecTable
    from tools.export_v2_pin_slot_strict import load_mapping
    meta=torch.load(DATA/'meta.pre_strict_no_cross_duplicate.pt',map_location='cpu',weights_only=False)
    mapping=load_mapping(DATA/'mapping_v61.txt')
    table=CellPinSpecTable(liberty_path=LIB,allow_fallback=True);table.pre_register_cells(mapping.values())
    specs={};names={'__EXCESS__','__UNKNOWN__'}
    for cell in mapping.values():
        s=table.get_cell_pin_spec(cell);specs[cell]=PinSlotSpec(inputs=list(s.inputs),outputs=list(s.outputs),min_required_outputs=int(s.min_required_outputs));names.update(s.inputs);names.update(s.outputs)
    tok=CircuitSourceNetV61Tokenizer(max_length=24576,net_id=int(meta['net_id']),boundary_stub_id=int(meta['boundary_stub_id']),label_to_cell=mapping,pin_specs=specs)
    tok.set_num_nodes(int(meta['max_num_nodes']));tok.set_pin_name_vocab(sorted(names));tok.set_num_node_and_edge_types(int(meta['boundary_stub_id'])+1,4)
    source=LEGACY/'autograph/models/seq_models.py'
    node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='SourceNetV61Grammar')
    ns={'torch':torch,'math':math,'OrderedDict':OrderedDict,'LogitsProcessor':LogitsProcessor}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
    node=next(n for n in ast.parse(PILOT.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='sample_field_frequency_sequence')
    _RUNTIME=tok,ns['SourceNetV61Grammar'],node
    return _RUNTIME

def sample(mode,index,max_length=24576):
    import torch
    tok,Grammar,node=runtime()
    # Execute the historical sampler function byte-for-byte at AST level;
    # only its grammar-constructor mask selection is overridden.
    def make_grammar(*args,**kw):
        kw['mask_mode']=mode
        return Grammar(*args,**kw)
    ns={'torch':torch,'random':random,'argparse':argparse,'SourceNetV61Grammar':make_grammar}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(PILOT),'exec'),ns)
    return ns['sample_field_frequency_sequence'](tok,argparse.Namespace(max_length=max_length),read(TABLE),20260629+index)

def freeze():
    OUT.mkdir(exist_ok=True)
    files=[Path(__file__),PILOT,TABLE,LIB,LEGACY/'autograph/models/seq_models.py',LEGACY/'autograph/datamodules/data/circuit_source_net_v61_tokenizer.py',LEGACY/'autograph/datamodules/data/circuit_source_net_v61_schema.py',LEGACY/'tools/export_v2_pin_slot_strict.py',LEGACY/'tools/export_assembled_graph_netlist.py',LEGACY/'tools/validate_exported_netlist_structure.py',DATA/'meta.pre_strict_no_cross_duplicate.pt',DATA/'mapping_v61.txt']
    for name in ('ELDA','ELDA_Syntax','FrequencySampler'):files += [HF/'attempts'/name/'attempts.csv',HF/'attempts'/name/'run_metadata.json']
    with (HF/'attempts/FrequencySampler/attempts.csv').open() as f:rows=list(csv.DictReader(f))
    short=[int(r['attempt']) for r in rows if int(r['sequence_length'])<=4096][:4]
    p={'name':'Archived ELDA/Frequency policy x full/syntax mask completion','attempts':1024,'seed':'20260629+attempt','max_length':24576,'mask':'v61_syntax_only','start':'SOS only','LM_generation':False,'new_training':False,'retry_repair_replacement':False,
       'frequency_table':'Original frozen20000-training-object field table; no re-estimation','probability_policy':'Historical Python random.choices over ALL grammar-legal tokens; per-field count, global count, then1 fallback. Historical Frequency metadata top_k20 is NOT applied by its implementation; do not describe rows as matched-topk or solely learned logits.',
       'preflight':{'full_prefix_indices':list(range(8)),'full_prefix_tokens':1024,'full_complete_indices':short,'syntax_LM_replay_indices':list(range(16)),'policy':'Compatibility tests only; exact complete replay on first4 archived short sequences selected by length, not success. Freeze before any new Frequency+Syntax outputs.'},
       'evaluation':'Same historical tokenizer audit, strict exporter, validator, then all3Yosys stages; all1024attempts retained. Completion means parsed AND endpoint complete, also report parsed separately.',
       'analysis':'Report all4cells and finite-budget success risk differences. Interaction is between historical probability/sampling policies and mask, not a percentage attribution of validity. Paired seed bootstrap exploratory; fixed checkpoints and field table.',
       'limitations':['Historical LM arms reused; no new LM sampling','Prefix/selected complete replay supports compatibility, not proof of all historic execution identity','LM topk20 vs Frequency all-legal categorical is an additional policy difference'],
       'source_sha256':{str(p):sha(p) for p in files}}
    target=OUT/'frozen_protocol.json'
    if target.exists():assert read(target)==p
    else:write(target,p)
    status('protocol_frozen',attempts=1024)
    return p

def check():
    p=read(OUT/'frozen_protocol.json');assert all(sha(k)==v for k,v in p['source_sha256'].items());return p

def parity_one(kind,index):
    import torch
    torch.set_num_threads(1)
    tok,G,_=runtime()
    method='ELDA_Syntax' if kind=='syntax_replay' else 'FrequencySampler'
    old=torch.load(HF/'attempts'/method/'attempts'/f'attempt_{index:04d}'/'tokens.pt',map_location='cpu',weights_only=False).reshape(-1)
    if kind=='syntax_replay':
        g=G(tok,1,'cpu',mask_mode='v61_syntax_only');state=g.states[0]
        for position,token in enumerate(old.tolist()[1:],1):
            assert token in g._allowed(state),(kind,index,position,token,state['expect'])
            g._advance(state,token)
        return {'kind':kind,'attempt':index,'tokens_checked':len(old)-1,'passed':True}
    limit=min(len(old),1024) if kind=='full_prefix' else 24576
    new=sample('v61_d0_topology_safe',index,limit)
    expected=old[:limit] if kind=='full_prefix' else old
    if not torch.equal(new,expected):
        n=min(len(new),len(expected));positions=(new[:n]!=expected[:n]).nonzero().reshape(-1).tolist()
        raise AssertionError({'kind':kind,'attempt':index,'new_length':len(new),'old_length':len(expected),'first_mismatch':positions[:1]})
    folder=OUT/'preflight'/f'{kind}_{index:04d}';folder.mkdir(parents=True,exist_ok=True);torch.save(new,folder/'tokens.pt')
    return {'kind':kind,'attempt':index,'tokens_checked':len(new),'passed':True}

def preflight(workers):
    p=check()
    if (OUT/'preflight.json').exists():assert read(OUT/'preflight.json')['passed'];return
    jobs=[('full_prefix',i) for i in p['preflight']['full_prefix_indices']]+[('full_complete',i) for i in p['preflight']['full_complete_indices']]+[('syntax_replay',i) for i in p['preflight']['syntax_LM_replay_indices']]
    results=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(parity_one,*j) for j in jobs]
        for f in as_completed(futures):
            results.append(f.result());print({'preflight_complete':len(results),'planned':len(jobs)},flush=True)
    write(OUT/'preflight.json',{'passed':True,'checks':results,'protocol_sha256':sha(OUT/'frozen_protocol.json')});status('preflight_passed',checks=len(results))

def one(index):
    import torch
    torch.set_num_threads(1)
    folder=OUT/'attempts'/f'attempt_{index:04d}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'report.json'
    if path.exists():
        row=read(path);assert row['protocol_sha256']==sha(OUT/'frozen_protocol.json');return row
    tok,_,_=runtime();started=time.monotonic()
    row={'attempt':index,'seed':20260629+index,'token_decode_valid':False,'native_complete':False,'strict_pass':False,'yosys_valid':False,'failure_stage':'','no_retry':True,'no_repair':True,'protocol_sha256':sha(OUT/'frozen_protocol.json')}
    try:
        sequence=sample('v61_syntax_only',index);torch.save(sequence,folder/'tokens.pt')
        row.update(sequence_length=len(sequence),generation_seconds=time.monotonic()-started,EOS_terminated=int(sequence[-1])==tok.eos)
        row.update(tok.audit_tokens(sequence));row['native_complete']=complete(row)
        if not row.get('token_decode_valid'):row['failure_stage']='token_decode'
        elif not row['native_complete']:row['failure_stage']='endpoint_object_invalid'
        else:
            from tools.export_v2_pin_slot_strict import build_strict_records,emit_strict
            from tools.export_assembled_graph_netlist import parse_liberty_pin_specs,run_yosys_flow
            from tools.validate_exported_netlist_structure import validate_verilog
            payload,_=tok.parse_tokens(sequence);write(folder/'payload.json',payload)
            graph=tok.decode(sequence);torch.save(graph,folder/'decoded_graph.pt')
            lib=parse_liberty_pin_specs(LIB)
            records,drivers,loads,summary,multi=build_strict_records(graph,net_id=tok.net_id,boundary_stub_id=tok.boundary_stub_id,label_to_cell=tok.label_to_cell,liberty=lib,multidriver_policy='error')
            netlist=folder/'candidate.verify_only.v';name=f'frequency_syntax_{index:04d}'
            emit_strict(records,drivers,loads,output_path=netlist,module_name=name,liberty=lib,multidriver_policy='error')
            structural=validate_verilog(netlist,module_name=name,liberty_path=LIB,generated_gate_count=len(records))
            row.update(strict_summary=summary,structural=structural)
            row['strict_pass']=bool(not multi and not summary.get('strict_missing_required_input_pins',0) and not summary.get('strict_missing_min_output_count',0) and not summary.get('deterministic_split_count',0) and not structural.get('hard_failure',False) and not structural.get('same_net_reused_within_cell_count',0))
            if row['strict_pass']:
                y=run_yosys_flow(verilog_path=netlist,module_name=name,output_dir=folder,liberty_path=LIB,yosys_bin='/opt/OpenROAD/oss-cad-suite/bin/yosys');row['yosys']=y;row['yosys_valid']=bool(y.get('yosys_read_verilog_pass') and y.get('yosys_check_pass') and y.get('yosys_synth_pass'))
            row['failure_stage']='' if row['strict_pass'] and row['yosys_valid'] else 'strict_export' if not row['strict_pass'] else 'yosys'
    except Exception as exc:row.update(failure_stage='generation_or_export_exception',error=repr(exc))
    row['seconds']=time.monotonic()-started;write(path,row);return row

def run(workers):
    check();assert read(OUT/'preflight.json')['passed']
    rows=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(one,i) for i in range(1024)]
        for i,f in enumerate(as_completed(futures),1):
            rows.append(f.result())
            if i%32==0 or i==1024:status('sampling',completed=i,planned=1024);print({'completed':i,'planned':1024},flush=True)
    write(OUT/'all_attempts.json',sorted(rows,key=lambda r:r['attempt']))

def evaluate():
    import numpy as np
    check();new=read(OUT/'all_attempts.json');assert [r['attempt'] for r in new]==list(range(1024))
    groups={}
    for method in ('ELDA','ELDA_Syntax','FrequencySampler'):
        with (HF/'attempts'/method/'attempts.csv').open() as f:raw=list(csv.DictReader(f))
        rows=[]
        for r in raw:
            a={k:(v.lower()=='true' if v.lower() in ('true','false') else int(v or 0) if k in ('source_budget_violation','same_cell_same_net_reuse') else v) for k,v in r.items()};a['native_complete']=complete(a);rows.append(a)
        groups[method]=rows
    groups['Frequency_Syntax']=new
    summaries=[]
    for name,rows in groups.items():
        assert len(rows)==1024
        c=Counter()
        for r in rows:
            c['parsed']+=bool(r.get('token_decode_valid'));c['native_complete']+=bool(r.get('native_complete'));c['strict_pass']+=bool(r.get('strict_pass'));c['strict_Yosys']+=bool(r.get('strict_pass') and r.get('yosys_valid'))
            if not r.get('token_decode_valid'):c['generation_decode_incomplete']+=1
            elif not r.get('native_complete'):c['endpoint_object_invalid']+=1
            elif not r.get('strict_pass'):c['export_or_strict_failure']+=1
            elif not r.get('yosys_valid'):c['tool_failure']+=1
        summary={'method':name,'attempts':1024,**{k:c[k] for k in ('parsed','native_complete','strict_pass','strict_Yosys','generation_decode_incomplete','endpoint_object_invalid','export_or_strict_failure','tool_failure')}}
        assert sum(summary[k] for k in ('strict_Yosys','generation_decode_incomplete','endpoint_object_invalid','export_or_strict_failure','tool_failure'))==1024
        summaries.append(summary)
    write_csv(OUT/'summary.csv',summaries)
    count={r['method']:r['strict_Yosys'] for r in summaries}
    write_csv(OUT/'matrix.csv',[{'probability_policy':'ELDA learned LM,top-k20','syntax_success':count['ELDA_Syntax'],'full_success':count['ELDA'],'attempts_each':1024},{'probability_policy':'Field-frequency all-legal categorical','syntax_success':count['Frequency_Syntax'],'full_success':count['FrequencySampler'],'attempts_each':1024}])
    arrays={k:np.array([bool(r.get('strict_pass') and r.get('yosys_valid')) for r in rows],dtype=float) for k,rows in groups.items()}
    draw=np.random.default_rng(20261028).integers(0,1024,(5000,1024))
    contrasts=[]
    for name,d in (('Full minus Syntax under ELDA',arrays['ELDA']-arrays['ELDA_Syntax']),('Full minus Syntax under Frequency',arrays['FrequencySampler']-arrays['Frequency_Syntax']),('ELDA minus Frequency under Full',arrays['ELDA']-arrays['FrequencySampler']),('ELDA minus Frequency under Syntax',arrays['ELDA_Syntax']-arrays['Frequency_Syntax']),('Policy x mask difference-in-differences',(arrays['ELDA']-arrays['ELDA_Syntax'])-(arrays['FrequencySampler']-arrays['Frequency_Syntax']))):
        lo,hi=np.quantile(d[draw].mean(1)*100,[.025,.975]);contrasts.append({'contrast':name,'difference_percentage_points':float(d.mean()*100),'exploratory95_low_pp':float(lo),'exploratory95_high_pp':float(hi)})
    write_csv(OUT/'contrasts.csv',contrasts);status('evaluated')

def audit():
    import torch
    check();tok,_,_=runtime();rows=read(OUT/'all_attempts.json')
    for r in rows:
        path=OUT/'attempts'/f"attempt_{r['attempt']:04d}"/'tokens.pt'
        if path.exists():
            a=tok.audit_tokens(torch.load(path,map_location='cpu',weights_only=False));assert complete(a)==r['native_complete'];assert a['token_decode_valid']==r['token_decode_valid']
        if r.get('yosys_valid'):
            y=r['yosys'];assert all(y.get(k) for k in ('yosys_read_verilog_pass','yosys_check_pass','yosys_synth_pass'));log=Path(y['log']).read_text();assert 'ERROR:' not in log
    write(OUT/'audit.json',{'passed':True,'all1024attempts_retained':True,'token_audits_rebuilt':True,'archive_sources_unchanged':True,'sampler':'Exact historical AST function; only mask-constructor mode changes','preflight':read(OUT/'preflight.json'),'interpretation':'2x2 probability-policy x mask completion,not pure architecture attribution or100%validity percentage decomposition'});status('complete',attempts=1024)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('freeze','preflight','run','evaluate','audit','pipeline'));p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    if a.action=='pipeline':freeze();preflight(a.workers);run(a.workers);evaluate();audit()
    elif a.action in ('preflight','run'):globals()[a.action](a.workers)
    else:globals()[a.action]()
if __name__=='__main__':main()
