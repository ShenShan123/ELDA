"""Fixed-pool, multi-design scaffold scaling. No generator training/sampling."""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import random
import resource
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import torch

from audit_frozen import HERE, WORK, REPO, read, write, write_csv, sha

OUT=HERE/'run_20261029_assembly_scaling'
BASE=WORK/'eda_synthesis_baselines'
OLD=BASE/'results/source_net_v61/full_design_stitch/random100_medium_n1900_3500_strict_20260724'
PYTHON='/path/to/conda/envs/autograph/bin/python'
BINS=[(2000,4000),(4000,8000),(8000,16000),(16000,32000)]
_MOD=None


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');write(tmp,value);tmp.replace(path)


def initialize():
    global _MOD
    if _MOD is not None:return _MOD
    torch.set_num_threads(2)
    sys.path[:0]=[str(REPO),str(BASE/'scripts'),str(WORK/'AutoGraph')]
    import prepare_random100_medium_scaffold_experiment as prepare
    import scaffold_replace_v61_generated_all as stitch
    import evaluate_real_scaffold_assembly_complete as material
    import tools.export_assembled_graph_netlist as exporter
    import scaffold_source_pin_metadata as metadata
    prepare.MODELS=('v61',)  # Same unchanged scorer/unique matcher; this study evaluates ELDA only.
    _MOD=(prepare,stitch,material,exporter,metadata)
    return _MOD


class Memory:
    """10ms sampled sum of RSS for this process and live descendants (not PSS)."""
    def __init__(self):
        self.phase='initialization';self.peaks={};self.stop=threading.Event();self.proc=psutil.Process()
    def sample(self):
        total=0
        try:processes=[self.proc,*self.proc.children(recursive=True)]
        except psutil.Error:processes=[self.proc]
        for proc in processes:
            try:total+=proc.memory_info().rss
            except psutil.Error:pass
        self.peaks[self.phase]=max(self.peaks.get(self.phase,0),total)
        self.peaks['overall']=max(self.peaks.get('overall',0),total)
        return total
    def loop(self):
        while not self.stop.wait(.01):self.sample()
    def __enter__(self):
        self.sample();self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start();return self
    def __exit__(self,*args):self.sample();self.stop.set();self.thread.join()
    def set(self,phase):self.sample();self.phase=phase;self.sample()


def execute(item,root,cache,reference_selection=None):
    root.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    prepare,stitch,material,exporter,metadata=initialize()
    lib=Path(exporter.default_nangate45_liberty())
    mapping=prepare.load_label_to_cell(prepare.MAPPING);arities=prepare.load_pin_arities(mapping)
    profiles=torch.load(cache,map_location='cpu',weights_only=False)
    result={'design_id':item['design_id'],'size_bin':item.get('size_bin','preflight'),
            'base_family':item.get('base_family'),'split':item.get('split','train'),
            'target_nodes':item['nodes'],'target_cells':item.get('cells'),
            'target_partitions':item['partitions'],'attempts':1,'status':'running',
            'stage_seconds':{},'graph_assembly_success':False,'export_success':False,'yosys_success':False,
            'started_utc':now(),'exception':None}
    with Memory() as mem:
        try:
            result['runtime_initialization_seconds']=time.perf_counter()-started
            pipeline_start=time.perf_counter();mem.set('retrieval')
            begin=time.perf_counter();selection=prepare.select_for_design(Path(item['manifest']),profiles,arities)
            write(root/'selection.json',selection)
            result['stage_seconds']['retrieval']=time.perf_counter()-begin
            chosen=selection['models']['v61']['selected'];paths={int(r['partition_id']):Path(r['path']) for r in chosen}
            assert len(chosen)==len(set(paths.values()))==item['partitions']
            result['selected_candidates']=len(chosen);result['selected_unique_candidates']=len(set(paths.values()))
            if reference_selection:
                expected={int(r['partition_id']):Path(r['path']) for r in read(reference_selection)['models']['v61']['selected']}
                assert paths==expected,'Historical matching compatibility failed'
                result['historical_selection_identical']=True
            mem.set('assembly');begin=time.perf_counter()
            manifest=torch.load(item['manifest'],map_location='cpu',weights_only=False)
            graph,assembly=stitch.replace_all_generated(manifest,replacement_root=prepare.V61_ROOT,replacement_pattern='',
                partition_ids=sorted(paths),net_id=139,boundary_stub_id=140,selected_paths=paths,
                extra_boundary_policy='merge_constrained',missing_boundary_policy='one_to_many_adapter',
                source_metadata_mode='contract',boundary_matching_policy='endpoint',
                mapping_path=prepare.MAPPING,contract_cache_dir=root/'private_contract_cache')
            graph_path=root/'assembled.pt';torch.save(graph,graph_path);write(root/'assembly_report.json',assembly)
            result['stage_seconds']['assembly']=time.perf_counter()-begin
            labels=graph.x.reshape(-1).tolist();origins=graph.scaffold_node_origin
            cells=[i for i,label in enumerate(labels) if 0<=int(label)<139]
            result.update({'assembled_nodes':int(graph.num_nodes),'assembled_edges_directed_storage':int(graph.edge_index.size(1)),
                'assembled_cells':len(cells),'retained_original_cells':sum(origins[i].startswith('source_keep:') for i in cells),
                'retained_scaffold_nodes':sum(s.startswith('source_keep:') for s in origins),
                'generated_candidate_cells':sum(origins[i].startswith('generated_p') for i in cells),
                'boundary_adapter':{k:assembly.get(k) for k in ('total_missing_target_boundary_count','total_extra_generated_boundary_count',
                    'total_many_to_one_boundary_merge_count','total_one_to_many_boundary_split_count','total_dropped_generated_edge_count',
                    'total_primary_fanout_capacity_violation_count','total_extra_boundary_fanout_violation_count',
                    'total_extra_boundary_same_cell_collision_violation_count','total_extra_boundary_scaffold_component_violation_count')},
                'graph_assembly_success':not assembly['invalid_edge_endpoint'] and assembly['total_missing_target_boundary_count']==0})
            assert result['retained_original_cells']==0,'All-partition replacement must not preserve original cells'
            original=material.run_yosys_flow
            def timed_yosys(*args,**kwargs):
                mem.set('yosys');tool_start=time.perf_counter()
                try:return original(*args,**kwargs)
                finally:
                    result['stage_seconds']['yosys']=time.perf_counter()-tool_start
                    mem.set('materialization')
            material.run_yosys_flow=timed_yosys
            mem.set('materialization');begin=time.perf_counter()
            try:
                export=material.practical_export('V6.1',graph,root/'export',label_to_cell=exporter.load_mapping(prepare.MAPPING),
                    liberty=exporter.parse_liberty_pin_specs(lib),liberty_path=lib,yosys_bin='/opt/OpenROAD/oss-cad-suite/bin/yosys',use_edge_roles=True)
            finally:material.run_yosys_flow=original
            result['stage_seconds']['materialization_excluding_yosys']=time.perf_counter()-begin-result['stage_seconds'].get('yosys',0.)
            result['pipeline_seconds']=time.perf_counter()-pipeline_start
            result['export_success']=bool(export['verilog_emitted'])
            y=export['yosys'];result['yosys_stage_flags']={s:y.get(s) for s in ('yosys_read_verilog_pass','yosys_check_pass','yosys_synth_pass','returncode')}
            result['yosys_success']=all(y.get(k) for k in ('yosys_read_verilog_pass','yosys_check_pass','yosys_synth_pass'))
            result['materializer_repair_ops']=export['materializer_repair_ops']
            result['materializer_repair_breakdown']=export['materializer_repair_breakdown']
            result['status']='success' if result['graph_assembly_success'] and result['export_success'] and result['yosys_success'] else 'failed_checks'
            result['artifact_sha256']={str(p.relative_to(root)):sha(p) for p in (graph_path,root/'selection.json',root/'assembly_report.json',Path(export['verilog_path']))}
        except Exception as error:
            import traceback
            result.update({'status':'exception','exception':repr(error),'traceback':traceback.format_exc()})
        finally:
            mem.sample();result['sampled_process_tree_peak_RSS_bytes']=dict(mem.peaks)
            result['parent_lifetime_ru_maxrss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
            result['worker_wall_seconds']=time.perf_counter()-started;result['finished_utc']=now()
            write(root/'result.json',result)
    return result


def prepare_study():
    OUT.mkdir(exist_ok=True);p,stitch,material,exporter,metadata=initialize()
    inventory_path=BASE/'results/source_net_v61/scaffold_random100_medium_inventory.json'
    inventory=read(inventory_path);eligibility=p.design_eligibility(inventory)
    family={}
    with p.SPLIT_CSV.open() as f:
        for row in csv.DictReader(f):
            if row['design_id'] in family:assert family[row['design_id']]==row['_base_id']
            family[row['design_id']]=row['_base_id']
    rng=random.Random(20261029);selected=[]
    for low,high in BINS:
        available={}
        for row in sorted(inventory,key=lambda r:r['design_id']):
            e=eligibility[row['design_id']]
            if low<=row['nodes']<high and e['whole_design_strict_eligible'] and e['strict_splits']==['test']:
                available.setdefault(family[row['design_id']],[]).append(row)
        assert len(available)>=5,(low,high,len(available))
        for fam in rng.sample(sorted(available),5):
            item=dict(rng.choice(available[fam]));item.update({'base_family':fam,'split':'test','size_bin':f'{low}-{high}','index':len(selected)})
            manifest=torch.load(item['manifest'],map_location='cpu',weights_only=False)
            source=Path(manifest['source_graph_path']);graph=torch.load(source,map_location='cpu',weights_only=False)
            assert int(graph.num_nodes)==item['nodes'] and len(manifest['partition_records'])==item['partitions']
            item['cells']=int(((graph.x.reshape(-1)>=0)&(graph.x.reshape(-1)<139)).sum().item())
            item['source_graph_path']=str(source);item['mapped_netlist_path']=str(metadata.resolve_mapped_netlist(source))
            item['source_sha256']=sha(source);item['manifest_sha256']=sha(item['manifest']);item['mapped_netlist_sha256']=sha(item['mapped_netlist_path'])
            item['output_dir']=str(OUT/'designs'/f"{item['index']:02d}_{item['design_id']}")
            assert item['partitions']<=1024
            selected.append(item)
    # All candidates retained. Cache compatibility is structural, not outcome-based.
    cache_path=OLD/'cache/candidate_profiles.pt';cache=torch.load(cache_path,map_location='cpu',weights_only=False)
    profiles=cache['v61']['profiles'];assert len(profiles)==1024 and not cache['v61']['failures']
    arities=p.load_pin_arities(p.load_label_to_cell(p.MAPPING));bank=[];start=time.perf_counter()
    for i,profile in enumerate(profiles):
        actual=p.candidate_profile(Path(profile['path']),arities)
        assert all(actual[k]==v for k,v in profile.items() if k!='candidate_index'),(i,'cached profile mismatch')
        bank.append({'candidate_index':i,'path':profile['path'],'sha256':sha(profile['path'])})
    write(OUT/'candidate_bank.json',bank)
    bank_digest=hashlib.sha256(json.dumps(bank,sort_keys=True).encode()).hexdigest()
    write(OUT/'preparation.json',{'candidate_profile_verification_seconds':time.perf_counter()-start,'pool_n':len(bank),'pool_unchanged':True})
    write(OUT/'selected_designs.json',selected)
    # Keep bank preparation outside per-design cost; every request loads the identical frozen profile cache.
    write(OUT/'selection_policy.json',{'seed':20261029,'bins':BINS,'n_per_bin':5,'selection':'Uniform base-family then variant, strict-clean held-out test split, without replacement within each bin; families may recur across bins',
        'within_bin_unique_family':True,'cross_bin_independence_not_claimed':True,'designs_selected_before_any_test_run':True,
        'candidate_bank_sha256':bank_digest,'candidate_profile_cache':str(cache_path),'candidate_profile_cache_sha256':sha(cache_path)})
    print(json.dumps({'selected':len(selected),'size_ranges':[(min(r['nodes'] for r in selected if r['size_bin']==f'{lo}-{hi}'),max(r['nodes'] for r in selected if r['size_bin']==f'{lo}-{hi}')) for lo,hi in BINS]},indent=2),flush=True)


def preflight():
    initialize();manifest=read(OLD/'experiment_manifest.json')
    item=next(dict(x) for x in manifest['designs'] if x['split']=='train');item['size_bin']='train_preflight'
    result=execute(item,OUT/'preflight',OLD/'cache/candidate_profiles.pt',item['selection_manifest'])
    assert result['status']=='success',result
    old=read(Path(item['design_dir'])/'common_k1024/v61/scaffold_generated_replace_all_report.json')
    a=torch.load(OUT/'preflight/assembled.pt',map_location='cpu',weights_only=False)
    b=torch.load(old['hybrid_graph_path'],map_location='cpu',weights_only=False)
    assert torch.equal(a.x,b.x) and torch.equal(a.edge_index,b.edge_index),'Historical assembly graph compatibility failed'
    write(OUT/'PREFLIGHT.json',{'passed':True,'train_only':True,'historical_candidate_selection_identical':True,'historical_assembly_x_and_edges_identical':True,
        'pipeline_seconds':result['pipeline_seconds'],'sampled_process_tree_peak_RSS_bytes':result['sampled_process_tree_peak_RSS_bytes'],
        'purpose':'Compatibility/timing feasibility only; not included in formal20 test requests or used to change selected designs.'})
    print('Training-only preflight passed',result['pipeline_seconds'],flush=True)


def freeze():
    initialize();assert read(OUT/'PREFLIGHT.json')['passed']
    files=[Path(__file__),OUT/'candidate_bank.json',OUT/'selected_designs.json',OUT/'selection_policy.json',OLD/'cache/candidate_profiles.pt']
    for module in list(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if path and str(path).startswith(str(WORK)) and Path(path).suffix=='.py':files.append(Path(path))
    _,_,_,exporter,_=initialize();files.append(Path(exporter.default_nangate45_liberty()))
    cpu=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))
    protocol={'created_utc':now(),'purpose':'Fixed-pool engineering scalability of retrieval+scaffold assembly, not expanded direct AR generation',
        'requests':20,'bins_target_graph_nodes':BINS,'designs_per_bin':5,'all_test_split':True,'candidates':1024,
        'generator_calls':0,'retrieval':'Unchanged common target-aware score and greedy unique matching from originalrandom100; ELDA only',
        'assembly':'Unchanged native v61 allpartition replacement, source metadata contract, endpoint matching, constrained extra merge and one-to-many missing adapter',
        'source_contract_cache':'Private initially empty per request; include contract reconstruction in assembly time. No existing contract cache reused.',
        'export':'Original practical materializer with native role/pin overlay and full repair ledger; original Yosys read/check/synth/check. No new P&R.',
        'timing':'One new process perdesign, sequential workloads; report runtime init separately, retrieval/assembly/materialization/Yosys and pipeline. No model load or candidate generation included.',
        'memory':'Sample sum of current worker+live descendants RSS every10ms, byphase and overall, including resident runtime/profilebank. Not PSS or CSM-only memory.',
        'limits':{'worker_wall_seconds':1200,'process_tree_RSS_bytes':8*2**30,'no_retry_or_replacement':True},
        'hardware':{'CPU':cpu,'threads_torch':2,'OMP_NUM_THREADS':2,'OPENBLAS_NUM_THREADS':1,'GPU_required':False,'shared_host':True},
        'inference':'All n=5 finite engineering requests reported inclfailures, raw and assembled sizes, repair/adapter costs and source provenance; no untested design complexity or functional equivalence claim.',
        'source_sha256':{str(path):sha(path) for path in sorted(set(files))}}
    target=OUT/'frozen_protocol.json'
    if target.exists():
        previous=read(target);protocol['created_utc']=previous['created_utc'];assert previous==protocol
    else:write(target,protocol)
    print('Protocol frozen',flush=True)


def verify():
    protocol=read(OUT/'frozen_protocol.json')
    assert all(sha(path)==h for path,h in protocol['source_sha256'].items())
    return protocol


def worker(index):
    protocol=verify();items=read(OUT/'selected_designs.json');item=items[index]
    assert sha(item['manifest'])==item['manifest_sha256']
    assert sha(item['source_graph_path'])==item['source_sha256']
    assert sha(item['mapped_netlist_path'])==item['mapped_netlist_sha256']
    result=execute(item,Path(item['output_dir']),Path(read(OUT/'selection_policy.json')['candidate_profile_cache']))
    return 0 if result['status']=='success' else 1


def environment():
    return {'PATH':str(Path(PYTHON).parent)+':/usr/bin:/bin','LANG':'C.UTF-8','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'2',
            'CUDA_VISIBLE_DEVICES':'','XDG_CACHE_HOME':'/tmp/elda_assembly_scaling_cache','MPLCONFIGDIR':'/tmp/elda_assembly_scaling_mpl'}


def supervise():
    protocol=verify();items=read(OUT/'selected_designs.json');results=[]
    for item in items:
        root=Path(item['output_dir']);root.mkdir(parents=True,exist_ok=True)
        if (root/'supervision.json').exists():results.append(read(root/'result.json'));continue
        assert not (root/'result.json').exists(),'Unaccounted interrupted request; retain as failure, do not retry silently'
        begin=time.perf_counter();peak=0;abort=None
        with (root/'worker.log').open('w') as log:
            child=subprocess.Popen([PYTHON,'-u',str(Path(__file__)),'worker','--index',str(item['index'])],env=environment(),cwd=WORK,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            process=psutil.Process(child.pid)
            while child.poll() is None:
                rss=0
                try:processes=[process,*process.children(recursive=True)]
                except psutil.Error:processes=[]
                for proc in processes:
                    try:rss+=proc.memory_info().rss
                    except psutil.Error:pass
                peak=max(peak,rss)
                elapsed=time.perf_counter()-begin
                atomic(OUT/'JOB_STATUS.json',{'stage':'running','updated_utc':now(),'supervisor_pid':os.getpid(),'worker_pid':child.pid,
                    'current_design':item['design_id'],'current_bin':item['size_bin'],'completed':len(results),'planned':len(items),
                    'current_elapsed_seconds':elapsed,'current_process_tree_peak_RSS_bytes':peak})
                if elapsed>protocol['limits']['worker_wall_seconds']:abort='time_budget'
                if peak>protocol['limits']['process_tree_RSS_bytes']:abort='memory_budget'
                if abort:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                    break
                time.sleep(.25)
        duration=time.perf_counter()-begin
        if not (root/'result.json').exists():
            write(root/'result.json',{'design_id':item['design_id'],'size_bin':item['size_bin'],'base_family':item['base_family'],
                'target_nodes':item['nodes'],'target_cells':item['cells'],'target_partitions':item['partitions'],
                'status':'resource_or_process_failure','exception':abort or f'exit{child.returncode}',
                'graph_assembly_success':False,'export_success':False,'yosys_success':False,'stage_seconds':{}})
        result=read(root/'result.json');result['cold_process_wall_seconds']=duration
        result['supervisor_sampled_process_tree_peak_RSS_bytes']=peak;result['supervisor_abort_reason']=abort
        write(root/'result.json',result);write(root/'supervision.json',{'exit_code':child.returncode,'elapsed_seconds':duration,'peak_RSS_bytes':peak,'abort':abort})
        results.append(result);atomic(OUT/'results.partial.json',results)
        print(json.dumps({'completed':len(results),'total':len(items),'design':item['design_id'],'status':result['status'],'seconds':duration}),flush=True)
    write(OUT/'results.json',results);summarize()


def summarize():
    protocol=verify();items=read(OUT/'selected_designs.json');results=[read(Path(item['output_dir'])/'result.json') for item in items]
    assert len(results)==20
    def stats(values,prefix):
        if not values:return {prefix+'_min':None,prefix+'_median':None,prefix+'_max':None}
        return {prefix+'_min':min(values),prefix+'_median':statistics.median(values),prefix+'_max':max(values)}
    summary=[]
    for low,high in BINS:
        group=[r for r in results if r['size_bin']==f'{low}-{high}'];assert len(group)==5
        row={'target_node_bin':f'{low}-{high}','requests':5,'graph_success':sum(r['graph_assembly_success'] for r in group),
            'export_success':sum(r['export_success'] for r in group),'yosys_success':sum(r['yosys_success'] for r in group)}
        for key in ('target_nodes','target_cells','target_partitions','assembled_nodes','assembled_cells','pipeline_seconds','cold_process_wall_seconds','supervisor_sampled_process_tree_peak_RSS_bytes','materializer_repair_ops'):
            row.update(stats([r[key] for r in group if key in r],key))
        for phase in ('retrieval','assembly','materialization_excluding_yosys','yosys'):
            row.update(stats([r['stage_seconds'][phase] for r in group if phase in r['stage_seconds']],phase+'_seconds'))
        summary.append(row)
    write_csv(OUT/'summary.csv',summary)
    flat=[]
    for r in results:
        flat.append({**{k:v for k,v in r.items() if not isinstance(v,(dict,list))},**{'seconds_'+k:v for k,v in r.get('stage_seconds',{}).items()}})
    keys=sorted(set().union(*(r.keys() for r in flat)));write_csv(OUT/'per_design.csv',[{k:r.get(k) for k in keys} for r in flat])
    atomic(OUT/'JOB_STATUS.json',{'stage':'complete','updated_utc':now(),'requests':20,'success':sum(r['status']=='success' for r in results),
        'no_generator_training_sampling':True,'no_request_replacement':True})
    print('Study complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','preflight','freeze','worker','supervise','summarize'));parser.add_argument('--index',type=int);args=parser.parse_args()
    if args.action=='worker':sys.exit(worker(args.index))
    else:globals()[{'prepare':'prepare_study'}.get(args.action,args.action)]()
