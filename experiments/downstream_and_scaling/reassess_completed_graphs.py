"""Frozen-output, paired completion reassessment. No generator is run or selected."""
from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import io
import json
import multiprocessing
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from audit_frozen import HERE, HF, REPO, WORK, read, sha, w1, write, write_csv
from correct_evaluation_views import RAW, NATIVE, rows, degree_vector, train_sigma2, kernel_mean, mmd2
import materialized_graph_views as view

OUT = HERE/'run_20261028_completion_reassessment'
REPAIR = WORK/'eda_synthesis_baselines/reports/final_baseline/deterministic_repair_burden_20260630'
LIB = Path('/opt/OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib')
YOSYS = '/opt/OpenROAD/oss-cad-suite/bin/yosys'
CACHES = {'AutoGraph':'generated_autograph_labeled_llama_s_e20_best.jsonl',
          'G2PT':'generated_g2pt_labeled_e25_best.jsonl','DiGress':'generated_digress_full.jsonl'}
VIEWS = ('cell_driver_load','cell_net_bipartite','cell_net_coincidence')
_TOK = None


def status(stage, **kw):
    write(OUT/'STATUS.json', {'stage':stage,'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw})


def dump_rows(path, data):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        for r in data: f.write(json.dumps(r,separators=(',',':'))+'\n')
    tmp.replace(path)


def initialize():
    global _TOK
    torch.set_num_threads(1)
    from gru_endpoint_pilot import runtime
    _TOK,_=runtime()


def load_graph(path):
    data=Path(path).read_bytes()
    if Path(path).suffix=='.pt':
        g=torch.load(io.BytesIO(data),map_location='cpu',weights_only=False)
        n=int(g.num_nodes); labels=g.x.reshape(-1).tolist() if g.x is not None and g.x.numel()==n else None
        edges=g.edge_index.t().tolist()
    else:
        g=json.loads(data);n=len(g['nodes']);labels=g.get('node_types');edges=g.get('edges',[])
        if not isinstance(labels,list) or len(labels)!=n: labels=None
    return n,edges,labels,hashlib.sha256(data).hexdigest()


def reference_one(path):
    from elda.datamodules.data.circuit_source_net_schema import serialize_source_net
    data=Path(path).read_bytes(); g=torch.load(io.BytesIO(data),map_location='cpu',weights_only=False)
    payload=serialize_source_net(g,net_id=139,boundary_stub_id=140,label_to_cell=_TOK.label_to_cell,pin_specs=_TOK.pin_specs)
    ir=view.payload_ir(payload); result=view.extract(ir)
    raw=view.raw_projection(int(g.num_nodes),g.edge_index.t().tolist(),g.x.reshape(-1).tolist())
    # Large provenance sets aren't required by the distribution calculation.
    for key in ('incidences','cell_pairs','cell_ids'): result.pop(key)
    return {'path':path,'source_sha256':hashlib.sha256(data).hexdigest(),'raw_coincidence':raw['feature'],**result}


def source_items():
    output=[]
    for method,cache in CACHES.items():
        entries=rows(RAW/cache); by={}
        for row in entries:
            p=Path(row['path']); index=int(re.search(r'(\d+)(?:_graph)?\.(?:pt|json)$',p.name)[1])
            assert index not in by;by[index]=row
        assert all(0<=i<1024 for i in by)
        output.extend((method,i,by.get(i)) for i in range(1024))
    return output


def repair_runner():
    path=REPO/'paper/scripts/evaluate_neutral_raw_netlist_baselines.py'
    fn=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='run_yosys_stages')
    ns={'Path':Path,'subprocess':subprocess}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
    return ns['run_yosys_stages']


def set_retention(pre,post):
    pre=set(map(tuple,pre));post=set(map(tuple,post));union=pre|post
    return {'before':len(pre),'after':len(post),'intersection':len(pre&post),
            'retention':len(pre&post)/len(pre) if pre else None,
            'jaccard':len(pre&post)/len(union) if union else 1.0}


def candidate_one(task):
    method,i,cache=task; dest=OUT/'attempts'/method/f'attempt_{i:04d}';dest.mkdir(parents=True,exist_ok=True)
    target=dest/'report.json'
    if target.exists(): return read(target)
    r={'method':method,'attempt':i,'raw_available':cache is not None,'pre_typed':False,'post_available':False,
       'all_three_tool_pass':False,'error':'','reused_historical_completion':False}
    if cache is None:
        r['error']='No frozen decoded raw graph in Table1 cohort';write(target,r);return r
    path=cache['path'];r['raw_path']=path
    try:
        n,edges,labels,h=load_graph(path);r['source_sha256']=h
        try:
            pre=view.raw_projection(n,edges,labels);r['pre']=pre['feature'];r['pre_typed']=True
        except ValueError as error: r['pre_error']=str(error);pre=None
        f=view.repair_functions(); normalized,ops=f['undirected_edges'](edges,n)
        records,drivers,loads,counts=f['build_repaired_records'](node_count=n,edges=normalized,labels=labels,
            label_to_cell={v:k for k,v in view.mapping().items()},liberty=view.specifications(),net_id=139,boundary_stub_id=140,normalize_ops=ops)
        ir=view.records_ir(records,drivers,loads);r['repair_counts']=counts
        archive=REPAIR/'models'/method.lower()/'attempts'/f'attempt_{i:04d}'/'candidate.repaired.v'
        same=archive.exists() and view.wiring_signature(ir)==view.wiring_signature(view.parse_verilog(archive))
        r['historical_wiring_matches']=same
        if same:
            artifact=archive;r['reused_historical_completion']=True
            ledger=read(REPAIR/'models'/method.lower()/'attempts.json')[i]
            r['historical_sample_id']=ledger['sample_id']
            r['tools']={f'yosys_{s}_pass':bool(ledger[f'repaired_yosys_{s}_pass']) for s in ('read','check','synth')}
            r['tool_log_sha256']={s:sha(archive.parent/f'yosys_{s}.log') for s in ('read','check','synth')}
        else:
            from tools.export_v2_pin_slot_strict import emit_strict
            artifact=dest/'candidate.repaired.v';module=f'reassessed_{method.lower()}_{i:04d}'
            emit_strict(records,drivers,loads,output_path=artifact,module_name=module,liberty=view.specifications(),multidriver_policy='error')
            r['tools']=repair_runner()(artifact,module_name=module,output_dir=dest,liberty=LIB,yosys_bin=YOSYS)
            r['tool_log_sha256']={s:sha(dest/f'yosys_{s}.log') for s in ('read','check','synth')}
        actual=view.parse_verilog(artifact)
        assert view.wiring_signature(ir)==view.wiring_signature(actual),'Replay/export wiring mismatch'
        r['post']=view.extract(actual);r['post_available']=True
        r['all_three_tool_pass']=all(r['tools'][f'yosys_{s}_pass'] for s in ('read','check','synth'))
        r['verilog_path']=str(artifact);r['verilog_sha256']=sha(artifact)
        if pre:
            r['incidence_change']=set_retention(pre['incidences'],r['post']['incidences'])
            r['cell_pair_change']=set_retention(pre['cell_pairs'],r['post']['cell_pairs'])
            r['cell_count_preserved']=set(pre['cell_ids'])==set(r['post']['cell_ids'])
        for key in ('incidences','cell_pairs','cell_ids'):r['post'].pop(key)
    except Exception as error:
        import traceback
        r['error']=repr(error);r['traceback']=traceback.format_exc()
    write(target,r);return r


def native_one(i):
    dest=OUT/'attempts/ELDA'/f'attempt_{i:04d}';dest.mkdir(parents=True,exist_ok=True)
    target=dest/'report.json'
    if target.exists(): return read(target)
    base=HF/'attempts/ELDA/attempts'/f'attempt_{i:04d}'
    artifact=base/'candidate.verify_only.v';payload=read(base/'payload.json')
    a=view.payload_ir(payload);b=view.parse_verilog(artifact)
    assert view.wiring_signature(a)==view.wiring_signature(b),f'Native payload/export mismatch {i}'
    post=view.extract(b)
    for key in ('incidences','cell_pairs','cell_ids'):post.pop(key)
    report=read(base/'report.json')
    r={'method':'ELDA','attempt':i,'raw_available':True,'pre_typed':True,'post_available':True,
       'all_three_tool_pass':bool(report['yosys_valid']),'error':'','reused_historical_completion':True,
       'payload_export_equivalent':True,'raw_path':str(base/'payload.json'),'source_sha256':sha(base/'payload.json'),
       'verilog_path':str(artifact),'verilog_sha256':sha(artifact),'post':post,
       'pre':post['cell_net_coincidence']}
    write(target,r);return r


def freeze():
    OUT.mkdir(exist_ok=True)
    sources=[Path(__file__),HERE/'materialized_graph_views.py',LIB,
             REPO/'paper/scripts/evaluate_deterministic_repair_burden.py',
             REPO/'paper/scripts/evaluate_neutral_raw_netlist_baselines.py',
             REPO/'tools/export_v2_pin_slot_strict.py',REPO/'elda/datamodules/data/circuit_source_net_schema.py',
             RAW/'reference_dedup11392.jsonl',NATIVE/'native_v61_reference_rows_dedup11390.jsonl',
             HERE/'run_20261025/evaluation_corrections/frozen_protocol.json',
             *[RAW/p for p in CACHES.values()]]
    p={'purpose':'Paired frozen-output completion reassessment; no training, sampling, result-driven filtering or replacement',
       'cohorts':CACHES,'attempts_each':1024,'reference_n':11390,
       'reference':'Same11390 source IDs; post reference is canonical existing Source-Demand serialization, not original incidence graph',
       'calibration':'Same256 training IDs frozen on20261025; positive median squared degree-histogram distance separately per view, shared methods',
       'pre_view':'Typed-cell coincidence: directcell links plus cliques of cells sharing a noncell vertex; not driver/load topology',
       'post_views':{'cell_driver_load':'All cells inclisolates; undirected simple driver-to-input edges. No PI/POvertices/co-loadcliques.',
                     'cell_net_bipartite':'All cells+physical connected nets; no PI/POvertices. Shared output aliases unioned.',
                     'cell_net_coincidence':'Same physical nets collapsed into cell-neighbor cliques; auxiliary incidence diagnostic.'},
       'paired_pre_post':'Same raw incidence reference and raw training kernel for both stages, typed pairs only; ELDA raw-reference rows diagnostic if reference invariance fails',
       'fanout':'All Liberty output endpoints inclunconnectedzero outputs + physical PIs; internal input-pin demands only; distinct from celloutdegree to uniqueinternalrecipientcells',
       'repair':'Unchanged v4 algorithm. Reuse historical artifact only on exact typed-pin wiring/PI signature match; otherwise materialize and run unchanged threeYosysstages.',
       'DiGress_cohort_warning':'Table1 phase9_full_optional_e20 differs from historicalrepair phase9_full_optional_e20_epoch12; repair Table1 frozen cohort anew',
       'missing_labels':'No pre-stage role/type inference; preserve and disclose coverage. Post adapter may impute as originally defined.',
       'reporting':'All usable outputs and equal first common usable n; all failures retained over1024. Post advantages belong to generator+adapter.',
       'preflight':'SharedPO/pin-vs-cell-fanout fixture,20 real-reference cache checks,1 native export and first candidate per generic method checked before aggregate evaluation; all3 generic first-sample replays differed from archived wiring, so new v4 tool runs may be required beyond DiGress.',
       'metrics':['DegreeMMD2','nodeW1','edgeW1','densityW1','refmeanComponentW1','W1(C/N)','LCCW1','hA2meanRatio','typeDegreeTV','endpointFanoutTV','cellOutdegreeTV'],
       'source_sha256':{str(f):sha(f) for f in sources}}
    path=OUT/'frozen_protocol.json'
    if path.exists():assert read(path)==p
    else:write(path,p)


def collect(workers):
    ref=rows(RAW/'reference_dedup11392.jsonl');train=read(HERE/'run_20261025/evaluation_corrections/frozen_protocol.json')['training_objects']
    assert len(ref)==11390 and len(train)==256 and not set(train)&{r['path'] for r in ref}
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
        for name,paths in [('reference',[r['path'] for r in ref]),('training',train)]:
            target=OUT/f'{name}.jsonl'
            if target.exists():continue
            status('extracting_'+name,total=len(paths));result=[]
            for k,r in enumerate(pool.map(reference_one,paths,chunksize=8)):
                result.append(r)
                if k%200==0:status('extracting_'+name,completed=k+1,total=len(paths))
            dump_rows(target,result)
        target=OUT/'candidates.jsonl'
        if not target.exists():
            status('paired_completion_and_tools',total=4096);result=[]
            for k,r in enumerate(pool.map(candidate_one,source_items(),chunksize=1)):
                result.append(r)
                if k%32==0:status('paired_completion_and_tools',completed=k+1,total=4096)
            for k,r in enumerate(pool.map(native_one,range(1024),chunksize=4)):
                result.append(r)
                if k%64==0:status('native_export_equivalence',completed=k+1,total=1024)
            dump_rows(target,result)


def histogram(data,key):
    out=Counter()
    for row in data:out.update(row[key])
    return out


def type_degree(fs):
    result=Counter()
    for f in fs:result.update(f'{t}|{min(d,256)}' for t,d in zip(f['labels'],f['degrees']))
    return result


def summarize(name,reference,candidates,sigma,counts,selection,reference_kernel):
    x=np.stack([degree_vector(f) for f in reference]);refc=[f['component_count'] for f in reference]
    result=[]
    for method,fs in candidates.items():
        c=[f['component_count'] for f in fs]; y=np.stack([degree_vector(f) for f in fs])
        ref_h=[f['h_a2'] for f in reference if f['h_a2'] is not None]
        gen_h=[f['h_a2'] for f in fs if f['h_a2'] is not None]
        r={'view':name,'selection':selection,'method':method,'reference_n':len(reference),'n':len(fs),
           'attempts':1024,'tool_pass_n':counts[method],'degree_sigma2':sigma,
           'degree_MMD2':mmd2(x,y,sigma,reference_kernel),
           'node_W1':w1([f['node_count'] for f in reference],[f['node_count'] for f in fs]),
           'edge_W1':w1([f['edge_count'] for f in reference],[f['edge_count'] for f in fs]),
           'density_W1':w1([f['edge_density'] for f in reference],[f['edge_density'] for f in fs]),
           'refmean_component_W1':w1(refc,c)/max(float(np.mean(refc)),1.),
           'component_fraction_W1':w1([f['component_count']/f['node_count'] for f in reference],[f['component_count']/f['node_count'] for f in fs]),
           'LCC_W1':w1([f['lcc_ratio'] for f in reference],[f['lcc_ratio'] for f in fs]),
           'hA2_mean_ratio':float(np.mean(gen_h))/float(np.mean(ref_h)) if gen_h and ref_h and np.mean(ref_h)>0 else None,
           'hA2_reference_defined_n':len(ref_h),'hA2_generated_defined_n':len(gen_h),
           'type_degree_TV':view.functions()['tv'](type_degree(reference),type_degree(fs))}
        result.append(r)
    return result


def evaluate():
    status('evaluating_fixed_views')
    ref=rows(OUT/'reference.jsonl');train=rows(OUT/'training.jsonl');allrows=rows(OUT/'candidates.jsonl')
    native_cache={r['path']:r for r in rows(NATIVE/'native_v61_reference_rows_dedup11390.jsonl')}
    raw_cache={r['path']:r for r in rows(RAW/'reference_dedup11392.jsonl')}
    invariance=Counter();examples=[]
    for row in ref:
        path=row['path'];nf=native_cache[path]['feature'];canonical=row['cell_net_coincidence']
        cached=view.raw_projection(nf['node_count'],nf['edges'],nf['labels'])['feature']
        assert cached==canonical,('Canonical serialization/cache disagreement',path)
        a=row['raw_coincidence'];b=canonical
        invariance['objects']+=1
        for key in ('degrees','component_count','lcc_ratio'):
            if a[key]!=b[key]:invariance['raw_vs_canonical_'+key+'_mismatch']+=1
        for key in ('component_count','lcc_ratio'):
            if raw_cache[path]['feature'][key]!=nf[key]:invariance['original_table1_raw_vs_native_'+key+'_mismatch']+=1
        if a!=b and len(examples)<10:
            examples.append({'path':path,'raw_cells':a['node_count'],'raw_components':a['component_count'],
                             'canonical_components':b['component_count'],'raw_degree':a['degrees'],'canonical_degree':b['degrees']})
    write(OUT/'view_invariance_audit.json',{'counts':dict(invariance),'examples':examples,
          'canonical_matches_native_cache_all11390':True,'raw_native_topology_rank_permitted':False,
          'reason':'Same-object raw incidence/canonical SD serialization is not connectivity invariant. Post panel uses canonical SD reference explicitly.'})
    groups={m:[r for r in allrows if r['method']==m] for m in [*CACHES,'ELDA']}
    coverage=[];counts={};post={}
    for m,rr in groups.items():
        assert len(rr)==1024 and sorted(r['attempt'] for r in rr)==list(range(1024))
        post[m]=[r for r in rr if r['post_available'] and r['all_three_tool_pass']];counts[m]=len(post[m])
        coverage.append({'method':m,'attempts':1024,'raw_available':sum(r['raw_available'] for r in rr),
           'typed_pre':sum(r['pre_typed'] for r in rr),'completed':sum(r['post_available'] for r in rr),
           'all_three_tool_pass':counts[m],'reused_archived':sum(r['reused_historical_completion'] for r in rr),
           'new_fixed_adapter_runs':sum(r.get('historical_wiring_matches') is False for r in rr),
           'errors':sum(bool(r['error']) for r in rr)})
    write_csv(OUT/'coverage.csv',coverage)
    result=[];calibration={};common=min(map(len,post.values()))
    for v in VIEWS:
        rf=[r[v] for r in ref];s=train_sigma2([r[v] for r in train]);calibration[v]=s
        x=np.stack([degree_vector(f) for f in rf]);xx=kernel_mean(x,x,s)
        for selection,n in [('all_tool_pass',None),('common_first_n',common)]:
            result.extend(summarize(v,rf,{m:[r['post'][v] for r in rr[:n]] for m,rr in post.items()},s,counts,selection,xx))
    write_csv(OUT/'post_completion_metrics.csv',result)
    fanouts=[]
    for selection,n in [('all_tool_pass',None),('common_first_n',common)]:
        for m,rr in post.items():
            for key in ('endpoint_fanout_hist','cell_outdegree_hist'):
                fanouts.append({'method':m,'selection':selection,'n':len(rr[:n]),'metric':key+'_TV',
                   'value':view.functions()['tv'](histogram(ref,key),histogram([r['post'] for r in rr[:n]],key))})
    write_csv(OUT/'fanout_metrics.csv',fanouts)
    # Paired before/after measures share the original incidence target and kernel.
    rawrf=[r['raw_coincidence'] for r in ref];s=train_sigma2([r['raw_coincidence'] for r in train]);calibration['raw_coincidence']=s
    x=np.stack([degree_vector(f) for f in rawrf]);xx=kernel_mean(x,x,s);paired=[];retention=[]
    for m,rr in groups.items():
        eligible=[r for r in rr if r['pre_typed'] and r['post_available'] and r['all_three_tool_pass']]
        for stage in ('before','after'):
            fs=[r['pre'] if stage=='before' else r['post']['cell_net_coincidence'] for r in eligible]
            paired.extend(summarize('raw_cell_coincidence_target',rawrf,{m:fs},s,counts,stage+'_paired',xx))
        for key in ('incidence_change','cell_pair_change'):
            items=[r[key] for r in eligible if key in r]
            if not items:continue
            before=sum(a['before'] for a in items);inter=sum(a['intersection'] for a in items)
            retention.append({'method':m,'quantity':key,'paired_n':len(items),'before_total':before,
               'after_total':sum(a['after'] for a in items),'intersection_total':inter,
               'micro_retention':inter/before if before else None,
               'mean_per_graph_jaccard':float(np.mean([a['jaccard'] for a in items])),
               'cell_inventory_preserved_n':sum(r.get('cell_count_preserved',False) for r in eligible)})
    write_csv(OUT/'paired_pre_post_metrics.csv',paired);write_csv(OUT/'topology_retention.csv',retention)
    write(OUT/'calibration.json',{'sigma2':calibration,'training_objects':256,'common_n':common,'generated_calibration':False})
    failures=[{'method':r['method'],'attempt':r['attempt'],'error':r['error']} for r in allrows if r['error']]
    write(OUT/'failures.json',failures)
    write(OUT/'DELIVERY_REVIEW.json',{'completed':True,'all4096_attempts_accounted_for':True,
          'all11390_reference_cache_projection_matches':True,'native_payload_export_equivalence_count':sum(r.get('payload_export_equivalent',False) for r in allrows),
          'new_training_or_generator_sampling':False,'raw_to_SD_connectivity_invariant':False,
          'scope':'Post comparisons concern realized circuits and canonical SD reference, not original generator-only topology or functional equivalence.',
          'artifact_sha256':{str(OUT/p):sha(OUT/p) for p in ('post_completion_metrics.csv','paired_pre_post_metrics.csv','fanout_metrics.csv','coverage.csv','topology_retention.csv','view_invariance_audit.json','calibration.json','failures.json')}})
    status('complete',coverage=coverage)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=8);parser.add_argument('--stage',choices=['all','freeze','collect','evaluate'],default='all');args=parser.parse_args()
    freeze()
    if args.stage in ('all','collect'):collect(args.workers)
    if args.stage in ('all','evaluate'):evaluate()


if __name__=='__main__':main()
