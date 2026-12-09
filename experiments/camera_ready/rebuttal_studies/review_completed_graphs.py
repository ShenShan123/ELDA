"""Independent checks and presentation for the frozen completion reassessment."""
import argparse
import json
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

import reassess_completed_graphs as run
from audit_frozen import HERE, read, sha, write, write_csv
import materialized_graph_views as v


@lru_cache(None)
def historical_ledger(method):
    return read(run.REPAIR/'models'/method.lower()/'attempts.json')


def historical_one(task):
    method,i=task
    receipt=historical_ledger(method)[i]
    if not receipt['repair_success'] or not all(receipt[f'repaired_yosys_{s}_pass'] for s in ('read','check','synth')):
        return None
    target=run.REPAIR/'models'/method.lower()/'attempts'/f'attempt_{i:04d}'/'candidate.repaired.v'
    assert target.exists(),(method,i)
    r={'method':method,'attempt':i,'path':str(target),'sha256':sha(target)}
    r['post']=v.extract(v.parse_verilog(target))
    assert r['post']['cell_driver_load']['node_count']==receipt['cell_count'],(method,i)
    for key in ('incidences','cell_pairs','cell_ids'):r['post'].pop(key)
    return r


def native_tools(i):
    base=run.OUT/'attempts/ELDA'/f'attempt_{i:04d}'
    dest=base/'harmonized_tools';dest.mkdir(exist_ok=True)
    receipt=dest/'receipt.json'
    if receipt.exists():return read(receipt)
    source=read(base/'report.json')['verilog_path']
    import re
    name=re.findall(r'\bmodule\s+(\w+)\s*\(',Path(source).read_text())[-1]
    result=run.repair_runner()(Path(source),module_name=name,output_dir=dest,liberty=run.LIB,yosys_bin=run.YOSYS)
    result.update({'attempt':i,'verilog_sha256':sha(source)})
    write(receipt,result);return result


def supplement(workers):
    root=run.OUT
    protocol={'purpose':'Report actual historical completion artifacts as well as paired v4 replay; harmonize native three-stage tool commands',
        'historical_cohorts':'AutoGraph phase4,G2PT phase6,DiGress epoch12 per archived repair audit. DiGress epoch12 is NOT Table1 epoch20.',
        'historical_stage':'v2: Parse archived named-pin Verilog unchanged ONLY for ledger repair_success and all3toolpass; file existence alone insufficient. Verify cell count vs ledger. Retain original receipts; no new completion for supplemental panel',
        'native_tools':'Run same read/check-assert/synth/check-assert commands used for new v4 baseline materialization on all1024 native artifacts',
        'source_sha256':{str(Path(__file__)):sha(__file__),**{str(run.REPAIR/'models'/m/'attempts.json'):sha(run.REPAIR/'models'/m/'attempts.json') for m in ('autograph','g2pt','digress')}}}
    target=root/'supplement_protocol.json'
    if target.exists():assert read(target)==protocol
    else:write(target,protocol)
    target=root/'historical_completion_features.jsonl'
    with ProcessPoolExecutor(max_workers=workers,initializer=run.initialize) as pool:
        if not target.exists():
            objects=[r for r in pool.map(historical_one,[(m,i) for m in run.CACHES for i in range(1024)],chunksize=4) if r is not None]
            run.dump_rows(target,objects)
        if not (root/'native_harmonized_tools.json').exists():
            receipts=list(pool.map(native_tools,range(1024),chunksize=2));write(root/'native_harmonized_tools.json',receipts)
    receipts=read(root/'native_harmonized_tools.json')
    assert len(receipts)==1024 and all(all(r[f'yosys_{s}_pass'] for s in ('read','check','synth')) for r in receipts)
    objects=run.rows(target);ref=run.rows(root/'reference.jsonl');train=run.rows(root/'training.jsonl')
    native=[r for r in run.rows(root/'candidates.jsonl') if r['method']=='ELDA' and r['all_three_tool_pass']]
    groups={m:[r for r in objects if r['method']==m] for m in run.CACHES}
    groups['ELDA']=native;counts={m:len(rr) for m,rr in groups.items()}
    common=min(counts.values());result=[]
    for name in run.VIEWS:
        rf=[r[name] for r in ref];sigma=run.train_sigma2([r[name] for r in train])
        x=np.stack([run.degree_vector(f) for f in rf]);xx=run.kernel_mean(x,x,sigma)
        for selection,n in [('historical_all',None),('historical_common_first_n',common)]:
            result.extend(run.summarize(name,rf,{m:[r['post'][name] for r in rr[:n]] for m,rr in groups.items()},sigma,counts,selection,xx))
    write_csv(root/'historical_completion_metrics.csv',result)
    write(root/'historical_cohort_scope.json',{'method_n':counts,'DiGress':'epoch12 archived materialization; not paired with Table1 epoch20 raw graphs',
        'new_v4_panel':'Main panel uses exactTable1rawinputs and fixed v4 code, allowing paired before/after.',
        'native_same_three_stage_assert_checks':sum(all(r[f'yosys_{s}_pass'] for s in ('read','check','synth')) for r in receipts)})


def roundtrip(path):
    from elda.datamodules.data.circuit_source_net_schema import serialize_source_net,decode_source_net
    from tools.export_v2_pin_slot_strict import build_strict_records,emit_strict
    import torch
    import gru_endpoint_pilot as p
    tok,_=p.runtime();g=torch.load(path,map_location='cpu',weights_only=False)
    payload=serialize_source_net(g,net_id=139,boundary_stub_id=140,label_to_cell=tok.label_to_cell,pin_specs=tok.pin_specs)
    for s in payload['sources']:s['endpoint_type']='NET' if s['source_kind']=='CELL_OUTPUT' else 'BOUNDARY_STUB'
    graph=decode_source_net(payload,net_id=139,boundary_stub_id=140,cell_to_label=v.mapping())
    records,drivers,loads,*_=build_strict_records(graph,net_id=139,boundary_stub_id=140,
        label_to_cell=tok.label_to_cell,liberty=v.specifications(),multidriver_policy='error')
    with tempfile.TemporaryDirectory(prefix='elda_reference_roundtrip_') as tmp:
        target=Path(tmp)/'ref.v'
        emit_strict(records,drivers,loads,output_path=target,module_name='reference_roundtrip',liberty=v.specifications(),multidriver_policy='error')
        before=v.payload_ir(payload);after=v.parse_verilog(target)
        assert v.wiring_signature(before)==v.wiring_signature(after),path
        av,bv=v.extract(before),v.extract(after)
        for key in run.VIEWS:
            left,right=av[key],bv[key]
            # Net renaming permutes bipartite net-node indices, which are not semantic identities.
            assert sorted(zip(left['labels'],left['degrees']))==sorted(zip(right['labels'],right['degrees'])),(path,key)
            for field in ('node_count','edge_count','component_count','lcc_ratio','edge_density','h_a2'):
                assert left[field]==right[field],(path,key,field)
    return {'path':path,'passed':True}


def tests():
    with tempfile.TemporaryDirectory(prefix='elda_view_tests_') as tmp:
        target=Path(tmp)/'fixture.v'
        target.write_text('module top(a,y,z);\n input a;\n output y;\n output z;\n BUF_X1 u_0(.A(a),.Z(y));\n BUF_X1 u_1(.A(a),.Z(z));\nendmodule\n')
        f=v.extract(v.parse_verilog(target))
        assert f['cell_driver_load']['edge_count']==0 and f['cell_driver_load']['component_count']==2
        assert f['cell_net_coincidence']['edge_count']==1
        target.write_text('module top(a,y,z);\n input a;\n output y;\n output z;\n BUF_X1 u_0(.A(a),.Z(n));\n NAND2_X1 u_1(.A1(n),.A2(n),.ZN(z));\n assign y=n;\nendmodule\n')
        f=v.extract(v.parse_verilog(target));assert f['cell_driver_load']['edge_count']==1
        assert f['endpoint_fanout_hist']['cell_output_source|2']==1
        assert f['cell_outdegree_hist']=={'1':1,'0':1}
    return {'shared_PI_not_cell_edge':True,'PO_alias_not_internal_load':True,'two_pins_one_cell_fanout_distinct':True}


def review(workers):
    root=run.OUT;protocol=read(root/'frozen_protocol.json')
    assert all(sha(path)==h for path,h in protocol['source_sha256'].items())
    reference=run.rows(root/'reference.jsonl');train=run.rows(root/'training.jsonl');candidates=run.rows(root/'candidates.jsonl')
    checks=tests();paths=[r['path'] for r in reference[:256]]+[r['path'] for r in train]
    target=root/'reference_export_roundtrip.json'
    if target.exists():roundtrips=read(target)
    else:
        with ProcessPoolExecutor(max_workers=workers,initializer=run.initialize) as executor:
            roundtrips=list(executor.map(roundtrip,paths,chunksize=4))
        write(target,roundtrips)
    assert len(roundtrips)==512 and all(x['passed'] for x in roundtrips)
    checks['canonical_reference_actual_export_roundtrips']=len(roundtrips)
    # Verify feature relationships independently of the extraction implementation.
    import networkx as nx
    for row in candidates:
        if not row['post_available']:continue
        assert sha(row['verilog_path'])==row['verilog_sha256']
        for name in run.VIEWS:
            feature=row['post'][name];g=nx.Graph();g.add_nodes_from(range(feature['node_count']));g.add_edges_from(feature['edges'])
            assert list(dict(g.degree()).values())==feature['degrees']
            assert nx.number_connected_components(g)==feature['component_count']
            assert max(map(len,nx.connected_components(g)))/g.number_of_nodes()==feature['lcc_ratio']
            assert g.number_of_edges()==feature['edge_count']
    checks['all_materialized_graph_counts_verified_networkx']=True
    metrics=list(__import__('csv').DictReader((root/'post_completion_metrics.csv').open()))
    for row in metrics:
        rr=[r[row['view']] for r in reference]
        cc=[r['post'][row['view']] for r in candidates if r['method']==row['method'] and r['post_available'] and r['all_three_tool_pass']][:int(row['n'])]
        for name,key in [('node_W1','node_count'),('edge_W1','edge_count'),('density_W1','edge_density'),('LCC_W1','lcc_ratio')]:
            value=wasserstein_distance([f[key] for f in rr],[f[key] for f in cc]);assert abs(float(row[name])-value)<1e-8,(row,name)
        component=wasserstein_distance([f['component_count'] for f in rr],[f['component_count'] for f in cc])/max(np.mean([f['component_count'] for f in rr]),1)
        assert abs(float(row['refmean_component_W1'])-component)<1e-8
        frac=wasserstein_distance([f['component_count']/f['node_count'] for f in rr],[f['component_count']/f['node_count'] for f in cc])
        assert abs(float(row['component_fraction_W1'])-frac)<1e-8
        assert -1e-10<=float(row['degree_MMD2'])<=2+1e-10
    checks['all_post_W1_verified_scipy']=True
    # Direct, non-blocked Gaussian computation on a fixed fixture subset checks kernel formula.
    for name in run.VIEWS:
        a=np.stack([run.degree_vector(r[name]) for r in reference[:13]])
        b=np.stack([run.degree_vector(r[name]) for r in train[:17]])
        sigma=read(root/'calibration.json')['sigma2'][name]
        def k(x,y):return np.exp(-((x[:,None,:]-y[None,:,:])**2).sum(-1)/(2*sigma)).mean()
        assert abs(run.mmd2(a,b,sigma)-(k(a,a)+k(b,b)-2*k(a,b)))<1e-12
    checks['fixed_kernel_direct_formula_verified']=True
    historical=run.rows(root/'historical_completion_features.jsonl')
    for method in run.CACHES:
        expected={i for i,r in enumerate(historical_ledger(method)) if r['repair_success'] and all(r[f'repaired_yosys_{s}_pass'] for s in ('read','check','synth'))}
        actual={r['attempt'] for r in historical if r['method']==method}
        assert actual==expected,(method,len(actual),len(expected))
    checks['historical_artifact_eligibility_matches_all_ledger_receipts']=True
    failures=read(root/'failures.json')
    checks['failures_disclosed']=len(failures)
    write(root/'INDEPENDENT_REVIEW.json',{'passed':True,'checks':checks,
         'source_sha256':{str(Path(__file__)):sha(__file__)},
         'scope':'Deterministic scientific consistency checks; no claim of functional equivalence or new independent generator seeds.'})


def present():
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=run.OUT;data=list(csv.DictReader((root/'post_completion_metrics.csv').open()))
    focus=[r for r in data if r['view']=='cell_driver_load' and r['selection']=='all_tool_pass']
    names=[r['method'] for r in focus];colors=['#999999','#4c78a8','#f2a541','#25936f']
    fig,axes=plt.subplots(1,3,figsize=(11,3.6))
    for ax,key,label in zip(axes,['degree_MMD2','refmean_component_W1','LCC_W1'],['Degree MMD²','Normalized component-count W1','LCC-ratio W1']):
        values=[float(r[key]) for r in focus];ax.bar(names,values,color=colors)
        ax.set_title(label,fontsize=10);ax.tick_params(axis='x',labelrotation=20);ax.set_ylabel('Lower is better')
        for j,value in enumerate(values):ax.text(j,value,f'{value:.4g}',ha='center',va='bottom',fontsize=8)
        ax.margins(y=.18)
    fig.suptitle('Realized cell driver–load graphs vs. canonical Source–Demand reference',fontsize=11)
    fig.text(.5,.015,'All three-stage Yosys-passing artifacts; baselines include fixed v4 completion. Coverage is reported separately.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.06,1,.92]);fig.savefig(root/'post_completion_topology.pdf');fig.savefig(root/'post_completion_topology.png',dpi=150);plt.close(fig)
    lines=['% Realized circuits, canonical SD reference, shared training kernel. See coverage.csv.','\\begin{tabular}{lrrrr}','\\toprule','Method & $n/1024$ & Degree MMD$^2$ & Norm. comp. $W_1$ & LCC $W_1$ \\\\','\\midrule']
    for r in focus:
        method=r['method']+(' + fixed completion' if r['method']!='ELDA' else ' (native)')
        lines.append(f"{method} & {r['n']} & {float(r['degree_MMD2']):.5f} & {float(r['refmean_component_W1']):.5f} & {float(r['LCC_W1']):.5f} "+'\\\\')
    lines.extend(['\\bottomrule','\\end{tabular}'])
    (root/'post_completion_topology.tex').write_text('\n'.join(lines)+'\n')
    write(root/'PRESENTATION_SCOPE.json',{'primary_view':'cell_driver_load','secondary_views':'All three views and all metrics retained in CSV.',
        'caption':'Same canonical SD reference IDs and training-only kernel per view; all cell nodes retained inclisolates; no PI/PO vertices; each cell-output-to-cell-input relation is one undirected simple edge. Shared PI co-loads are not connected. PO aliases do not change topology or internal fanout. Post-completion results concern the generator plus fixed v4 adapter; raw/SD connectivity is not invariant. Missing/failed attempts and unequal available n are reported separately.',
        'rank_scope':'Point estimates, no population-level superiority or functional-equivalence claim.'})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    supplement(args.workers);review(args.workers);present()
