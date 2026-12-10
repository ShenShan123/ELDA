"""Degree MMD2 of the new128-attempt cohort, preserving original graph views."""
from pathlib import Path
from collections import Counter
import json

import networkx as nx
import numpy as np
import torch
from scipy.spatial.distance import cdist

from audit_frozen import HERE,read,sha,write,write_csv,payload_feature,complete
from correct_evaluation_views import RAW,NATIVE,degree_vector,kernel_mean,mmd2

ROOT=HERE/'run_20261029_small_g2pt_repeat'
OUT=ROOT/'degree_original_views'
CAL=HERE/'run_20261025/evaluation_corrections/calibration.json'


def rows(path):return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def nx_feature(nodes,edges):
    graph=nx.Graph();graph.add_nodes_from(nodes)
    graph.add_edges_from((u,v) for u,v in edges if u!=v and u in graph and v in graph)
    return {'node_count':len(graph),'degrees':[graph.degree[n] for n in nodes]}


def direct_kernel(x,y,s):
    value=0.
    for i in range(0,len(x),128):value+=np.exp(-cdist(x[i:i+128],y,'sqeuclidean')/(2*s)).sum()
    return float(value/(len(x)*len(y)))


def run():
    OUT.mkdir(exist_ok=True)
    files=[Path(__file__),HERE/'audit_frozen.py',HERE/'correct_evaluation_views.py',CAL,
        RAW/'reference_dedup11392.jsonl',NATIVE/'native_v61_reference_rows_dedup11390.jsonl',
        RAW/'generated_g2pt_labeled_e25_best.jsonl',ROOT/'RECOVERY_STATUS.json',OUT/'frozen_protocol.json',
        HERE/'repeat_degree_original_views.py',HERE.parents[1]/'paper/scripts/compute_unified_dedup11390_reference_metrics.py',
        ROOT/'provenance_recovery/supplement_protocol.json']
    for method in ('ELDA_small','G2PT'):
        for i in range(128):
            folder=ROOT/f'{method}/attempts/attempt_{i:04d}'
            files.append(folder/'report.json')
            files.extend([folder/'payload.json',folder/'decoded_graph.pt'] if method=='ELDA_small' else [folder/'graph.json'])
    protocol={'purpose':'Add actual Degree MMD2 for new128-attempt small/G2PT cohort without graph completion or view conversion',
        'views':{'ELDA_small':'Original native source-demand incidence graph, retaining all source nodes',
                 'G2PT':'Raw cell/net graph, respecting actual explicit node IDs and isolated nodes; no pin completion'},
        'legacy_sensitivity':'Separately reproduce historical reader nodes0..n-1 and drop out-of-range edges. Noncontiguous explicit IDs can change degrees under that old reader; neither result is selected by score.',
        'revision':'V1 stopped before aggregate scores because raw reader ID conventions differ; V2 freezes actual-ID primary plus labeled legacy sensitivity before any MMD result',
        'kernel':'Biased Gaussian MMD2 over normalized degree histograms, degree>=256 capped at256; fixed original256-training calibration per view',
        'reference':'Same11390 reference IDs, respectively original raw and native representations',
        'populations':['all_available_graphs','equal_available_graph_n','equal_typed_composition_n'],
        'coverage':'Degree needs no type labels: include graph-valid G2PT outputs with missing labels in the main degree panel; retain all128 denominator',
        'selection':'No retraining/resampling/checkpoint selection; every prespecified population reported',
        'cross_view_ranking_supported':False,
        'provenance_exception':'Original repeat exporter file changed; this supplement consumes only frozen saved graph/payload artifacts, without exporting',
        'source_sha256':{str(f):sha(f) for f in files}}
    dest=OUT/'supplement_protocol_v2.json'
    if dest.exists():assert read(dest)==protocol
    else:write(dest,protocol)
    # Confirm raw JSON degree extraction against16 existing historical cache rows.
    historical=rows(RAW/'generated_g2pt_labeled_e25_best.jsonl')
    for row in historical[:16]:
        obj=read(row['path']);feature=nx_feature(list(range(len(obj['nodes']))),obj['edges'])
        assert np.array_equal(degree_vector(feature),degree_vector(row['feature']))
    features={};coverage=[];typed_features={};legacy=[];legacy_typed=[];gaps=0;dropped_edges=0
    for method in ('ELDA_small','G2PT'):
        fs=[];ts=[]
        for i in range(128):
            folder=ROOT/f'{method}/attempts/attempt_{i:04d}';r=read(folder/'report.json')
            eligible=complete(r) if method=='ELDA_small' else r['graph_parse_complete']
            typed=eligible if method=='ELDA_small' else r['typed_complete']
            coverage.append({'method':method,'attempt':i,'degree_eligible':eligible,'typed_complete':typed,'reason':r.get('failure_stage') or r.get('reason') or ''})
            if not eligible:continue
            if method=='ELDA_small':
                f=payload_feature(read(folder/'payload.json'))
                graph=torch.load(folder/'decoded_graph.pt',weights_only=False,map_location='cpu')
                independent=nx_feature(list(range(int(graph.num_nodes))),graph.edge_index.cpu().t().tolist())
                assert f['node_count']==independent['node_count'] and f['degrees']==independent['degrees']
            else:
                obj=read(folder/'graph.json');f=nx_feature(obj['nodes'],obj['edges'])
                old=nx_feature(list(range(len(obj['nodes']))),obj['edges']);legacy.append(old)
                if typed:legacy_typed.append(old)
                if set(obj['nodes'])!=set(range(len(obj['nodes']))):gaps+=1
                dropped_edges+=sum(not (0<=u<len(obj['nodes']) and 0<=v<len(obj['nodes'])) for u,v in obj['edges'])
            fs.append(f)
            if typed:ts.append(f)
        features[method]=fs;typed_features[method]=ts
    common=min(map(len,features.values()));typed_common=min(map(len,typed_features.values()))
    cal=read(CAL);summary=[];details={}
    for method in ('ELDA_small','G2PT'):
        native=method=='ELDA_small'
        reference=rows((NATIVE/'native_v61_reference_rows_dedup11390.jsonl') if native else (RAW/'reference_dedup11392.jsonl'))
        assert len(reference)==11390
        x=np.stack([degree_vector(r['feature']) for r in reference]);s=cal['native_sigma2' if native else 'raw_sigma2']
        xx=kernel_mean(x,x,s)
        # Independent SciPy pairwise-distance implementation verifies the kernel.
        independent_xx=direct_kernel(x,x,s);assert abs(independent_xx-xx)<1e-12
        populations=[('all_available_graphs',features[method],False),('equal_available_graph_n',features[method][:common],False),
                     ('equal_typed_composition_n',typed_features[method][:typed_common],False)]
        if method=='G2PT':populations += [('all_available_graphs',legacy,True),('equal_available_graph_n',legacy[:common],True),('equal_typed_composition_n',legacy_typed[:typed_common],True)]
        for population,fs,legacy_mode in populations:
            y=np.stack([degree_vector(f) for f in fs])
            value=mmd2(x,y,s,xx)
            independent=independent_xx+direct_kernel(y,y,s)-2*direct_kernel(x,y,s)
            assert abs(value-independent)<1e-12
            summary.append({'method':method,'view':'native_source_demand' if native else 'raw_cell_net_legacy_indexing' if legacy_mode else 'raw_cell_net_explicit_IDs','population':population,
                'attempts':128,'degree_available':len(features[method]),'typed_complete':len(typed_features[method]),
                'distribution_n':len(fs),'reference_n':11390,'sigma2':s,'degree_MMD2':value,'cross_view_rank_supported':False})
        details[method]={'degree_available':len(features[method]),'typed_complete':len(typed_features[method]),
            'reference_kernel':xx,'sigma2':s}
    details['G2PT']['noncontiguous_ID_graphs']=gaps;details['G2PT']['edges_dropped_by_legacy_reader']=dropped_edges
    write_csv(OUT/'summary.csv',summary);write_csv(OUT/'coverage.csv',coverage)
    assert all(sha(f)==h for f,h in protocol['source_sha256'].items())
    write(OUT/'audit.json',{'passed':True,'all128_attempts_each_retained':True,'all_saved_graph_degrees_checked_networkx':True,
        'historical_G2PT_cache_extraction_reproduced':16,'all_MMD2_verified_with_independent_scipy_distances':True,
        'degree_and_type_count_MMD_distinguished':True,'no_completion_or_view_conversion':True,
        'own_view_training_bandwidth_fixed':True,'no_cross_view_rank_claim':True,'artifact_sources_unchanged':True,
        'legacy_indexing_sensitivity_separate':True,'noncontiguous_G2PT_graphs':gaps,'edges_dropped_by_legacy_reader':dropped_edges})
    write(OUT/'results.json',{'summary':summary,'details':details,'protocol':protocol})
    print(json.dumps(summary),flush=True)


if __name__=='__main__':run()
