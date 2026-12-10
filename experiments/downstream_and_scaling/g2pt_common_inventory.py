"""Common cell-inventory comparison; no topology inference or graph repair.

Follow-up after discovering noninvariant raw/native connectivity projection.
Freeze metrics first, then report every outcome; original archives stay intact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_frozen import HERE, HF, complete, read, sha, w1, write, write_csv
from correct_evaluation_views import NATIVE, RAW, kernel_mean, train_sigma2
from gru_endpoint_pilot import runtime

OUT = HERE / "run_20261028_g2pt_common_inventory"
SMALL = HERE / "run_20261027_p1_capacity_gpu/small"
CAL = HERE / "run_20261025/evaluation_corrections/frozen_protocol.json"
METHODS = ("ELDA", "ELDA_small", "G2PT")


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def inventory(feature):
    labels = feature.get("labels")
    if not isinstance(labels, list) or len(labels) != feature.get("node_count"):
        raise ValueError("Missing cell-type labels: no imputation")
    assert all(isinstance(x, int) and 0 <= x <= 140 for x in labels)
    cells = [x for x in labels if x < 139]
    if not cells: raise ValueError("Empty cell inventory")
    return np.bincount(cells, minlength=139).astype(np.float64)


def freeze():
    p = {"study": "Follow-up common observables after noninvariant cell-connectivity projection; no generator changes",
        "methods": list(METHODS), "attempt_indices": list(range(256)),
        "observable": "139-dimensional cell-type count vector, cell labels0..138; net139/boundary140 omitted. No edges used, no endpoint inference/repair",
        "precondition": "All11390 same-object raw/native reference inventories must match exactly, not just same loader or type IDs",
        "metrics": ["cell-count W1", "cell-type-count Gaussian MMD2", "cell-type-proportion Gaussian MMD2",
                    "pooled per-cell type TV", "distinct-cell-type-count W1", "cell-type entropy W1 in nats"],
        "calibration": "Same256 real training calibration objects as previous fixed-kernel evaluation. Separately for counts/proportions: median strictly positive unordered-pair squared L2, fallback1 if none. Shared by all methods; no generated calibration data",
        "reference": "All11390 historical-lineage deduplicated objects; exact raw/native inventory equivalence required",
        "population": "First256 archived attempts, all coverage/failures retained; report all typed-complete outputs and first common typed-complete count in attempt order",
        "unknown_labels": "UNKNOWN cell type95 remains a type; absent node labels never replaced by zeros or invented cells",
        "uncertainty": "5000 independent generated-output bootstrap replicates for both MMD2 contrasts small-minus-G2PT and full-minus-G2PT; fixed reference/kernel/model, exploratory marginal95% intervals, no multiplicity adjustment",
        "limitations": ["Cell composition only: no statement about connectivity, endpoint completeness, desired functions or PPA",
            "13.43M small and reported13.45M G2PT have unmatched data/optimization/training history",
            "One ELDA-small training seed; no checkpoint/seed/metric selection using this analysis",
            "Diagnostic follow-up motivated by failed projection alignment; not independent confirmation of earlier graph-metric claims"],
        "sources_sha256": {}}
    files = [Path(__file__), HERE / "audit_frozen.py", HERE / "correct_evaluation_views.py", CAL,
        RAW / "reference_dedup11392.jsonl", RAW / "train_source_clean_graph_profiles.jsonl",
        RAW / "generated_g2pt_labeled_e25_best.jsonl", NATIVE / "native_v61_reference_rows_dedup11390.jsonl",
        SMALL / "best.pt", SMALL / "training_complete.json"]
    for method, base in (("ELDA", HF / "attempts/ELDA"), ("ELDA_small", SMALL)):
        for i in range(256):
            d=base/f"attempts/attempt_{i:04d}"
            files += [d/"report.json", d/"decoded_graph.pt", d/"payload.json"]
    p["sources_sha256"]={str(f):sha(f) for f in files}
    path=OUT/"frozen_protocol.json"
    assert not path.exists(), "Never overwrite frozen protocol"
    write(path,p)


def sigma(vectors):
    d=((vectors[:,None,:]-vectors[None,:,:])**2).sum(-1)
    upper=d[np.triu_indices(len(vectors),1)]
    positive=upper[upper>0]
    return float(np.median(positive)) if len(positive) else 1.


def gaussian(x,y,s):
    distance=(x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*x@y.T
    return np.exp(-np.maximum(distance,0)/(2*s))


def run():
    p=read(OUT/"frozen_protocol.json")
    assert all(sha(f)==h for f,h in p['sources_sha256'].items())
    torch.set_num_threads(2);tok,_=runtime();cell_to_label={v:k for k,v in tok.label_to_cell.items()}
    raw=rows(RAW/'reference_dedup11392.jsonl');native=rows(NATIVE/'native_v61_reference_rows_dedup11390.jsonl')
    raw_by={r['path']:inventory(r['feature']) for r in raw}
    assert len(raw_by)==len(native)==11390
    assert set(raw_by)=={r['path'] for r in native}
    failures=[r['path'] for r in native if not np.array_equal(raw_by[r['path']],inventory(r['feature']))]
    write(OUT/'reference_inventory_invariance.json',{'passed':not failures,'same_objects_checked':11390,'mismatches':failures})
    assert not failures, 'Common-observable equivalence failed; stop before any method ranking'
    reference=np.stack([raw_by[r['path']] for r in native])
    wanted=set(read(CAL)['training_objects']);training=[]
    with (RAW/'train_source_clean_graph_profiles.jsonl').open() as f:
        for s in f:
            r=json.loads(s)
            if r['path'] in wanted:training.append(inventory(r['feature']))
    assert len(training)==256 and not wanted & set(raw_by)
    training=np.stack(training);cal={'count_sigma2':sigma(training),'proportion_sigma2':sigma(training/training.sum(1,keepdims=True)),'n':256,'generated_data_used':False}
    write(OUT/'calibration.json',cal)
    vectors,coverage={},[]
    for name in METHODS:
        vs=[]
        if name=='G2PT':
            candidates=rows(RAW/'generated_g2pt_labeled_e25_best.jsonl')[:256]
            for i,r in enumerate(candidates):
                row={'method':name,'attempt':i,'graph_parse_complete':not bool(r.get('error')),'typed_complete':False,'native_complete':None,'strict_yosys':None,'reason':''}
                try:
                    if r.get('error'):raise ValueError(r['error'])
                    v=inventory(r['feature']);vs.append(v);row['typed_complete']=True
                except ValueError as exc:row['reason']=str(exc)
                coverage.append(row)
        else:
            base=SMALL if name=='ELDA_small' else HF/'attempts/ELDA'
            for i in range(256):
                d=base/f'attempts/attempt_{i:04d}';report=read(d/'report.json')
                row={'method':name,'attempt':i,'graph_parse_complete':bool(report.get('token_decode_valid')),'typed_complete':False,'native_complete':complete(report),'strict_yosys':bool(report.get('strict_pass') and report.get('yosys_valid')),'reason':''}
                try:
                    if not complete(report):raise ValueError('Incomplete native output')
                    graph=torch.load(d/'decoded_graph.pt',weights_only=False,map_location='cpu');ls=graph.x.reshape(-1).tolist()
                    v=inventory({'labels':ls,'node_count':len(ls)})
                    payload=read(d/'payload.json');counts=np.zeros(139)
                    for c in payload['cells']:counts[cell_to_label[c['cell_type']]]+=1
                    assert np.array_equal(v,counts)
                    vs.append(v);row['typed_complete']=True
                except ValueError as exc:row['reason']=str(exc)
                coverage.append(row)
        vectors[name]=np.stack(vs)
    common=min(len(v) for v in vectors.values());assert common>1
    summaries,draws=[],{};rng=np.random.default_rng(20261028)
    ref_prop=reference/reference.sum(1,keepdims=True)
    refs={'counts':reference,'proportions':ref_prop}
    ref_entropy=-(np.where(ref_prop>0,ref_prop*np.log(np.maximum(ref_prop,1e-300)),0)).sum(1)
    for pop in ('all_typed_complete','equal_typed_complete_n'):
        for name,all_v in vectors.items():
            v=all_v if pop=='all_typed_complete' else all_v[:common];prop=v/v.sum(1,keepdims=True)
            entropy=-(np.where(prop>0,prop*np.log(np.maximum(prop,1e-300)),0)).sum(1)
            pooled=v.sum(0)/v.sum();ref_pooled=reference.sum(0)/reference.sum()
            row={'method':name,'population':pop,'attempts':256,'typed_complete':len(all_v),'distribution_n':len(v),
                'cell_count_W1':w1(reference.sum(1).tolist(),v.sum(1).tolist()),
                'pooled_cell_type_TV':float(np.abs(pooled-ref_pooled).sum()/2),
                'distinct_type_count_W1':w1((reference>0).sum(1).tolist(),(v>0).sum(1).tolist()),
                'type_entropy_W1_nats':w1(ref_entropy.tolist(),entropy.tolist())}
            for kind,y in [('counts',v),('proportions',prop)]:
                s=cal['count_sigma2' if kind=='counts' else 'proportion_sigma2'];x=refs[kind]
                xx=kernel_mean(x,x,s);within=gaussian(y,y,s);cross=gaussian(y,x,s).mean(1)
                row['type_'+kind+'_MMD2']=float(xx+within.mean()-2*cross.mean())
                if pop=='equal_typed_complete_n':
                    weights=rng.multinomial(common,np.full(common,1/common),size=5000).astype(float)/common
                    draws[name+'_'+kind]=xx+np.einsum('bi,ij,bj->b',weights,within,weights,optimize=True)-2*weights@cross
            summaries.append(row)
    points={r['method']:r for r in summaries if r['population']=='equal_typed_complete_n'};contrasts=[]
    for method in ('ELDA','ELDA_small'):
        for kind in ('counts','proportions'):
            delta=draws[method+'_'+kind]-draws['G2PT_'+kind]
            contrasts.append({'contrast':method+' minus G2PT','metric':'type_'+kind+'_MMD2','n':common,
                'point_difference':points[method]['type_'+kind+'_MMD2']-points['G2PT']['type_'+kind+'_MMD2'],
                'exploratory95_low':float(np.quantile(delta,.025)),'exploratory95_high':float(np.quantile(delta,.975))})
    write_csv(OUT/'coverage.csv',coverage);write_csv(OUT/'summary.csv',summaries);write_csv(OUT/'contrasts.csv',contrasts)
    write(OUT/'results.json',{'rows':summaries,'contrasts':contrasts,'reference_n':11390,'equal_typed_n':common,'calibration':cal,'scope':p['limitations']})
    assert all(sha(f)==h for f,h in p['sources_sha256'].items())
    write(OUT/'audit.json',{'passed':True,'raw_native_inventory_invariance_all11390':True,'source_hashes_unchanged':True,
        'native_payload_decode_inventory_match':True,'all256_denominators_per_method_retained':True,'all_prespecified_metrics_reported':True,'not_connectivity_evaluation':True})
    print(json.dumps({'summary':summaries,'contrasts':contrasts},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('freeze','run'));args=p.parse_args();globals()[args.action]()
