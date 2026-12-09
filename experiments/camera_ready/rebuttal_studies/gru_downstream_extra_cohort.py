"""Score existing additional real activity partitions without any further fit."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from audit_frozen import HERE, read, sha, write, write_csv
from activity_labels import OUT as ACT, now
from build_downstream import load_jsonl, load_specs

ROOT=HERE/'run_20261028_gru_downstream'
OUT=ROOT/'additional_activity_cohort'
COHORT=HERE/'run_20261027_confirmation/dataset.jsonl'


def freeze():
    OUT.mkdir(exist_ok=True)
    assert not (ROOT/'test_predictions.csv').exists(), 'Supplement must be frozen before main test scoring'
    sources=[COHORT,Path(__file__),ROOT/'frozen_protocol.json',HERE/'train_downstream.py',HERE/'gru_downstream_control.py']
    sources += [ACT/'training'/f'real_only_aug0_seed{s}.pt' for s in (0,1,2)]
    protocol={'created_utc':now(),'purpose':'Same frozen selected predictors on previously acquired256additional real activity partitions; no new task, fit or ratio selection',
              'existing_partition_cohort':'256partitions,21families;19families overlap original test; disjoint source paths and WL fingerprints',
              'prior_results_known':True,'no_independent_confirmation_claim':True,
              'selection':'Use main original-validation-selected ratio for each method,all3pools and3predictor seeds; do not select on either test cohort',
              'test_order':'All162main fits and validation selections complete first',
              'bootstrap':'5000 paired test-family draws, plus independent3pool draws for each method; marginal95% exploratory, no additional confirmatory claim',
              'source_sha256':{str(p):sha(p) for p in sources}}
    target=OUT/'frozen_protocol.json'
    if target.exists():
        previous=read(target);assert {k:v for k,v in previous.items() if k!='created_utc'}=={k:v for k,v in protocol.items() if k!='created_utc'}
    else:write(target,protocol)


def run():
    import numpy as np
    import torch
    from train_downstream import tensors_from_rows
    from gru_downstream_control import load_predictor
    torch.set_num_threads(2)
    protocol=read(OUT/'frozen_protocol.json')
    assert all(sha(p)==v for p,v in protocol['source_sha256'].items())
    selection=read(ROOT/'validation_selection.json');assert selection['all162_fits_complete']
    rows=[{**r,'max_arrival_ns':r['activity']['toggle_fraction']} for r in load_jsonl(COHORT)]
    items,cells,pins=tensors_from_rows(rows,load_specs())
    assert len(items)==256 and len({r['family'] for r in items})==21
    y=np.asarray([r['y'] for r in items]);families=np.asarray([r['family'] for r in items])
    chosen={r['method']:r['augmentation_per_batch'] for r in selection['selected'] if r['task']=='activity'}
    errors,predictions,details={ },[],[]
    for fit in selection['fits']:
        if fit['task']!='activity' or fit['augmentation_per_batch']!=chosen[fit['method']]:continue
        assert sha(fit['checkpoint_path'])==fit['checkpoint_sha256']
        values=load_predictor(fit['checkpoint_path'],cells,pins,items)
        errors[fit['method'],fit['pool_seed'],fit['seed']]=np.abs(values-y)
        details.append({'method':fit['method'],'pool_seed':fit['pool_seed'],'seed':fit['seed'],'augmentation_percent':fit['augmentation_per_batch']*100/16,'MAE_fraction':float(np.abs(values-y).mean())})
        for r,v in zip(items,values):predictions.append({'method':fit['method'],'pool_seed':fit['pool_seed'],'seed':fit['seed'],'id':r['id'],'family':r['family'],'target':r['y'],'prediction':float(v)})
    for seed in (0,1,2):
        values=load_predictor(ACT/'training'/f'real_only_aug0_seed{seed}.pt',cells,pins,items)
        errors['Real_only',0,seed]=np.abs(values-y)
        for r,v in zip(items,values):predictions.append({'method':'Real_only','pool_seed':0,'seed':seed,'id':r['id'],'family':r['family'],'target':r['y'],'prediction':float(v)})
    assert len(errors)==30
    arrays={m:np.asarray([[errors[m,p,s] for s in (0,1,2)] for p in (20261027,20261028,20261029)]) for m in ('ELDA','GRU_SD','Frequency')}
    real=np.asarray([errors['Real_only',0,s] for s in (0,1,2)])
    arrays['Real_only']=np.repeat(real[None,:,:],3,axis=0)
    summary=[]
    for method,a in arrays.items():
        summary.append({'method':method,'MAE_fraction':float(a.mean()),'MAE_percentage_points':float(a.mean()*100),
                        'predictor_seed_SD_after_pool_mean_pp':float(a.mean((0,2)).std(ddof=1)*100),
                        'pool_SD_after_seed_mean_pp':float(a.mean((1,2)).std(ddof=1)*100),
                        'augmentation_percent':0 if method=='Real_only' else chosen[method]*100/16})
    names=sorted(set(families));positions=[np.flatnonzero(families==f) for f in names]
    draws=np.random.default_rng(20261028).integers(0,len(names),(5000,len(names)))
    indices=[np.concatenate([positions[f] for f in draw]) for draw in draws]
    pa=np.random.default_rng(20261029).integers(0,3,(5000,3));pb=np.random.default_rng(20261030).integers(0,3,(5000,3))
    contrasts=[]
    for first,other in (('ELDA','GRU_SD'),('ELDA','Frequency'),('ELDA','Real_only'),('GRU_SD','Frequency'),('GRU_SD','Real_only')):
        a,b=arrays[first].mean(1),arrays[other].mean(1)
        family=[float((a.mean(0)[ix]-b.mean(0)[ix]).mean()) for ix in indices]
        joint=[float((a[pa[i]].mean(0)[ix]-b[pb[i]].mean(0)[ix]).mean()) for i,ix in enumerate(indices)]
        lo,hi=np.quantile(family,[.025,.975]);plo,phi=np.quantile(joint,[.025,.975])
        contrasts.append({'contrast':first+' minus '+other,'point_difference_fraction':float(a.mean()-b.mean()),'MAE_reduction_percent':float(100*(1-a.mean()/b.mean())),
                          'family_CI95_low':float(lo),'family_CI95_high':float(hi),'pool_family_CI95_low':float(plo),'pool_family_CI95_high':float(phi)})
    write_csv(OUT/'test_predictions.csv',predictions);write_csv(OUT/'per_seed.csv',details)
    write_csv(OUT/'summary.csv',summary);write_csv(OUT/'paired_comparisons.csv',contrasts)
    # Independently rebuild every method's aggregate from saved raw rows.
    for row in summary:
        part=[r for r in predictions if r['method']==row['method']]
        assert len(part)==(768 if row['method']=='Real_only' else 2304)
        assert abs(np.mean([abs(r['target']-r['prediction']) for r in part])-row['MAE_fraction'])<1e-12
    write(OUT/'audit.json',{'passed':True,'samples':256,'families':21,'prediction_sets':30,
                          'selection_sha256':sha(ROOT/'validation_selection.json'),'protocol_sha256':sha(OUT/'frozen_protocol.json'),
                          'all_checkpoint_hashes_verified':True,'all_aggregate_MAEs_rebuilt_from_predictions':True,
                          'no_additional_fits_or_selections':True,'scope':protocol['purpose']})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('freeze','run'))
    args=parser.parse_args();globals()[args.action]()
