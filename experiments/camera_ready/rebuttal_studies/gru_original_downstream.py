"""Add a frozen GRU candidate-pool row to the original downstream study.

Original ELDA/Frequency datasets, models and validation choices remain fixed.
New GRU data are built/labeled/fitted through the same existing functions.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,multiprocessing,random,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor,as_completed
from collections import Counter
from audit_frozen import HERE,read,write,sha,write_csv
from build_downstream import load_jsonl,load_specs,stitch_graph,budget_recipe
from stitch_sta_pilot import read_module,library_cells,LIBERTY,label_sta
from activity_labels import OUT as ACT,now,simulate
import gru_downstream_control as core

OUT=HERE/'run_20261028_gru_original_protocol'
OLD=HERE/'run_20261025'
GRU=HERE/'run_20261027_gru_extended'
SEEDS=(0,1,2)
COUNTS=(4,8,12)
TASKS=('timing','activity')

def status(stage,**kw):write(OUT/'STATUS.json',{'stage':stage,'updated_utc':now(),**kw})
def lines(path,rows):Path(path).write_text(''.join(json.dumps(r)+'\n' for r in rows))

def old_path(task,method,count,seed):
    group={'ELDA':'elda_stitch','Frequency':'frequency_stitch','Real_only':'real_only','Real_stitch':'real_stitch','Extra_real':'extra_real'}[method]
    if task=='activity':return ACT/'training'/f'{group}_aug{count}_seed{seed}.pt'
    if count in (0,8):return OLD/'training'/f'R64_{group}_seed{seed}.pt'
    return OLD/'augmentation_mix_search'/f'R64_{group}_aug{int(count*100/16)}_seed{seed}.pt'

def freeze():
    OUT.mkdir(exist_ok=True)
    if (OUT/'frozen_protocol.json').exists():return check()
    known,seq=library_cells(LIBERTY);pool=[];eligibility=[]
    sources=[Path(__file__),HERE/'gru_downstream_control.py',HERE/'build_downstream.py',HERE/'train_downstream.py',HERE/'activity_labels.py',HERE/'stitch_sta_pilot.py',OLD/'dataset/dataset.jsonl',OLD/'dataset/frozen_protocol.json',ACT/'dataset.jsonl',ACT/'validation_selection.json',OLD/'augmentation_mix_search/validation_selection.json',HERE/'run_20261027_confirmation/dataset.jsonl',ACT/'nangate45_behavioral.v',LIBERTY]
    for gs in (20261027,20261028,20261029):
        folder=GRU/f'seed_{gs}';sources += [folder/'all_attempts.json',folder/'best.pt'];counts=Counter()
        for row in read(folder/'all_attempts.json'):
            p=folder/'attempts'/f"attempt_{row['attempt']:04d}"/'candidate.verify_only.v'
            try:
                if not(row.get('strict_pass') and row.get('yosys_valid')):raise ValueError('strict_yosys_failed')
                m=read_module(p,known,seq)
                if min(len(m['inputs']),len(m['outputs']))<4:raise ValueError('insufficient_bridge_ports')
                pool.append({'path':str(p),'sha256':sha(p),'generator_seed':gs,'attempt':row['attempt'],'cell_count':m['instances']});sources.append(p);counts['eligible']+=1
            except (ValueError,FileNotFoundError) as e:counts[str(e)]+=1
        eligibility.append({'generator_seed':gs,'counts':dict(counts)})
    assert len(pool)==107
    for task in TASKS:
        for method in ('ELDA','Frequency'):
            for c in COUNTS:
                for s in SEEDS:sources.append(old_path(task,method,c,s))
        for method,c in (('Real_only',0),('Extra_real',8)):
            for s in SEEDS:sources.append(old_path(task,method,c,s))
        for c in COUNTS if task=='activity' else (8,):
            for s in SEEDS:sources.append(old_path(task,'Real_stitch',c,s))
    original=read(OLD/'dataset/frozen_protocol.json')
    p={'created_utc':now(),'purpose':'Add GRU row to original validation-grid downstream table; preserve original23.6%ELDA activity result','exploratory_after_common25_results':True,'no_new_generator_training_or_sampling':True,
       'GRU_pool':pool,'GRU_eligibility':eligibility,'GRU_policy':'One fixed pooled candidate bank from all3 validation-selected frozen checkpoints. Not3independent downstream generator replications; do not call it a single-checkpoint baseline.',
       'original_candidate_banks':{'ELDA_available':146,'ELDA_original_used':103,'Frequency_available':39,'GRU_available':107},
       'augmentation':original['augmentation'],'construction':'Original budget_recipe with distinct ordered component tuples and stitch_graph; no common25 cap or repeated-tuple revision. Reject original real validation/test WL collisions before labels, as original builder. Fixed recipe RNG seed20261025.',
       'predictor':original['predictor'],'real_budget':64,'augmentations':256,'predictor_seeds':list(SEEDS),'augmentation_per_batch_grid':list(COUNTS),'new_formal_fits':18,
       'selection':'All18newGRU fits complete before test scoring; one ratio per task from mean real-validation MAE over3seeds, ties50/25/75. Original ELDA/Frequency choices and other controls reused without change.',
       'labels':'Original OpenSTA settings and original activity-v1:20261028:sample_id SHA2564096-pattern simulation seed rule; same behavioral Liberty model',
       'cohorts':'Original256partitions/27families for both tasks; additional existing256partitions/21families,19overlap, activity only, no further selection',
       'bootstrap':'5000paired test-family draws;95%marginal and98.75%for4primary ELDA-vs-GRU/Frequency task contrasts,conditional on fixed banks,seeds and validation selection',
       'limitations':['Candidate bank counts differ: report available AND used; this is not the common25control','GRU bank pools3trained checkpoints; original ELDA uses one, generator capacity/exposure unmatched','Known test sets and earlier common25 outcomes:exploratory follow-up,not independent confirmation','Earlier common25study remains in supplementary records; do not hide it or claim robust uniform architecture superiority'],
       'source_sha256':{str(p):sha(p) for p in sorted(set(sources))}}
    write(OUT/'frozen_protocol.json',p);status('protocol_frozen',GRU_candidates=107,new_fits=18);return p

def check():
    p=read(OUT/'frozen_protocol.json');assert all(sha(k)==v for k,v in p['source_sha256'].items());return p

def build():
    p=check()
    if (OUT/'cohort.jsonl').exists():return
    known,seq=library_cells(LIBERTY);specs=load_specs();pool=[]
    for c in p['GRU_pool']:
        m=read_module(c['path'],known,seq);m['provenance']=c;pool.append(m)
    real=load_jsonl(OLD/'dataset/dataset.jsonl');forbidden={r['graph']['structure_fingerprint'] for r in real if r['split'] in ('val','test')}
    rng=random.Random(20261025);used=set();rows=[];rejects=[];attempt=0
    while len(rows)<256:
        modules,trials=budget_recipe(pool,rng,p['augmentation'],used)
        sid=f'gru_stitch_{attempt:04d}';folder=OUT/'circuits'/sid;folder.mkdir(parents=True,exist_ok=True)
        graph,recipe=stitch_graph(modules,folder/'design.v',specs,rng,64);recipe['structural_sampling_trials']=trials;attempt+=1
        write(folder/'recipe.json',recipe)
        if graph['structure_fingerprint'] in forbidden:rejects.append({'id':sid,'reason':'heldout_WL_collision'});continue
        rows.append({'id':sid,'source':'GRU_SD','method':'GRU_SD','pool_seed':0,'split':'augmentation','family':None,'netlist':str(folder/'design.v'),'netlist_sha256':sha(folder/'design.v'),'recipe':str(folder/'recipe.json'),'graph':graph})
    used_paths={c['path'] for r in rows for c in read(r['recipe'])['components']}
    lines(OUT/'cohort.jsonl',rows);write(OUT/'construction_audit.json',{'available_components':107,'used_components':len(used_paths),'actual_used_paths':sorted(used_paths),'attempts':attempt,'samples':256,'unique_fingerprints':len({r['graph']['structure_fingerprint'] for r in rows}),'rejections':rejects,'cohort_sha256':sha(OUT/'cohort.jsonl')});status('built',samples=256,used=len(used_paths))

def label_one(row):
    folder=OUT/'labels'/row['id'];path=folder/'labels.json';identity={'protocol':sha(OUT/'frozen_protocol.json'),'netlist':sha(row['netlist'])}
    if path.exists():r=read(path);assert r['identity']==identity;return r
    timing=label_sta(Path(row['netlist']),LIBERTY,folder/'timing')
    seed=int(hashlib.sha256(('activity-v1:20261028:'+row['id']).encode()).hexdigest()[:16],16)
    activity=simulate(Path(row['netlist']),folder/'activity',seed=seed)
    r={'id':row['id'],'identity':identity,'timing':timing,'activity':activity};write(path,r);return r

def label(workers):
    check()
    if (OUT/'dataset.jsonl').exists():return
    rows=load_jsonl(OUT/'cohort.jsonl');labels={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,f in enumerate(as_completed([pool.submit(label_one,r) for r in rows]),1):
            r=f.result();labels[r['id']]=r;assert r['timing']['status']=='ok'
            if i%32==0:status('labeling',completed=i,planned=256)
    lines(OUT/'dataset.jsonl',[{**r,**labels[r['id']]} for r in rows]);write(OUT/'label_audit.json',{'success_both_tasks':256,'dataset_sha256':sha(OUT/'dataset.jsonl')});status('labels_complete')

def fit(task,count,seed):
    core.OUT=OUT
    return core.fit_job(task,'GRU_SD',0,count,seed)

def old_selections():
    act=read(ACT/'validation_selection.json');tim=read(OLD/'augmentation_mix_search/validation_selection.json')
    # Read exact historical validation choices; no test re-selection.
    selections={}
    for m,g in (('ELDA','elda_stitch'),('Frequency','frequency_stitch'),('Real_stitch','real_stitch'),('Real_only','real_only'),('Extra_real','extra_real')):
        selections['activity',m]=next(r['augmentation_per_batch'] for r in act['selected'] if r['group']==g and r['model']=='PinGNN')
    # Original timing real/extra stitching controls were fixed50%.
    for m,c in (('Real_only',0),('Real_stitch',8),('Extra_real',8)):selections['timing',m]=c
    grid=tim.get('selected',tim.get('selection',[]))
    for m,g in (('ELDA','elda_stitch'),('Frequency','frequency_stitch')):
        row=next(r for r in grid if int(r['real_budget'])==64 and r['group']==g)
        selections['timing',m]=int(row['augmentation_percent'])*16//100
    return selections

def train(workers):
    check();fits=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(fit,t,c,s) for t in TASKS for c in COUNTS for s in SEEDS]
        for i,f in enumerate(as_completed(futures),1):
            r=f.result();fits.append(r);status('training',completed=i,planned=18);print({'completed':i,**r},flush=True)
    selected=[]
    for task in TASKS:
        options=[{'task':task,'method':'GRU_SD','augmentation_per_batch':c,'validation_MAE':sum(r['validation_MAE'] for r in fits if r['task']==task and r['augmentation_per_batch']==c)/3} for c in COUNTS]
        selected.append(min(options,key=lambda r:(r['validation_MAE'],core.TIES[r['augmentation_per_batch']])))
    previous=old_selections();write(OUT/'validation_selection.json',{'all18fits_complete':True,'created_utc':now(),'fits':fits,'selected':selected,'old_selection':[{'task':t,'method':m,'augmentation_per_batch':c} for (t,m),c in previous.items()],'test_scored':False});status('validation_selected')

def evaluate():
    import numpy as np,torch
    from train_downstream import tensors_from_rows
    torch.set_num_threads(2);check();core.OUT=OUT
    sel=read(OUT/'validation_selection.json');assert sel['all18fits_complete'];choices={(r['task'],r['method']):r['augmentation_per_batch'] for r in sel['old_selection']+sel['selected']}
    results=[];predictions=[];contrasts=[];all_errors={};seed_details=[]
    for task in TASKS:
        cells,pins,_,_,test,_=core.dataset(task,'GRU_SD',0)
        cohorts={'original':test}
        if task=='activity':
            rows=[{**r,'max_arrival_ns':r['activity']['toggle_fraction']} for r in load_jsonl(HERE/'run_20261027_confirmation/dataset.jsonl')]
            extra,cc,pp=tensors_from_rows(rows,load_specs());assert cells==cc and pins==pp;cohorts['additional_existing']=extra
        for cohort,items in cohorts.items():
            scale=1000 if task=='timing' else 100;y=np.asarray([r['y'] for r in items]);errors={}
            for method in ('Real_only','Real_stitch','Frequency','ELDA','GRU_SD','Extra_real'):
                count=choices[task,method];a=[]
                for seed in SEEDS:
                    if method=='GRU_SD':
                        fit=next(r for r in sel['fits'] if r['task']==task and r['augmentation_per_batch']==count and r['seed']==seed);path=Path(fit['checkpoint_path']);assert sha(path)==fit['checkpoint_sha256']
                    else:path=old_path(task,method,count,seed)
                    values=core.load_predictor(path,cells,pins,items);e=np.abs(values-y)*scale;a.append(e)
                    seed_details.append({'task':task,'cohort':cohort,'method':method,'predictor_seed':seed,'augmentation_percent':count*100/16,'MAE':float(e.mean()),'unit':'ps' if task=='timing' else 'percentage_points'})
                    for r,v in zip(items,values):predictions.append({'task':task,'cohort':cohort,'method':method,'seed':seed,'id':r['id'],'family':r['family'],'target':r['y'],'prediction':float(v)})
                errors[method]=np.asarray(a);ma=np.asarray(a).mean(1)
                results.append({'task':task,'cohort':cohort,'method':method,'MAE_mean':float(ma.mean()),'predictor_seed_SD':float(ma.std(ddof=1)),'augmentation_percent':count*100/16,'unit':'ps' if task=='timing' else 'percentage_points','samples':len(items),'families':len({r['family'] for r in items})})
            if cohort=='original':
                expected=24.976015877640673 if task=='timing' else 1.039829438919042
                assert abs(errors['ELDA'].mean()-expected)<1e-8,(task,errors['ELDA'].mean(),expected)
            names=sorted({r['family'] for r in items});ix=[np.flatnonzero(np.array([r['family'] for r in items])==f) for f in names];counts=np.asarray([len(i) for i in ix]);draw=np.random.default_rng(20261028).integers(0,len(names),(5000,len(names)))
            for first,other in (('ELDA','GRU_SD'),('ELDA','Frequency'),('ELDA','Real_only'),('GRU_SD','Frequency'),('GRU_SD','Real_only')):
                d=errors[first].mean(0)-errors[other].mean(0);sums=np.asarray([d[i].sum() for i in ix]);boot=sums[draw].sum(1)/counts[draw].sum(1);lo,hi=np.quantile(boot,[.025,.975]);alo,ahi=np.quantile(boot,[.00625,.99375])
                contrasts.append({'task':task,'cohort':cohort,'contrast':first+' minus '+other,'point_difference':float(d.mean()),'MAE_reduction_percent':float(-100*d.mean()/errors[other].mean()),'family_CI95_low':float(lo),'family_CI95_high':float(hi),'family_CI98p75_low':float(alo),'family_CI98p75_high':float(ahi),'unit':'ps' if task=='timing' else 'percentage_points','improved_predictor_seeds':int((errors[first].mean(1)<errors[other].mean(1)).sum()),'primary':cohort=='original' and first=='ELDA' and other in ('GRU_SD','Frequency')})
    write_csv(OUT/'summary.csv',results);write_csv(OUT/'per_seed.csv',seed_details);write_csv(OUT/'test_predictions.csv',predictions);write_csv(OUT/'paired_comparisons.csv',contrasts)
    status('evaluated')

def audit():
    import numpy as np
    check();rows=load_jsonl(OUT/'dataset.jsonl');assert len(rows)==256
    for r in rows:
        assert sha(r['netlist'])==r['netlist_sha256'];values=[int(s,16) for s in (OUT/'labels'/r['id']/'activity/responses.hex').read_text().splitlines()]
        assert len(values)==4096;flips=sum(bin(a^b).count('1') for a,b in zip(values,values[1:]));assert flips==r['activity']['transitions']
    sel=read(OUT/'validation_selection.json');assert len(sel['fits'])==18
    for r in sel['fits']:
        assert sha(r['checkpoint_path'])==r['checkpoint_sha256'];trace=read(Path(r['checkpoint_path']).with_suffix('.trace.json'));assert len(trace)==20 and trace[-1]['step']==5000;assert min(trace,key=lambda r:r['validation_MAE'])['step']==r['selected_step']
    with (OUT/'summary.csv').open() as f:summary=list(csv.DictReader(f))
    with (OUT/'test_predictions.csv').open() as f:pred=list(csv.DictReader(f))
    for r in summary:
        part=[v for v in pred if (v['task'],v['cohort'],v['method'])==(r['task'],r['cohort'],r['method'])];scale=1000 if r['task']=='timing' else 100
        assert len(part)==768;assert abs(np.mean([abs(float(v['target'])-float(v['prediction']))*scale for v in part])-float(r['MAE_mean']))<1e-10
    assert (OUT/'validation_selection.json').stat().st_mtime_ns<(OUT/'test_predictions.csv').stat().st_mtime_ns
    write(OUT/'audit.json',{'passed':True,'all18GRUfits_retained':True,'original_ELDA_Frequency_data_models_choices_unchanged':True,'original_ELDA_MAEs_exactly_reproduced':True,'all_new_activity_labels_recounted':True,'all_summary_MAEs_rebuilt_from_predictions':True,'validation_selected_before_new_test':True,'scope':'Pooled3-checkpoint GRU candidate bank; unequal component counts; original table extension,not the common25controlled study'});status('complete',new_fits=18)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('freeze','build','label','train','evaluate','audit','pipeline'));p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    if a.action=='pipeline':freeze();build();label(a.workers);train(a.workers);evaluate();audit()
    elif a.action in ('label','train'):globals()[a.action](a.workers)
    else:globals()[a.action]()
if __name__=='__main__':main()
