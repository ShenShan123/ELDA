"""A fixed new sampling cohort for frozen ELDA-small and original G2PT."""
from __future__ import annotations
import argparse
import datetime
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import elda_gpu_p1_capacity as gpu
import g2pt_common_inventory as inv

HERE=gpu.HERE
ROOT=HERE/'run_20261029_small_g2pt_repeat'
OLD=HERE/'run_20261028_g2pt_common_inventory'
OLD_SMALL=gpu.SMALL
BASE=HERE.parents[2]/'eda_synthesis_baselines'
N=128
SEED=2026102910
G2PY='/path/to/conda/envs/g2pt_env/bin/python'


def status(stage,**kw):gpu.core.status(ROOT,stage,**kw)


def check():
    p=gpu.read(ROOT/'frozen_protocol.json')
    assert all(gpu.sha(f)==h for f,h in p['sources_sha256'].items()),'Frozen input/code changed'
    return p


def preflight_small():
    assert torch.cuda.is_available()
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid)=='1a815b7e-3174-7372-912e-2a82ce8fb5ef'
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.3)
    assert torch.cuda.mem_get_info()[0]>=14*2**30
    model=gpu.core.LlamaForCausalLM(gpu.core.config()).cuda().eval()
    obj=torch.load(OLD_SMALL/'best.pt',weights_only=False,map_location='cpu')
    model.load_state_dict(obj['model'],strict=True)
    count=sum(x.numel() for x in model.parameters());assert count==13427680
    ids=torch.load(OLD_SMALL/'attempts/attempt_0000/tokens.pt',weights_only=True,map_location='cpu').reshape(1,-1)[:,:128].cuda()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):out=model(ids)
    assert torch.isfinite(out.logits).all()
    gpu.write(ROOT/'preflight_small.json',{'passed':True,'parameters':count,'checkpoint_sha256':gpu.sha(OLD_SMALL/'best.pt'),
        'GPU_uuid':str(props.uuid),'GPU_name':props.name,'torch':torch.__version__,
        'teacher_forced_existing_prefix_tokens':ids.shape[1],'all_logits_finite':True,'no_new_sampling':True})
    print(json.dumps({'small_preflight_passed':True,'parameters':count}),flush=True)


def freeze():
    ROOT.mkdir(exist_ok=True)
    assert not (ROOT/'frozen_protocol.json').exists(),'Never overwrite a frozen cohort'
    preflight=gpu.read(ROOT/'preflight_g2pt.json');assert preflight['passed']
    assert gpu.read(ROOT/'preflight_small.json')['passed']
    old=gpu.read(HERE/'run_20261027_p1_capacity_gpu/frozen_protocol.json')
    assert all(gpu.sha(f)==h for f,h in old['sources_sha256'].items())
    sources=dict(old['sources_sha256'])
    files=[Path(__file__),HERE/'small_g2pt_repeat_g2pt.py',HERE/'review_small_g2pt_repeat.py',ROOT/'preflight_g2pt.json',ROOT/'preflight_small.json',OLD_SMALL/'best.pt',OLD_SMALL/'training_complete.json',
        HERE/'g2pt_common_inventory.py',OLD/'calibration.json',OLD/'reference_inventory_invariance.json',
        inv.RAW/'reference_dedup11392.jsonl',inv.NATIVE/'native_v61_reference_rows_dedup11390.jsonl',
        BASE/'g2pt/model.py',BASE/'g2pt/sample.py',BASE/'g2pt/datasets_utils.py',
        BASE/'results/g2pt/phase6_full_labeled_e25_v2/checkpoints/ckpt_best.pt',
        BASE/'eval_bridge/g2pt/decode_g2pt_sequences_to_graphs.py',BASE.parent/'AutoGraph/mapping.txt']
    files.extend(sorted((BASE/'g2pt/tokenizers/gc_full_full_labeled').glob('*')))
    for f in files:
        if f.is_file():sources[str(f)]=gpu.sha(f)
    param=gpu.read(OLD/'parameter_audit.json')
    assert sources[str(BASE/'results/g2pt/phase6_full_labeled_e25_v2/checkpoints/ckpt_best.pt')]==param['G2PT_checkpoint_sha256']
    assert sources[str(BASE/'g2pt/model.py')]==param['G2PT_model_source_sha256']
    assert sources[str(OLD_SMALL/'best.pt')]==gpu.read(OLD_SMALL/'training_complete.json')['checkpoint_sha256']
    p={'created_utc':gpu.core.stamp(),'study':'One new fixed-seed sampling cohort for frozen near-capacity ELDA-small and G2PT',
        'attempts_per_method':N,'parameters':{'ELDA_small':13427680,'G2PT':13216896},
        'hardware':old['hardware'],'sources_sha256':sources,
        'ELDA_small':{'seed_per_attempt':[SEED+i for i in range(N)],'batch_size':1,'max_length':24576,
            'top_k':20,'top_p':1.,'temperature':1.,'full_CSM':True,'initial_prefix':'SOS only',
            'precision':'Original fp32 weights with BF16 autocast','timeout_seconds':1800},
        'G2PT':{'seed':SEED,'batch_size':16,'max_length':6144,'temperature':1.,'initial_prefix':'<boc>',
            'generation':'Original sampler helper, original HF generation defaults; eight batches in continued RNG stream',
            'default_generation_config':preflight['effective_generation_config'],'precision':'Original fp32 weights with BF16 autocast',
            'decoder':'Original tolerant edge-triple decoder; minedges1; absent types not imputed'},
        'no_retraining_or_new_checkpoint_selection':True,'no_retry_repair_replacement_or_search_expansion':True,
        'metrics':['cell_count_W1','type_counts_MMD2','type_proportions_MMD2','pooled_cell_type_TV','distinct_type_count_W1','type_entropy_W1_nats'],
        'reference':'Same11390 raw/native inventory-equivalent objects as prior near-capacity comparison',
        'kernel':'Exactly reuse old count/proportion bandwidths from256 training objects; no new generated calibration',
        'populations':'All typed-complete outputs and first common typed-complete n in attempt order; all failures separately retained',
        'uncertainty':'5000 independent generated-output bootstrap replicates for both small-minus-G2PT MMD2 differences; fixed reference/model/kernel; exploratory marginal95% intervals',
        'selection':'N,seeds,checkpoints,metrics fixed before any new generations; retain new and old cohorts irrespective of direction',
        'preflight':{'original_G2PT_sampling_path_logit_max_error':preflight['wrapper_original_sampler_max_abs_logit_error_fp32'],
            'historical_conversion_scope':preflight['historical_conversion_scope'],
            'added_zero_bias_runtime_elements':preflight['HF_added_zero_bias_elements']},
        'limitations':['New sampling cohort, not new training seeds or independent train/test split',
            'Training exposures, representations, constraints and native sampling settings unmatched',
            'Common cell inventory only; not a fair cross-representation topology comparison',
            'Motivated by observed earlier results; not a preregistered external confirmation study'],
    }
    gpu.write(ROOT/'frozen_protocol.json',p);status('protocol_frozen',planned_each=N)


def small():
    p=check();gpu.ROOT=ROOT;gpu.core.ROOT=ROOT;gpu.SMALL=OLD_SMALL
    gpu.setup_gpu()
    model=gpu.core.LlamaForCausalLM(gpu.core.config()).cuda()
    obj=torch.load(OLD_SMALL/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(obj['model'],strict=True);model.eval();del obj
    assert sum(x.numel() for x in model.parameters())==p['parameters']['ELDA_small']
    offset=SEED-20260629
    for i in range(N):
        folder=ROOT/f'ELDA_small/attempts/attempt_{i:04d}'
        assert not (folder/'STARTED.json').exists(),'No retry of a started request'
        gpu.write(folder/'STARTED.json',{'attempt':i,'seed':SEED+i,'utc':gpu.core.stamp()})
        status('small_sampling',completed=i,planned=N)
        # Original generator uses seed20260629+index. Offset changes only RNG;
        # preserve its original timeout/precision/strict exporter without editing it.
        seq,row=gpu.generate(model,offset+i,folder,profiling=False,instrument=False)
        row['original_sampling_index']=row['attempt'];row['attempt']=i
        assert row['seed']==p['ELDA_small']['seed_per_attempt'][i]
        gpu.write(folder/'report.json',row)
        gpu.core.status(ROOT/'ELDA_small','sampling',completed=i+1,planned=N)
        del seq,row;gc.collect();torch.cuda.empty_cache()
    gpu.core.status(ROOT/'ELDA_small','complete',completed=N,planned=N)


def evaluate():
    p=check();torch.set_num_threads(2)
    native=inv.rows(inv.NATIVE/'native_v61_reference_rows_dedup11390.jsonl')
    raw=inv.rows(inv.RAW/'reference_dedup11392.jsonl')
    raw_by={r['path']:inv.inventory(r['feature']) for r in raw}
    assert len(raw_by)==len(native)==11390 and set(raw_by)=={r['path'] for r in native}
    for r in native:assert np.array_equal(raw_by[r['path']],inv.inventory(r['feature']))
    x=np.stack([raw_by[r['path']] for r in native]);del raw,raw_by,native
    tok,_=gpu.core.pilot.runtime();labels={v:k for k,v in tok.label_to_cell.items()}
    vectors={};coverage=[]
    for method in ('ELDA_small','G2PT'):
        group=[]
        for i in range(N):
            folder=ROOT/f'{method}/attempts/attempt_{i:04d}';r=gpu.read(folder/'report.json')
            row={'method':method,'attempt':i,'typed_complete':False,'native_complete':r.get('native_complete'),
                'strict_yosys':bool(r.get('strict_pass') and r.get('yosys_valid')) if method=='ELDA_small' else None,'reason':''}
            try:
                if method=='ELDA_small':
                    assert r['seed']==SEED+i
                    if not gpu.complete(r):raise ValueError('Incomplete native output')
                    payload=gpu.read(folder/'payload.json');v=np.zeros(139)
                    for cell in payload['cells']:v[labels[cell['cell_type']]]+=1
                    graph=torch.load(folder/'decoded_graph.pt',weights_only=False,map_location='cpu')
                    ls=graph.x.reshape(-1).tolist();assert np.array_equal(v,inv.inventory({'labels':ls,'node_count':len(ls)}))
                else:
                    graph=gpu.read(folder/'graph.json')
                    if not r['graph_parse_complete']:raise ValueError(r['reason'])
                    v=inv.inventory({'labels':graph['node_types'],'node_count':len(graph['nodes'])})
                if v.sum()==0:raise ValueError('Empty cell inventory')
                group.append(v);row['typed_complete']=True
            except ValueError as error:row['reason']=str(error)
            coverage.append(row)
        assert len(group)>1;vectors[method]=np.stack(group)
    common=min(len(v) for v in vectors.values());cal=gpu.read(OLD/'calibration.json')
    refprop=x/x.sum(1,keepdims=True);refentropy=-(np.where(refprop>0,refprop*np.log(np.maximum(refprop,1e-300)),0)).sum(1)
    refs={'counts':x,'proportions':refprop};xx={kind:inv.kernel_mean(z,z,cal['count_sigma2' if kind=='counts' else 'proportion_sigma2']) for kind,z in refs.items()}
    summaries=[];draws={};rng=np.random.default_rng(20261029)
    for pop in ('all_typed_complete','equal_typed_complete_n'):
        for method,allv in vectors.items():
            v=allv if pop=='all_typed_complete' else allv[:common];prop=v/v.sum(1,keepdims=True)
            ent=-(np.where(prop>0,prop*np.log(np.maximum(prop,1e-300)),0)).sum(1)
            row={'method':method,'population':pop,'attempts':N,'typed_complete':len(allv),'distribution_n':len(v),
                'cell_count_W1':gpu.core.w1(x.sum(1).tolist(),v.sum(1).tolist()),
                'pooled_cell_type_TV':float(np.abs(v.sum(0)/v.sum()-x.sum(0)/x.sum()).sum()/2),
                'distinct_type_count_W1':gpu.core.w1((x>0).sum(1).tolist(),(v>0).sum(1).tolist()),
                'type_entropy_W1_nats':gpu.core.w1(refentropy.tolist(),ent.tolist())}
            for kind,y in [('counts',v),('proportions',prop)]:
                s=cal['count_sigma2' if kind=='counts' else 'proportion_sigma2']
                within=inv.gaussian(y,y,s);cross=inv.gaussian(y,refs[kind],s).mean(1)
                row['type_'+kind+'_MMD2']=float(xx[kind]+within.mean()-2*cross.mean())
                if pop=='equal_typed_complete_n':
                    weights=rng.multinomial(common,np.full(common,1/common),size=5000).astype(float)/common
                    draws[method+'_'+kind]=xx[kind]+np.einsum('bi,ij,bj->b',weights,within,weights,optimize=True)-2*weights@cross
            summaries.append(row)
    points={r['method']:r for r in summaries if r['population']=='equal_typed_complete_n'};contrasts=[]
    for kind in ('counts','proportions'):
        delta=draws['ELDA_small_'+kind]-draws['G2PT_'+kind]
        contrasts.append({'contrast':'ELDA_small minus G2PT','metric':'type_'+kind+'_MMD2','n':common,
            'point_difference':points['ELDA_small']['type_'+kind+'_MMD2']-points['G2PT']['type_'+kind+'_MMD2'],
            'exploratory95_low':float(np.quantile(delta,.025)),'exploratory95_high':float(np.quantile(delta,.975))})
    dest=ROOT/'evaluation';gpu.write_csv(dest/'summary.csv',summaries);gpu.write_csv(dest/'coverage.csv',coverage)
    gpu.write_csv(dest/'contrasts.csv',contrasts);gpu.write(dest/'calibration.json',cal)
    np.save(dest/'reference_vectors.npy',x)
    for method,v in vectors.items():np.save(dest/f'{method}_vectors.npy',v)
    gpu.write(dest/'results.json',{'rows':summaries,'contrasts':contrasts,'reference_n':11390,'equal_typed_n':common,'scope':p['limitations']})
    check()
    gpu.write(dest/'audit.json',{'passed':True,'same_reference_inventory_all11390_verified':True,'source_hashes_unchanged':True,
        'all128_attempts_each_retained':len(coverage)==N*2,'all6_metrics_reported':True,'no_new_checkpoint_or_sampling_search':True,
        'scope':'Composition and sampling-repeatability evidence, not topology or training-seed uncertainty'})
    print(json.dumps({'summaries':summaries,'contrasts':contrasts}),flush=True)


def command(action,python=None):
    return [python or sys.executable,'-u',str(HERE/('small_g2pt_repeat_g2pt.py' if python else 'small_g2pt_repeat.py')),action]


def watch():
    try:
        for label,args in [('G2PT_sampling',command('run',G2PY)),('small_sampling',command('small')),('evaluation',command('evaluate')),
                ('independent_review',[sys.executable,'-u',str(HERE/'review_small_g2pt_repeat.py')])]:
            check();status(label)
            with (ROOT/'pipeline.log').open('a') as log:
                child=subprocess.Popen(args,cwd=str(HERE.parents[2]),env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                while child.poll() is None:
                    progress={}
                    for m in ('G2PT','ELDA_small'):
                        f=ROOT/m/'STATUS.json'
                        if f.exists():progress[m]=gpu.read(f)
                    gpu.core.atomic_json(ROOT/'JOB_STATUS.json',{'stage':label,'utc':gpu.core.stamp(),'supervisor_pid':os.getpid(),'child_pid':child.pid,'progress':progress})
                    time.sleep(30)
            if child.returncode:raise RuntimeError(f'{label} exit{child.returncode}; preserve attempts, no automatic retry')
        check();audit=gpu.read(ROOT/'evaluation/audit.json');assert audit['passed']
        assert gpu.read(ROOT/'evaluation/INDEPENDENT_REVIEW.json')['passed']
        status('complete',attempts_each=N)
        gpu.core.atomic_json(ROOT/'JOB_STATUS.json',{'stage':'complete','utc':gpu.core.stamp(),'audit':audit})
    except Exception as error:
        status('failed',error=repr(error),no_automatic_retry=True)
        gpu.core.atomic_json(ROOT/'JOB_STATUS.json',{'stage':'failed','utc':gpu.core.stamp(),'error':repr(error),'log':str(ROOT/'pipeline.log')})
        raise


def launch():
    check();assert not (ROOT/'JOB.json').exists(),'Already launched'
    with (ROOT/'supervisor.log').open('a') as log:
        child=subprocess.Popen(command('watch'),cwd=str(HERE.parents[2]),env=os.environ.copy(),start_new_session=True,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    job={'utc':gpu.core.stamp(),'pid':child.pid,'planned_each':N,'protocol_sha256':gpu.sha(ROOT/'frozen_protocol.json')}
    gpu.write(ROOT/'JOB.json',job);print(json.dumps(job),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['preflight_small','freeze','launch','watch','small','evaluate']);args=parser.parse_args()
    globals()[args.action]()
