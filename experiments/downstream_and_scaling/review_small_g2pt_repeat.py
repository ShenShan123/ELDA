"""Actual token/graph receipts plus independent SciPy metric checks."""
from pathlib import Path
import importlib.util
import json
import re

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

import small_g2pt_repeat as study


def kernel_mean(x,y,s):
    total=0.
    for i in range(0,len(x),128):
        distance=cdist(x[i:i+128],y,metric='sqeuclidean')
        total+=np.exp(-distance/(2*s)).sum()
    return float(total/(len(x)*len(y)))


def counts(labels):
    result=np.zeros(139)
    for value in labels:
        assert isinstance(value,int) and 0<=value<=140
        if value<139:result[value]+=1
    assert result.sum()>0
    return result


def run():
    protocol=study.check();root=study.ROOT;dest=root/'evaluation'
    result=study.gpu.read(dest/'results.json');tok,_=study.gpu.core.pilot.runtime()
    mapping={v:k for k,v in tok.label_to_cell.items()}
    decoder_path=study.BASE/'eval_bridge/g2pt/decode_g2pt_sequences_to_graphs.py'
    spec=importlib.util.spec_from_file_location('repeat_review_decoder',decoder_path)
    decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
    typemap=decoder.load_type_mapping(study.BASE.parent/'AutoGraph/mapping.txt')
    source_artifacts={};vectors={}
    for method in ('ELDA_small','G2PT'):
        group=[]
        for i in range(study.N):
            folder=root/f'{method}/attempts/attempt_{i:04d}'
            row=study.gpu.read(folder/'report.json');assert row['attempt']==i
            source_artifacts[str(folder/'report.json')]=study.gpu.sha(folder/'report.json')
            if method=='ELDA_small':
                seq=torch.load(folder/'tokens.pt',map_location='cpu',weights_only=True)
                audit=tok.audit_tokens(seq)
                assert study.gpu.complete(audit)==row['native_complete']
                assert row['seed']==protocol[method]['seed_per_attempt'][i]
                assert row['checkpoint_sha256']==study.gpu.sha(study.OLD_SMALL/'best.pt')
                source_artifacts[str(folder/'tokens.pt')]=study.gpu.sha(folder/'tokens.pt')
                if not row['native_complete']:continue
                graph=torch.load(folder/'decoded_graph.pt',map_location='cpu',weights_only=False)
                v=counts(graph.x.reshape(-1).tolist())
                payload=study.gpu.read(folder/'payload.json')
                cv=np.zeros(139)
                for cell in payload['cells']:cv[mapping[cell['cell_type']]]+=1
                assert np.array_equal(v,cv)
                if row['yosys_valid']:
                    text=(folder/'yosys_flow.log').read_text()
                    problems=re.findall(r'Found and reported (\d+) problems\.',text)
                    assert problems and all(int(p)==0 for p in problems)
            else:
                text=(folder/'sequence.txt').read_text().strip()
                graph,meta,types=decoder.decode_sequence(text,typemap)
                saved=study.gpu.read(folder/'graph.json')
                assert saved['nodes']==sorted(graph.nodes())
                assert {tuple(sorted(e)) for e in saved['edges']}=={tuple(sorted(e)) for e in graph.edges()}
                eligible=graph.number_of_edges()>=1
                assert eligible==row['graph_parse_complete']
                labels=[int(types[node]) for node in sorted(graph.nodes())] if meta['node_type_complete'] else []
                assert saved['node_types']==labels
                if not eligible or not labels or not any(value<139 for value in labels):continue
                v=counts(labels)
                source_artifacts[str(folder/'sequence.txt')]=study.gpu.sha(folder/'sequence.txt')
            group.append(v)
        vectors[method]=np.stack(group)
        assert np.array_equal(vectors[method],np.load(dest/f'{method}_vectors.npy'))
    x=np.load(dest/'reference_vectors.npy');assert x.shape==(11390,139)
    cal=study.gpu.read(dest/'calibration.json');assert cal==study.gpu.read(study.OLD/'calibration.json')
    xp=x/x.sum(1,keepdims=True);entx=-(np.where(xp>0,xp*np.log(np.maximum(xp,1e-300)),0)).sum(1)
    reference_kernel={kind:kernel_mean(z,z,s) for kind,z,s in [('counts',x,cal['count_sigma2']),('proportions',xp,cal['proportion_sigma2'])]}
    for row in result['rows']:
        v=vectors[row['method']][:row['distribution_n']];vp=v/v.sum(1,keepdims=True)
        entropy=-(np.where(vp>0,vp*np.log(np.maximum(vp,1e-300)),0)).sum(1)
        metrics={'cell_count_W1':wasserstein_distance(x.sum(1),v.sum(1)),
            'distinct_type_count_W1':wasserstein_distance((x>0).sum(1),(v>0).sum(1)),
            'type_entropy_W1_nats':wasserstein_distance(entx,entropy),
            'pooled_cell_type_TV':np.abs(x.sum(0)/x.sum()-v.sum(0)/v.sum()).sum()/2}
        for kind,ref,vec,s in [('counts',x,v,cal['count_sigma2']),('proportions',xp,vp,cal['proportion_sigma2'])]:
            metrics['type_'+kind+'_MMD2']=reference_kernel[kind]+kernel_mean(vec,vec,s)-2*kernel_mean(ref,vec,s)
        for key,value in metrics.items():assert abs(float(value)-row[key])<1e-10,(row['method'],key,value,row[key])
    study.check()
    study.gpu.write(dest/'INDEPENDENT_REVIEW.json',{'passed':True,'all128_attempts_each_checked':True,
        'small_tokens_payload_and_graph_inventory_agree':True,'G2PT_original_decoder_rebuilt':True,
        'all6_metrics_verified_independently_with_scipy':True,'same_fixed_training_kernel':True,
        'all_failures_and_both_population_tables_preserved':True,'source_hashes_unchanged':True,
        'historical_G2PT_sampling_conversion_preserved':True,
        'review_source_sha256':study.gpu.sha(Path(__file__)),'raw_artifact_sha256':source_artifacts})
    print(json.dumps({'passed':True,'methods':2,'attempts_each':study.N}))


if __name__=='__main__':run()
