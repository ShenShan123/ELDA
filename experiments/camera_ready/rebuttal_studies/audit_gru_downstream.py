"""Independent labels, selection, predictions and direct bootstrap reconstruction."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'run_20261028_gru_downstream'


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_rows(name):
    with (OUT/name).open() as handle:
        return list(csv.DictReader(handle))


def main():
    protocol=read(OUT/'frozen_protocol.json')
    assert all(digest(p)==v for p,v in protocol['source_sha256'].items())
    samples=[json.loads(line) for line in (OUT/'dataset.jsonl').open()]
    assert len(samples)==len({r['id'] for r in samples})==2304
    max_timing_difference=0.
    max_activity_difference=0.
    for r in samples:
        assert digest(r['netlist'])==r['netlist_sha256']
        label_dir=OUT/'labels'/r['id']
        response=label_dir/'activity/responses.hex'
        patterns=label_dir/'activity/patterns.hex'
        assert digest(response)==r['activity']['response_sha256']
        assert digest(patterns)==r['activity']['pattern_sha256']
        values=[int(s,16) for s in response.read_text().splitlines()]
        assert len(values)==4096
        flips=sum(bin(a^b).count('1') for a,b in zip(values,values[1:]))
        count=(len(values)-1)*r['activity']['outputs']
        activity=flips/count
        max_activity_difference=max(max_activity_difference,abs(activity-r['activity']['toggle_fraction']))
        assert flips==r['activity']['transitions'] and count==r['activity']['denominator']
        log=(label_dir/'timing/sta.log').read_text()
        assert not re.findall(r'(?im)^.*(?:\berror\b|\bnot found\b|\bnot linked\b|\bcombinational loop\b).*$',log)
        arrivals=[float(s) for s in re.findall(r'(?m)^\s*([+\deE.]+)\s+data arrival time\s*$',log)]
        assert arrivals and r['timing']['status']=='ok'
        max_timing_difference=max(max_timing_difference,abs(max(arrivals)-r['timing']['max_arrival_ns']))
        assert r['graph']['globals'][2]==r['activity']['inputs']
        assert r['graph']['globals'][3]==r['activity']['outputs']
        recipe=read(r['recipe'])
        assert all(digest(c['path'])==c['sha256'] for c in recipe['components'])
        # Original module internals must survive byte-for-byte inside the new
        # wrapper; only the stage module name/header is changed by stitching.
        modules=re.findall(r'\bmodule\s+(\w+)\s*\([^;]*\);(.*?)\bendmodule\b',Path(r['netlist']).read_text(),re.S)
        assert len(modules)==len(recipe['components'])+1
        types=[]
        for index,component in enumerate(recipe['components']):
            original=re.findall(r'\bmodule\s+(\w+)\s*\([^;]*\);(.*?)\bendmodule\b',Path(component['path']).read_text(),re.S)[-1]
            assert modules[index][0]==f'reused_stage_{index}'
            assert modules[index][1].strip()==original[1].strip()
            types += re.findall(r'^\s*(\w+)\s+\w+\s*\(',original[1],re.M)
        assert types==r['graph']['cell_types'] and dict(Counter(types))==r['graph']['histogram']
    assert max_timing_difference<1e-12 and max_activity_difference<1e-15
    by_pool=defaultdict(list)
    for r in samples:by_pool[r['method'],r['pool_seed']].append(r)
    construction=read(OUT/'construction_audit.json')
    for p in protocol['pools']:
        rows=by_pool[p['method'],p['pool_seed']]
        assert len(p['selected'])==len({c['path'] for c in p['selected']})==25
        assert len(rows)==len({r['graph']['structure_fingerprint'] for r in rows})==256
        allowed={c['path'] for c in p['selected']}
        used={c['path'] for r in rows for c in read(r['recipe'])['components']}
        assert used<=allowed
        a=next(a for a in construction['pools'] if (a['method'],a['pool_seed'])==(p['method'],p['pool_seed']))
        assert len(used)==a['used_components']
    selection=read(OUT/'validation_selection.json')
    selected={}
    for task in ('timing','activity'):
        for method in ('ELDA','GRU_SD','Frequency'):
            options=[r for r in selection['grid'] if (r['task'],r['method'])==(task,method)]
            expected=min(options,key=lambda r:(r['validation_MAE'],{8:0,4:1,12:2}[r['augmentation_per_batch']]))
            assert expected==next(r for r in selection['selected'] if (r['task'],r['method'])==(task,method))
            selected[task,method]=expected['augmentation_per_batch']
            for option in options:
                fits=[f for f in selection['fits'] if (f['task'],f['method'],f['augmentation_per_batch'])==(task,method,option['augmentation_per_batch'])]
                assert len(fits)==9
                assert abs(np.mean([f['validation_MAE'] for f in fits])-option['validation_MAE'])<1e-15
    errors=defaultdict(dict)
    families={}
    for r in csv_rows('test_predictions.csv'):
        key=r['task'],r['method'],int(r['pool_seed']),int(r['count']),int(r['seed'])
        assert r['id'] not in errors[key]
        errors[key][r['id']]=abs(float(r['prediction'])-float(r['target']))*(1000 if r['task']=='timing' else 1)
        families[r['id']]=r['family']
    assert len(errors)==168 and len(families)==256 and len(set(families.values()))==27
    ids=sorted(families)
    assert all(set(e)==set(ids) for e in errors.values())
    names=sorted(set(families.values()))
    indices=[np.array([i for i,sid in enumerate(ids) if families[sid]==f]) for f in names]
    draw=np.random.default_rng(20261028).integers(0,27,(5000,27))
    pool_a=np.random.default_rng(20261029).integers(0,3,(5000,3))
    pool_b=np.random.default_rng(20261030).integers(0,3,(5000,3))
    # Directly concatenate test partition indices, separately from the main
    # analysis's family-sum/count implementation.
    bootstrap_indices=[np.concatenate([indices[f] for f in row]) for row in draw]
    def array(task,method):
        if method=='Real_only':
            a=np.array([[errors[task,method,0,0,s][sid] for sid in ids] for s in (0,1,2)])
            return np.repeat(a[None,:,:],3,axis=0)
        count=selected[task,method]
        return np.array([[[errors[task,method,p,count,s][sid] for sid in ids] for s in (0,1,2)] for p in (20261027,20261028,20261029)])
    max_difference=0.
    for row in csv_rows('paired_comparisons.csv'):
        task=row['task'];first,second=row['contrast'].split(' minus ')
        a,b=array(task,first),array(task,second)
        assert abs((a-b).mean()-float(row['point_difference']))<1e-10
        family=[];joint=[]
        am,bm=a.mean(1),b.mean(1)
        for i,ix in enumerate(bootstrap_indices):
            family.append(float((am.mean(0)[ix]-bm.mean(0)[ix]).mean()))
            joint.append(float((am[pool_a[i]].mean(0)[ix]-bm[pool_b[i]].mean(0)[ix]).mean()))
        for draws,prefix,qs in ((family,'family_CI95',(.025,.975)),(joint,'pool_family_CI95',(.025,.975)),(joint,'pool_family_CI98p75',(.00625,.99375))):
            lo,hi=np.quantile(draws,qs)
            diff=max(abs(lo-float(row[prefix+'_low'])),abs(hi-float(row[prefix+'_high'])))
            max_difference=max(max_difference,diff)
            assert diff<1e-10
    assert (OUT/'validation_selection.json').stat().st_mtime_ns < (OUT/'test_predictions.csv').stat().st_mtime_ns
    result={'passed':True,'labels_checked':2304,'random_input_vectors_recounted':2304*4096,
            'original_component_bodies_unchanged':True,'component_type_vectors_match_netlist':True,
            'all_nine_available_pools_exactly25':True,'all162_prediction_sets_and6_real_only_sets_retained':True,
            'all_validation_ratio_choices_rebuilt':True,'CI_direct_partition_bootstrap_max_difference':max_difference,
            'maximum_activity_label_difference':max_activity_difference,'maximum_timing_label_difference_ns':max_timing_difference,
            'validation_selection_saved_before_test':True,'audit_script_sha256':digest(Path(__file__))}
    (OUT/'supplemental_independent_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
