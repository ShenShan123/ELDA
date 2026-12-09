"""Add standard R-squared to existing downstream predictions without reselection."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math
import statistics

HERE=Path(__file__).resolve().parent
OUT=HERE/'run_20261030_downstream_r2'
LABELS={'real_only':'Real_only','real_stitch':'Real_stitch','frequency_stitch':'Frequency',
        'elda_stitch':'ELDA','extra_real':'Extra_real'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def write_json(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


def collect():
    inputs={};all_rows=[]
    def source(relative):
        path=HERE/relative;inputs[str(path)]=sha(path);return path
    primary=source('run_20261028_gru_original_protocol/test_predictions.csv')
    primary_summary=source('run_20261028_gru_original_protocol/summary.csv')
    selection=source('run_20261028_gru_original_protocol/validation_selection.json')
    selected=json.loads(selection.read_text())
    choices={(r['task'],r['method']):100*r['augmentation_per_batch']/16 for r in selected['old_selection']+selected['selected']}
    def add(r,experiment,task,cohort,method,seed,y,pred,aug=50.,budget=64):
        all_rows.append({'experiment':experiment,'task':task,'cohort':cohort,'real_budget':budget,
            'method':method,'augmentation_percent':aug,'seed':int(seed),'id':r['id'],'family':r['family'],
            'target':float(y),'prediction':float(pred)})
    for r in read_csv(primary):
        add(r,'original_protocol_with_GRU',r['task'],r['cohort'],r['method'],r['seed'],r['target'],r['prediction'],choices[r['task'],r['method']])
    base=source('run_20261025/training/test_predictions.csv')
    base_summary=source('run_20261025/training/summary.csv')
    for r in read_csv(base):
        if r['model']=='PinGNN':
            add(r,'initial_fixed50','timing','original',LABELS[r['group']],r['seed'],r['y_ns'],r['prediction_ns'],
                0. if r['group']=='real_only' else 50.,int(r['real_budget']))
    power=source('run_20261027_power/test_predictions.csv')
    power_summary=source('run_20261027_power/summary.csv')
    power_rows=[r for r in read_csv(power) if r['model']=='PinGNN']
    for r in power_rows:
        add(r,'power_fixed50','power','original',LABELS[r['group']],r['seed'],r['y_uW'],r['prediction_uW'],0. if r['group']=='real_only' else 50.)
    mix=source('run_20261027_power/mixture_search/test_predictions.csv')
    mix_selection=source('run_20261027_power/mixture_search/validation_selection.json')
    mix_summary=source('run_20261027_power/mixture_search/summary.csv')
    options={r['group']:r['augmentation_per_batch'] for r in json.loads(mix_selection.read_text())['selected'] if r['model']=='PinGNN'}
    for r in read_csv(mix):
        if r['model']=='PinGNN' and int(r['augmentation_per_batch'])==options.get(r['group']):
            add(r,'power_validation_selected','power','original',LABELS[r['group']],r['seed'],r['y_uW'],r['prediction_uW'],float(r['augmentation_percent']))
    for r in power_rows:
        if r['group'] in ('real_only','extra_real'):
            add(r,'power_validation_selected','power','original',LABELS[r['group']],r['seed'],r['y_uW'],r['prediction_uW'],0. if r['group']=='real_only' else 50.)
    return inputs,all_rows,primary_summary,base_summary,power_summary,mix_summary


def run():
    OUT.mkdir(exist_ok=True)
    inputs,rows,primary_summary,base_summary,power_summary,mix_summary=collect()
    protocol={'purpose':'Post-hoc addition of R2 alongside existing MAE on unchanged saved predictions',
        'R2_definition':'1-SSE/SST, SSE=sum((target-prediction)^2), SST=sum((target-mean(target))^2), independently per predictor seed',
        'not_squared_correlation':True,'negative_R2_retained':True,
        'aggregation':'Mean and sample SD (ddof1) across the same three predictor seeds; not an ensemble prediction',
        'selection':'Preserve all original validation-MAE choices; no R2-based checkpoint, ratio, seed or cohort selection',
        'main_experiment':'original_protocol_with_GRU, R64; timing original test and activity original/additional-existing test',
        'supplemental':'Initial fixed50 timing R64/R256 and power fixed50/validation-selected; do not mix these protocols',
        'scaling':'Timing ns to ps x1000; activity fraction to percentage points x100; power uW unchanged. R2 is invariant to these linear unit scalings',
        'additional_cohort_scope':'256 additional partitions from21 families,19 families overlap original test; not a completely new-family confirmation',
        'models_or_labels_changed':False,'source_sha256':{str(Path(__file__)):sha(Path(__file__)),**inputs}}
    path=OUT/'frozen_protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:write_json(path,protocol)
    grouped=defaultdict(list)
    keys=('experiment','task','cohort','real_budget','method','augmentation_percent','seed')
    for r in rows:grouped[tuple(r[k] for k in keys)].append(r)
    per_seed=[];targets={}
    for key,items in grouped.items():
        assert len(items)==256 and len({r['id'] for r in items})==256
        assert all(math.isfinite(r[k]) for r in items for k in ('target','prediction'))
        target_map={r['id']:(r['target'],r['family']) for r in items}
        cohort_key=key[:4]
        if cohort_key in targets:assert targets[cohort_key]==target_map,'Test targets differ between methods/seeds'
        else:targets[cohort_key]=target_map
        y=[r['target'] for r in items];pred=[r['prediction'] for r in items];mu=statistics.mean(y)
        sst=math.fsum((v-mu)**2 for v in y);sse=math.fsum((a-b)**2 for a,b in zip(y,pred))
        assert sst>0,'Constant-target R2 undefined; do not replace it by a favorable value'
        scale={'timing':1000.,'activity':100.,'power':1.}[key[1]]
        mae=math.fsum(abs(a-b) for a,b in zip(y,pred))/len(y)*scale
        per_seed.append({**dict(zip(keys,key)),'samples':len(items),'families':len({r['family'] for r in items}),
            'MAE':mae,'MAE_unit':{'timing':'ps','activity':'percentage_points','power':'uW'}[key[1]],
            'R2':1-sse/sst,'SSE_native_units':sse,'SST_native_units':sst})
    aggregate=defaultdict(list)
    for r in per_seed:aggregate[tuple(r[k] for k in keys[:-1])].append(r)
    summary=[]
    for key,items in aggregate.items():
        assert {r['seed'] for r in items}=={0,1,2}
        summary.append({**dict(zip(keys[:-1],key)),'seeds':len(items),'samples_per_seed':items[0]['samples'],
            'families':items[0]['families'],'MAE_mean':statistics.mean(r['MAE'] for r in items),
            'MAE_seed_SD':statistics.stdev(r['MAE'] for r in items),'MAE_unit':items[0]['MAE_unit'],
            'R2_mean':statistics.mean(r['R2'] for r in items),'R2_seed_SD':statistics.stdev(r['R2'] for r in items)})
    # Reproduce the existing reported MAEs; the new metric must not change the chosen rows.
    old_primary={(r['task'],r['cohort'],r['method']):r for r in read_csv(primary_summary)}
    old_initial={(int(r['real_budget']),LABELS[r['group']]):r for r in read_csv(base_summary) if r['model']=='PinGNN'}
    old_power={LABELS[r['group']]:r for r in read_csv(power_summary) if r['model']=='PinGNN'}
    old_mix={LABELS[r['group']]:r for r in read_csv(mix_summary) if r['model']=='PinGNN' and r['selected_on_validation']=='True'}
    for r in summary:
        if r['experiment']=='original_protocol_with_GRU':
            expected=old_primary[r['task'],r['cohort'],r['method']]
            assert abs(r['MAE_mean']-float(expected['MAE_mean']))<1e-10
            assert abs(r['MAE_seed_SD']-float(expected['predictor_seed_SD']))<1e-10
        elif r['experiment']=='initial_fixed50':
            expected=old_initial[r['real_budget'],r['method']]
            assert abs(r['MAE_mean']-float(expected['MAE_ns_mean'])*1000)<1e-10
            assert abs(r['R2_mean']-float(expected['R2_mean']))<1e-10
        else:
            if r['experiment']=='power_fixed50' or r['method'] in ('Real_only','Extra_real'):
                expected=old_power[r['method']]
                assert abs(r['R2_mean']-float(expected['R2_mean']))<1e-10
            else:expected=old_mix[r['method']]
            assert abs(r['MAE_mean']-float(expected['MAE_uW_mean']))<1e-10
    write_csv(OUT/'normalized_predictions.csv',rows)
    write_csv(OUT/'per_seed.csv',per_seed);write_csv(OUT/'all_summary.csv',summary)
    for experiment in sorted({r['experiment'] for r in summary}):
        write_csv(OUT/(experiment+'_summary.csv'),[r for r in summary if r['experiment']==experiment])
    order=['Real_only','Real_stitch','Frequency','ELDA','GRU_SD','Extra_real']
    names={'Real_only':'Real-only','Real_stitch':'+256 real stitches','Frequency':'+256 Frequency',
        'ELDA':'+256 ELDA','GRU_SD':'+256 GRU-SD','Extra_real':'+256 extra real'}
    primary={ (r['task'],r['cohort'],r['method']):r for r in summary if r['experiment']=='original_protocol_with_GRU'}
    tex=['% R64, original frozen validation-MAE choices, mean +/- sample SD over3 predictor seeds.',
        r'\begin{tabular}{lrrrr}',r'\hline',r'Training data & Timing MAE (ps) & Timing $R^2$ & Activity MAE (pp) & Activity $R^2$ \\',r'\hline']
    for method in order:
        t=primary['timing','original',method];a=primary['activity','original',method]
        cell=lambda r,k,p:f"{r[k+'_mean']:.{p}f} $\\pm$ {r[k+'_seed_SD']:.{p}f}"
        tex.append(f"{names[method]} & {cell(t,'MAE',2)} & {cell(t,'R2',4)} & {cell(a,'MAE',3)} & {cell(a,'R2',4)} "+r'\\')
    tex.extend([r'\hline',r'\end{tabular}']);(OUT/'main_mae_r2.tex').write_text('\n'.join(tex)+'\n')
    assert all(sha(Path(f))==h for f,h in inputs.items())
    write_json(OUT/'audit.json',{'passed':True,'source_predictions_unchanged':True,'all_original_MAE_rows_reproduced':True,
        'existing_initial_and_power_R2_reproduced':True,'all_three_seeds_retained':True,'same_test_ids_targets_across_methods':True,
        'no_R2_based_reselection':True,'per_seed_fits':len(per_seed),'summary_rows':len(summary),'prediction_rows':len(rows)})
    print(json.dumps({'passed':True,'per_seed_fits':len(per_seed),'summary_rows':len(summary),'main':[r for r in summary if r['experiment']=='original_protocol_with_GRU' and r['cohort']=='original']},ensure_ascii=False),flush=True)


if __name__=='__main__':run()
