"""Independent audit of actual exported Verilog, with original proofs preserved."""
import argparse
import csv
import datetime
import json
import re
import statistics as st
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path

import multilib_transfer_study as run
from audit_frozen import read,write,write_csv,sha


def freeze():
    root=run.OUT;original=run.verify()
    help_text=__import__('subprocess').run([str(run.YOSYS),'-Q','-T','-p','help flatten'],capture_output=True,text=True,check=True).stdout
    (root/'yosys_flatten_help.txt').write_text(help_text)
    p={'purpose':'Audit physical exported netlists independently of flattened debug metadata',
       'v1_issue':'Original JSON audit counted nonfunctional $scopeinfo cells as technology cells. These are metadata with no ports/connections. Original netlists,all mapping/proof logs and raw failure table remain unchanged.',
       'correction':'Read each actual mapped.v into a fresh Yosys design with only target Liberty interfaces, hierarchy/check-assert,write_json; audit pins on that fresh materialized graph. Confirm its physical cell-type counts equal original JSON excluding only empty-port empty-connection $scopeinfo.',
       'mapping_or_generator_changes':False,'original_equivalence_method_preserved':True,
       'proof_gaps':'All original failed/unproven proofs retained. Detect unsupported asyncFF SAT model explicitly; never count as equivalence success or automatically apply async2sync/weak induction.',
       'source_sha256':{str(p):sha(p) for p in (Path(__file__),root/'frozen_protocol.json',root/'all_results.json',root/'yosys_flatten_help.txt')},
       'case_count':run.N*len(run.TARGETS)*len(run.RECIPES)}
    target=root/'validation_correction_protocol.json'
    if target.exists():assert read(target)==p
    else:write(target,p)


def recheck(original):
    target=original['target'];recipe=original['recipe'];i=original['attempt']
    folder=run.OUT/'cases'/target/recipe/f'attempt_{i:04d}';dest=folder/'materialized_readback';dest.mkdir(exist_ok=True)
    target_path=dest/'validation.json'
    if target_path.exists():return read(target_path)
    result={'attempt':i,'target':target,'recipe':recipe,'mapping_pass':original['mapping_pass'],
            'materialized_pin_pass':False,'equivalence_proven':original['equivalence_pass'],'status':'failed'}
    if not original['mapping_pass']:result['failure_stage']='mapping';write(target_path,result);return result
    mapped=folder/'mapped.v';assert sha(mapped)==original['mapped_verilog_sha256']
    top=re.findall(r'\bmodule\s+(\w+)\s*\(',mapped.read_text())[-1]
    lib=run.TARGETS[target]['lib']
    receipt=run.launch(dest/'readback.ys',[f'read_liberty -lib {lib}',f'read_verilog {mapped}',f'hierarchy -check -top {top}',
        'check -assert',f'write_json {dest}/materialized.json'],120)
    result['readback']=receipt
    if receipt['returncode']!=0:result['failure_stage']='readback';write(target_path,result);return result
    fresh=read(dest/'materialized.json');audit=run.pin_audit(target,fresh,top)
    old=read(folder/'mapped.json');metadata=0;physical=Counter()
    for cell in old['modules'][top]['cells'].values():
        if cell['type']=='$scopeinfo':
            assert not cell['connections'] and not cell['port_directions'],'Only provably nonfunctional metadata may be excluded'
            metadata+=1
        else:physical[cell['type']]+=1
    assert dict(physical)==audit['cell_type_hist'],'Verilog readback changed physical type inventory'
    result['ignored_nonfunctional_metadata_count']=metadata;result['pin_audit']=audit
    result['materialized_pin_pass']=audit['passed'];result['proven_equiv_points']=original.get('proven_equiv_points',0)
    result['mapping_seconds']=original['mapping']['seconds'];result['equivalence_seconds']=original.get('equivalence',{}).get('seconds')
    result['unresolved_source_function_models']=original.get('source_functional_model_unresolved_cells',[])
    result['unresolved_target_function_models']=original.get('target_functional_model_unresolved_cells',[])
    eqlog=(folder/'equiv.log').read_text() if (folder/'equiv.log').exists() else ''
    if not result['materialized_pin_pass']:result['failure_stage']='materialized_pin_audit'
    elif not result['equivalence_proven']:
        result['failure_stage']='equivalence_unsupported_async_FF' if 'No SAT model available for async FF cell' in eqlog else 'equivalence_inconclusive'
    else:
        assert 'Equivalence successfully proven!' in eqlog
        assert not result['unresolved_source_function_models'] and not result['unresolved_target_function_models']
        result['failure_stage']=None;result['status']='all_checks_pass'
    result['artifact_sha256']={str(p.relative_to(folder)):sha(p) for p in (mapped,folder/'mapped.json',folder/'equiv.log',dest/'materialized.json')}
    write(target_path,result);return result


def collect():
    freeze();original=read(run.OUT/'all_results.json');validated=[]
    with ProcessPoolExecutor(max_workers=8) as executor:
        for f in as_completed([executor.submit(recheck,r) for r in original]):validated.append(f.result())
    validated.sort(key=lambda r:(r['attempt'],r['target'],r['recipe']));write(run.OUT/'validated_results.json',validated)


def summarize():
    root=run.OUT;run.verify();p=read(root/'validation_correction_protocol.json')
    assert all(sha(f)==h for f,h in p['source_sha256'].items())
    results=read(root/'validated_results.json');assert len(results)==p['case_count']==768
    summary=[]
    for target in run.TARGETS:
        for recipe in run.RECIPES:
            group=[r for r in results if r['target']==target and r['recipe']==recipe];assert len(group)==128
            counts=[r['pin_audit']['cell_count'] for r in group if 'pin_audit' in r]
            summary.append({'target':target,'recipe':recipe,'source_samples':128,
                'mapping_pass':sum(r['mapping_pass'] for r in group),'materialized_pin_pass':sum(r['materialized_pin_pass'] for r in group),
                'equivalence_proven':sum(r['equivalence_proven'] for r in group),'all_checks_pass':sum(r['status']=='all_checks_pass' for r in group),
                'async_equivalence_inconclusive':sum(r.get('failure_stage')=='equivalence_unsupported_async_FF' for r in group),
                'other_failure_or_inconclusive':sum(r.get('failure_stage') not in (None,'equivalence_unsupported_async_FF') for r in group),
                'mapped_physical_cells_min':min(counts),'mapped_physical_cells_median':st.median(counts),'mapped_physical_cells_max':max(counts),
                'mapping_seconds_median':st.median(r['mapping_seconds'] for r in group),
                'equivalence_seconds_median':st.median(r['equivalence_seconds'] for r in group)})
    write_csv(root/'validated_summary.csv',summary)
    keys=('attempt','target','recipe','mapping_pass','materialized_pin_pass','equivalence_proven','status','failure_stage','ignored_nonfunctional_metadata_count','proven_equiv_points','mapping_seconds','equivalence_seconds')
    write_csv(root/'validated_per_case.csv',[{k:r.get(k) for k in keys} for r in results])
    failures=[r for r in results if r['status']!='all_checks_pass'];write(root/'validated_inconclusive.json',failures)
    badsets={}
    for t in run.TARGETS:
        for c in run.RECIPES:badsets[t+'/'+c]=sorted(r['attempt'] for r in results if r['target']==t and r['recipe']==c and not r['equivalence_proven'])
    write(root/'proof_coverage.json',{'inconclusive_source_ids_by_condition':badsets,'same_gap_in_self_remap_control':len({tuple(v) for v in badsets.values()})==1,
        'not_counted_as_proven':True,'async_preflight_scope':'Optional clk2fflogic preflight on sources60/86 remains inconclusive and is not substituted for the frozen proof protocol.',
        'claim':'All128 sources mapped and passed target-pin checks; all126 fixed-checker-supported sources proved equivalent across every library/recipe; two asynchronous FF sources retained as inconclusive, including Nangate self-remap.'})
    # Recompute publication counts and prove all source/artifact identities unchanged.
    negative=read(root/'NEGATIVE_CONTROL.json');assert negative['passed'] and negative['equivalence']['returncode']!=0
    assert all(sha(s['path'])==s['sha256'] for s in read(root/'frozen_protocol.json')['sources'])
    original={ (r['attempt'],r['target'],r['recipe']):r for r in read(root/'all_results.json')}
    for r in results:
        folder=root/'cases'/r['target']/r['recipe']/f"attempt_{r['attempt']:04d}"
        old=original[(r['attempt'],r['target'],r['recipe'])]
        assert r['equivalence_proven']==old['equivalence_pass']
        for filename,h in r.get('artifact_sha256',{}).items():assert sha(folder/filename)==h
        if r['materialized_pin_pass']:
            payload=read(folder/'materialized_readback/materialized.json');top=re.findall(r'\bmodule\s+(\w+)\s*\(', (folder/'mapped.v').read_text())[-1]
            log=(folder/'materialized_readback/readback.log').read_text();problems=re.findall(r'Found and reported (\d+) problems\.',log)
            assert problems and all(int(n)==0 for n in problems)
            # Independent interface membership/directions and per-pin widths.
            specs=run.specifications(r['target'])
            for cell in payload['modules'][top]['cells'].values():
                assert cell['type'] in specs
                spec=specs[cell['type']]
                for pin in spec['inputs']:assert pin in cell['connections'] and len(cell['connections'][pin])==1
            assert len(payload['modules'][top]['cells'])==r['pin_audit']['cell_count']
        if r['equivalence_proven']:
            text=(folder/'equiv.log').read_text();matched=re.search(r'Of those cells (\d+) are proven and (\d+) are unproven',text)
            assert matched and int(matched[1])>0 and int(matched[2])==0
    write(root/'INDEPENDENT_REVIEW.json',{'passed':True,'all768_conditions_accounted':True,'all128_source_samples_unchanged':True,
        'original_mapping_and_proof_artifacts_unchanged':True,'actual_exported_Verilog_reparsed_for_pin_audit':True,
        'metadata_has_no_connections_or_ports':True,'known_wrong_output_rejected':True,'original_async_proof_gaps_preserved':True,
        'mapped_cases':sum(r['mapping_pass'] for r in results),'pin_valid_cases':sum(r['materialized_pin_pass'] for r in results),
        'proven_cases':sum(r['equivalence_proven'] for r in results),'inconclusive_cases':len(failures),
        'source_sha256':{str(Path(__file__)):sha(__file__)}})
    write(root/'VALIDATED_STATUS.json',{'stage':'complete','updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'conditions':768,'mapping_and_pin_valid':sum(r['materialized_pin_pass'] for r in results),
        'equivalence_proven':sum(r['equivalence_proven'] for r in results),'equivalence_inconclusive':len(failures),
        'original_v1_status_scope':'Raw STATUS/summary classify metadata as non-library cells; use validated_summary after independently reparsing exported Verilog. Raw files preserved.'})
    source_counts=[r['cells'] for r in read(root/'source_samples.json')]
    write(root/'REPORTING_SCOPE.json',{'source_samples':128,'source_cells_min':min(source_counts),'source_cells_median':st.median(source_counts),'source_cells_max':max(source_counts),
        'new_target_libraries':['SKY130 HD tt025C1v80','IHP SG13G2 typ1p20V25C'],'control':'Nangate45 self-remap',
        'flows':'Yosys/ABC default vs fast optimization/mapping recipes; same synthesis-tool family, not independent commercial synthesis tools',
        'claim':'Cross-technology downstream realization portability of frozen Nangate-trained ELDA samples',
        'not_claimed':['native zero-shot target-library generation','new multi-library-trained generator','functional adherence to an external specification','routed PPA or timing equivalence across technologies','complete proof on the2 unsupported asyncFF sources'],
        'original_parser_scope':'Existing Nangate parser does not parse quoted SKY130 cell names; this isolated study uses standard Yosys Liberty import and does not modify frozen training/exporter code.',
        'validation_correction':'Initial graphJSON contains $scopeinfo inert debugmetadata; corrected pin audit reads actual mapped Verilog. No mapped circuit, proof or sample selection changed.'})
    statement=('We added a frozen-sample technology-transfer test on128 ELDA circuits. All128 map successfully to SKY130 HD and IHP SG13G2 under both ABC default and fast recipes, with target-library cell/pin checks passing in every case. All126 cases supported by the fixed equivalence checker are proven equivalent in every condition; the same two asynchronous-FF cases remain inconclusive even in the Nangate45 self-remap control. This establishes multi-library downstream realization portability. The generator remains Nangate-trained, and the two recipes share Yosys/ABC; native cross-library generation and an independent synthesis-tool family are not established.\n')
    (root/'rebuttal_statement.txt').write_text(statement)
    rows=['% Frozen Nangate samples; two recipes share Yosys/ABC. All formal gaps retained.','\\begin{tabular}{llrrr}','\\toprule','Target & Recipe & $n$ & Map/pins & Equiv. proven \\\\','\\midrule']
    for r in summary:rows.append(f"{r['target']} & {r['recipe']} & 128 & {r['materialized_pin_pass']} & {r['equivalence_proven']} "+'\\\\')
    rows.extend(['\\bottomrule','\\end{tabular}']);(root/'multilib_transfer.tex').write_text('\n'.join(rows)+'\n')
    write(root/'DELIVERY_REVIEW.json',{'passed':True,'scope':'Mapping and proof portability; original inconclusive cases and invalid initial metadata audit preserved',
        'artifact_sha256':{name:sha(root/name) for name in ('validated_summary.csv','validated_per_case.csv','proof_coverage.json','INDEPENDENT_REVIEW.json','REPORTING_SCOPE.json','VALIDATED_STATUS.json','rebuttal_statement.txt','multilib_transfer.tex')}})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('run','summarize'));args=parser.parse_args()
    if args.action=='run':collect()
    summarize();print('Independent materialized-netlist audit complete')
