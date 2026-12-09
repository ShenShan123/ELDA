"""Independent provenance checks and complete presentation of the scaling study."""
import csv
import datetime
import statistics as st
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import assembly_scaling_study as study
from audit_frozen import HERE, HF, read, write, write_csv, sha


def review():
    root=study.OUT;protocol=study.verify();items=read(root/'selected_designs.json');bank=read(root/'candidate_bank.json')
    assert len(bank)==1024 and all(sha(r['path'])==r['sha256'] for r in bank)
    paths={r['path'] for r in bank};results=[];audit=[]
    for item in items:
        dest=Path(item['output_dir']);result=read(dest/'result.json');results.append(result)
        assert result['design_id']==item['design_id'] and result['size_bin']==item['size_bin']
        assert result.get('started_utc',protocol['created_utc'])>=protocol['created_utc']
        for key,hkey in [('manifest','manifest_sha256'),('source_graph_path','source_sha256'),('mapped_netlist_path','mapped_netlist_sha256')]:
            assert sha(item[key])==item[hkey]
        supervision=read(dest/'supervision.json')
        assert supervision['elapsed_seconds']>0 and supervision['peak_RSS_bytes']>0
        check={'design_id':item['design_id'],'status':result['status'],'source_unchanged':True,'pool_unchanged':True}
        if result['status']=='success':
            selected=read(dest/'selection.json')['models']['v61']['selected']
            selected_paths=[r['path'] for r in selected]
            assert set(selected_paths)<=paths and len(set(selected_paths))==item['partitions']
            graph=torch.load(dest/'assembled.pt',map_location='cpu',weights_only=False)
            assert graph.edge_index.numel() and graph.edge_index.min()>=0 and graph.edge_index.max()<graph.num_nodes
            cells=[i for i,x in enumerate(graph.x.reshape(-1).tolist()) if 0<=int(x)<139]
            assert len(cells)==result['assembled_cells']
            assert all(graph.scaffold_node_origin[i].startswith('generated_p') for i in cells)
            expected_count=0
            for p in selected_paths:
                g=torch.load(p,map_location='cpu',weights_only=False);x=g.x.reshape(-1)
                expected_count+=int(((x>=0)&(x<139)).sum().item())
            assert expected_count==len(cells),'Retrieved candidate cells must survive assembly'
            source=torch.load(item['source_graph_path'],map_location='cpu',weights_only=False)
            manifest=torch.load(item['manifest'],map_location='cpu',weights_only=False)
            original_cells={i for i,x in enumerate(source.x.reshape(-1).tolist()) if 0<=int(x)<139}
            removed=set().union(*(set(map(int,r['original_gate_node_ids'])) for r in manifest['partition_records']))
            assert original_cells<=removed
            assert result['retained_original_cells']==0
            export=read(dest/'export/assembled_practical_export_report.json')
            assert export['materializer_repair_ops']==result['materializer_repair_ops']==export['materializer_repair_breakdown']['total_ops']
            y=export['yosys'];assert y['returncode']==0 and all(y[k] for k in ('yosys_read_verilog_pass','yosys_check_pass','yosys_synth_pass'))
            reported=[int(n) for n in re.findall(r'Found and reported (\d+) problems\.',(dest/'export/yosys_flow.log').read_text())]
            assert reported,'Missing Yosys check diagnostics'
            check['yosys_reported_problem_counts']=reported
            stages=result['stage_seconds'];assert all(v>=0 for v in stages.values())
            assert 0<=result['pipeline_seconds']-sum(stages.values())<max(2.,.05*result['pipeline_seconds'])
            assert result['cold_process_wall_seconds']>=result['pipeline_seconds']
            for name,h in result['artifact_sha256'].items():assert sha(dest/name)==h
            check.update({'exact_candidate_cell_count_preserved':True,'all_original_cells_removed':True,
                'tool_receipts_pass':True,'all_stage_clocks_nonnegative_and_disjoint':True})
        audit.append(check)
    for low,high in study.BINS:
        members=[r for r in items if r['size_bin']==f'{low}-{high}']
        assert len(members)==5 and len({r['base_family'] for r in members})==5
        assert all(low<=r['nodes']<high and r['split']=='test' for r in members)
    checks={'passed':True,'all20_requests_accounted':len(results)==20,'candidate_bank_unchanged':True,
        'strict_test_split_all':True,'five_distinct_families_within_each_bin':True,
        'unique_base_families_across_bins':len({r['base_family'] for r in items}),
        'successes':sum(r['status']=='success' for r in results),'failures':[r['design_id'] for r in results if r['status']!='success'],
        'logs_with_all_checks_zero_problems':sum('yosys_reported_problem_counts' in r and all(n==0 for n in r['yosys_reported_problem_counts']) for r in audit),
        'per_design':audit,'scope':'Engineering requests on fixed retrieved candidates and real scaffolds; not new direct AR scale, functional equivalence, or population success guarantee.'}
    write(root/'INDEPENDENT_REVIEW.json',checks)
    return items,results


def present(items,results):
    root=study.OUT
    with (root/'summary.csv').open() as f:summary=list(csv.DictReader(f))
    compact=[]
    def peak(r):
        return max(r['supervisor_sampled_process_tree_peak_RSS_bytes'],r.get('sampled_process_tree_peak_RSS_bytes',{}).get('overall',0))
    for row in summary:
        group=[r for r in results if r['size_bin']==row['target_node_bin']]
        valid=[r for r in group if r['status']=='success']
        compact.append({'target_graph_node_bin':row['target_node_bin'],'requests':len(group),'success':len(valid),
            'target_nodes_min':min(r['target_nodes'] for r in group),'target_nodes_max':max(r['target_nodes'] for r in group),
            'partitions_min':min(r['target_partitions'] for r in group),'partitions_max':max(r['target_partitions'] for r in group),
            'assembled_cells_min':min((r['assembled_cells'] for r in valid),default=None),'assembled_cells_max':max((r['assembled_cells'] for r in valid),default=None),
            'assembled_nodes_min':min((r['assembled_nodes'] for r in valid),default=None),'assembled_nodes_max':max((r['assembled_nodes'] for r in valid),default=None),
            'pipeline_seconds_median':st.median(r['pipeline_seconds'] for r in valid) if valid else None,
            'cold_process_seconds_median':st.median(r['cold_process_wall_seconds'] for r in group),
            'process_tree_peak_RSS_GiB_median':st.median(peak(r)/2**30 for r in group),
            'process_tree_peak_RSS_GiB_max':max(peak(r)/2**30 for r in group),
            'materializer_repairs_mean':st.mean(r['materializer_repair_ops'] for r in valid) if valid else None})
    write_csv(root/'rebuttal_summary.csv',compact)
    adapter=[]
    for r in results:
        row={'design_id':r['design_id'],'size_bin':r['size_bin'],'status':r['status'],**r.get('boundary_adapter',{}),
             **{'materializer_'+k:v for k,v in r.get('materializer_repair_breakdown',{}).items()}}
        adapter.append(row)
    keys=sorted(set().union(*(r.keys() for r in adapter)))
    write_csv(root/'adapter_diagnostics.csv',[{k:r.get(k) for k in keys} for r in adapter])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4));colors=['#4c78a8','#f2a541','#8c6bb1','#25936f']
    for (low,high),color in zip(study.BINS,colors):
        group=[r for r in results if r['size_bin']==f'{low}-{high}' and r['status']=='success']
        label=f'{low//1000}k–{high//1000}k target nodes'
        x=[r['assembled_cells'] for r in group]
        axes[0].scatter(x,[r['pipeline_seconds'] for r in group],color=color,label=label)
        axes[1].scatter(x,[peak(r)/2**30 for r in group],color=color,label=label)
    for ax in axes:ax.set_xlabel('Assembled cells');ax.grid(alpha=.15)
    axes[0].set_ylabel('Retrieval → Yosys time (s)');axes[1].set_ylabel('Sampled process-tree peak RSS (GiB)')
    axes[0].legend(fontsize=8);fig.suptitle('Fixed-bank retrieval and scaffold assembly; 5 designs per size bin')
    fig.text(.5,.015,'Same 1,024 frozen candidates and assembly rules. Timing excludes candidate generation and process initialization.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,.94]);fig.savefig(root/'assembly_scaling.pdf');fig.savefig(root/'assembly_scaling.png',dpi=150);plt.close(fig)
    phases=['retrieval','assembly','materialization_excluding_yosys','yosys'];labels=['Retrieval','Assembly + source contract','Materialization','Yosys']
    fig,ax=plt.subplots(figsize=(8,4));bottom=np.zeros(4)
    for phase,label in zip(phases,labels):
        heights=[]
        for lo,hi in study.BINS:
            values=[r['stage_seconds'][phase] for r in results if r['size_bin']==f'{lo}-{hi}' and r['status']=='success']
            heights.append(st.mean(values) if values else np.nan)
        ax.bar(range(4),heights,bottom=bottom,label=label);bottom+=heights
    ax.set_xticks(range(4),[f'{a//1000}k–{b//1000}k' for a,b in study.BINS]);ax.set_xlabel('Target graph nodes');ax.set_ylabel('Mean stage time (s)')
    ax.legend(fontsize=8);ax.set_title('Mean costs of disjoint CPU pipeline stages')
    fig.tight_layout();fig.savefig(root/'assembly_stage_costs.pdf');fig.savefig(root/'assembly_stage_costs.png',dpi=150);plt.close(fig)
    with (HF/'attempts/ELDA/attempts.csv').open() as f:ledger=list(csv.DictReader(f))
    scope={'candidate_generation_seconds_archived_sum':sum(float(r['generation_seconds']) for r in ledger),
        'candidate_generation_hours_archived_sum':sum(float(r['generation_seconds']) for r in ledger)/3600,
        'pool_generation_scope':'One-time archived generation wall durations on historical hardware, not measured on this CPU run; not included in retrieval-to-Yosys times.',
        'per_design_time':'Pipeline begins with prepared frozen profile cache; worker/cold-process initialization separately reported. Source-contract cache starts empty per design.',
        'sampling_scope':'Each design run once, n=5/bin; medians across distinct workloads, not repeated timing precision. Families can recur across bins.',
        'memory_scope':'Maximum of10ms pipeline worker monitor and250ms whole-process supervisor monitor, summing live worker+descendant RSS inclruntime/bank/Yosys. Not GPU memory, PSS or isolated assembly-data size.',
        'result_scope':'Fixed-pool scaffold assembly and tool acceptance; no new P&R, functional correctness, or larger direct AR generation claim.'}
    scope['adapter_scope']='All extra-boundary merges, missing-boundary splits, incidence drops, allocator capacity/collision diagnostics and materializer mutations retained. Tool acceptance does not establish global budget/capacity preservation or zero-repair assembly.'
    write(root/'REPORTING_SCOPE.json',scope)
    a=compact[-1]
    def number(x):return f'{x:.2f}' if x is not None else 'unavailable'
    text=(f"Direct generation remains bounded to partitions (observed maximum 151 cells). We added a fixed-bank scaling experiment: five strict-test designs in each of four target-size bins (2k–4k/4k–8k/8k–16k/16k–32k graph nodes), using the same 1,024 frozen candidates, matching score and scaffold assembler. "
          f"The largest bin contains {a['partitions_min']}–{a['partitions_max']} partitions and {a['assembled_cells_min']}–{a['assembled_cells_max']} assembled cells; {sum(r['status']=='success' for r in results)}/20 requests passed assembly, export and Yosys. "
          f"Its median retrieval-to-Yosys time was {number(a['pipeline_seconds_median'])}s and median process-tree peak RSS {number(a['process_tree_peak_RSS_GiB_median'])}GiB. "
          "All partition cells come from generated candidates; target statistics guide retrieval, and the real scaffold plus deterministic adapter determines cross-partition connections. Candidate generation is a separate one-time cost. This establishes measured integration scalability while distinguishing it from direct full-design generation.\n")
    (root/'rebuttal_statement.txt').write_text(text)
    write(root/'DELIVERY_REVIEW.json',{'passed':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'independent_audit_pass':True,'source_sha256':{str(Path(__file__)):sha(__file__)},
        'artifact_sha256':{name:sha(root/name) for name in ('rebuttal_summary.csv','summary.csv','per_design.csv','adapter_diagnostics.csv','INDEPENDENT_REVIEW.json','REPORTING_SCOPE.json','assembly_scaling.pdf','assembly_scaling.png','assembly_stage_costs.pdf','rebuttal_statement.txt')}})


if __name__=='__main__':
    inputs,results=review();present(inputs,results);print('Independent scaling review passed')
