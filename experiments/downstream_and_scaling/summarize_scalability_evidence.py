"""Read-only summary of direct generation, scaffold provenance and measured costs."""
import csv
import statistics as st
from pathlib import Path

import torch

from audit_frozen import HERE, HF, WORK, read, write, write_csv, sha

OUT=HERE/'run_20261028_scalability_evidence'
ASSEMBLY=WORK/'eda_synthesis_baselines/results/source_net_v61/full_design_stitch/random100_medium_n1900_3500_strict_20260724'
PROFILE=HERE/'run_20261027_p1_capacity_gpu/profile'


def bounds(values):
    return {'n':len(values),'min':min(values),'median':st.median(values),'max':max(values),'total':sum(values)}


def main():
    OUT.mkdir(exist_ok=True)
    ledger_path=HF/'attempts/ELDA/attempts.csv'
    with ledger_path.open() as f:ledger=list(csv.DictReader(f))
    assert len(ledger)==1024
    direct={k:bounds([float(r[k]) for r in ledger]) for k in ('cell_count','source_count','demand_count','sequence_length','generation_seconds')}
    direct['cell_plus_source_node_count']=bounds([int(r['cell_count'])+int(r['source_count']) for r in ledger])
    direct['strict_yosys_successes']=sum(r['strict_pass']=='True' and r['yosys_valid']=='True' for r in ledger)
    direct['observed_size_not_theoretical_limit']=True
    manifest_path=ASSEMBLY/'experiment_manifest.json';manifest=read(manifest_path)
    provenance=[]
    for item in manifest['designs']:
        report_path=Path(item['design_dir'])/'common_k1024/v61/scaffold_generated_replace_all_report.json'
        report=read(report_path);path=Path(report['hybrid_graph_path'])
        graph=torch.load(path,map_location='cpu',weights_only=False)
        labels=graph.x.reshape(-1).tolist();origins=graph.scaffold_node_origin
        cells=[i for i,label in enumerate(labels) if 0<=int(label)<139]
        generated=[i for i in cells if origins[i].startswith('generated_p')]
        retained=[i for i in cells if origins[i].startswith('source_keep:')]
        assert len(cells)==len(generated)+len(retained)
        assert len(report['partition_ids'])==item['partitions']
        provenance.append({'design_id':item['design_id'],'split':item['split'],'target_nodes':item['nodes'],
            'replaced_partitions':item['partitions'],'assembled_nodes':int(graph.num_nodes),
            'assembled_cells':len(cells),'generated_candidate_cells':len(generated),'retained_original_cells':len(retained),
            'retained_scaffold_nodes':sum(s.startswith('source_keep:') for s in origins),
            'graph_path':str(path),'graph_sha256':sha(path),'report_path':str(report_path),'report_sha256':sha(report_path)})
    write_csv(OUT/'assembly_cell_origins.csv',provenance)
    assembly={key:bounds([r[key] for r in provenance]) for key in ('target_nodes','replaced_partitions','assembled_nodes','assembled_cells','generated_candidate_cells','retained_original_cells','retained_scaffold_nodes')}
    assembly.update({'candidate_budget_per_method':manifest['candidate_budget_per_method'],'split_counts':manifest['split_counts'],
        'all_partitions_replaced':True,'all_assembled_cells_from_generated_candidates':all(r['retained_original_cells']==0 for r in provenance),
        'scope':'Origin counts are at stitched graph stage before post-stitch materializer/legalizer; scaffold dictates global connections and interfaces. Not one-shot full-design generation.'})
    with (ASSEMBLY/'summary/per_design_metrics.csv').open() as f:metrics=[r for r in csv.DictReader(f) if r['method']=='ELDA']
    assert len(metrics)==100
    assembly['yosys_synth_pass']=sum(int(r['yosys_synth']) for r in metrics)
    assembly['routed_GDS_flow_pass']=sum(int(r['routed_gds_flow']) for r in metrics)
    assembly['post_stitch_materializer_repairs_mean']=st.mean(float(r['post_stitch_materializer_repair_ops']) for r in metrics)
    assembly['interface_adapter_operations_excluded_from_publication_repair_columns']=True
    with (PROFILE/'summary.csv').open() as f:profile=list(csv.DictReader(f))
    cost=[]
    for r in profile:
        if r['grouping']!='actual_cell_count':continue
        cost.append({'actual_cells_min':int(float(r['cell_count_min'])),'actual_cells_max':int(float(r['cell_count_max'])),
            'requests':int(r['attempts']),'strict_yosys':int(r['strict_yosys']),
            'generation_seconds_median':float(r['generation_seconds_median']),
            'GPU_peak_allocated_GiB_median':float(r['GPU_peak_allocated_bytes_median'])/2**30,
            'GPU_peak_reserved_GiB_median':float(r['GPU_peak_reserved_bytes_median'])/2**30,
            'CPU_sampled_peak_RSS_GiB_median':float(r['CPU_generation_sampled_peak_RSS_bytes_median'])/2**30})
    write_csv(OUT/'free_generation_cost_by_actual_size.csv',cost)
    inputs=[Path(__file__),ledger_path,manifest_path,ASSEMBLY/'summary/per_design_metrics.csv',PROFILE/'summary.csv',
            PROFILE/'rebuttal_measurements.csv',PROFILE/'archived_size_replay/summary.csv',PROFILE/'archived_size_replay/paired_overhead_summary.json']
    write(OUT/'EVIDENCE.json',{'direct_generation':direct,'assembly':assembly,'free_generation_costs':cost,
        'fixed_trace_CSM_overhead':read(PROFILE/'archived_size_replay/paired_overhead_summary.json'),
        'measurement_scope':'Shared A10040GB, batch1, full frozen ELDA BF16, KVcache, topk20,temp1,max24576. Free generation excludes load/warmup/export. RSS sampled10ms. Memory includes model/KV/runtime, not CSM alone. Fixed-trace replay costs are not free-generation latency or success-rate evidence.',
        'capacity_scope':'Observed direct output max151cells; new memory profiling observed56–122cells. Assembly maxima are not direct autoregressive capacity.',
        'source_sha256':{str(p):sha(p) for p in inputs}})
    print('Evidence saved:',OUT)


if __name__=='__main__':main()
