"""One predeclared ~0.413M ELDA run; original models and results stay frozen."""
import argparse
import ast
import copy
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import elda_gpu_p1_capacity as gpu
import elda_p1_capacity as core
import elda_p1_capacity_evaluate as metrics
from elda_tiny_preflight import config
from audit_frozen import HERE, HF, read, sha, write, write_csv, complete, w1
from correct_evaluation_views import NATIVE, RAW, degree_vector, kernel_mean
from g2pt_common_inventory import inventory, gaussian

ROOT = HERE / 'run_20261028_tiny_capacity_gpu'
SMALL = ROOT / 'tiny'
OUT = ROOT / 'evaluation'
OLD = HERE / 'run_20261027_p1_capacity_gpu'
PARAMETERS = 413238
SEED = 20261027


def bind():
    core.ROOT, core.SMALL = ROOT, SMALL
    core.config = config
    gpu.ROOT, gpu.SMALL, gpu.OUT = ROOT, SMALL, OUT
    gpu.setup_gpu = setup


def setup():
    p = core.check()
    assert torch.cuda.is_available()
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid) == p['hardware']['GPU_uuid']
    os.sched_setaffinity(0, set(p['hardware']['CPU_affinity']))
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(.30, 12*2**30/props.total_memory), 0)
    started = time.monotonic()
    while torch.cuda.mem_get_info()[0] < 14*2**30:
        core.status(ROOT, 'waiting_for_memory', minimum_free_GiB=14)
        if time.monotonic()-started > 2*3600:
            raise RuntimeError('Memory admission budget exhausted; other jobs untouched')
        time.sleep(30)
    return p


def freeze():
    ROOT.mkdir(exist_ok=True); SMALL.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
    assert not (ROOT/'frozen_protocol.json').exists()
    preflight = read(ROOT/'preflight.json'); assert preflight['passed']
    model = core.LlamaForCausalLM(config())
    assert sum(v.numel() for v in model.parameters()) == PARAMETERS
    del model
    parent = read(OLD/'frozen_protocol.json')
    assert sha(OLD/'small/tokens.pt') == read(OLD/'small/tokenization_audit.json')['cache_sha256']
    sources = [Path(__file__), HERE/'elda_tiny_preflight.py', ROOT/'preflight.json',
               Path(gpu.__file__), Path(core.__file__), Path(metrics.__file__),
               HERE/'gru_endpoint_pilot.py', HERE/'evaluate_gru_pilot.py',
               HERE/'g2pt_common_inventory.py', HERE/'digress_common_inventory.py',
               HERE/'audit_frozen.py', HERE/'correct_evaluation_views.py',
               OLD/'frozen_protocol.json', OLD/'small/tokens.pt', OLD/'small/tokenization_audit.json',
               HERE/'run_20261025/evaluation_corrections/calibration.json',
               NATIVE/'native_v61_reference_rows_dedup11390.jsonl',
               RAW/'reference_dedup11392.jsonl', RAW/'generated_digress_full.jsonl',
               HERE/'run_20261028_digress_common_inventory/calibration.json',
               HERE/'run_20261028_digress_common_inventory/parameter_audit.json',
               core.pilot.LIB, core.pilot.DATA/'mapping_v61.txt',
               core.REPO/'elda/models/seq_models.py',
               core.REPO/'elda/datamodules/data/circuit_source_net_tokenizer.py',
               core.REPO/'tools/export_v2_pin_slot_strict.py']
    for base in (HF/'attempts/ELDA', OLD/'small', HF/'attempts/FrequencySampler'):
        for index in range(256):
            directory = base/f'attempts/attempt_{index:04d}'
            sources.extend(f for f in (directory/'report.json', directory/'payload.json', directory/'decoded_graph.pt') if f.exists())
    p = {'created_utc': core.stamp(), 'study': 'Fixed413238-parameter ELDA-tiny, near413234-parameter frozen DiGress',
         'main_weights_and_old_results_unchanged': True,
         'model': {'parameters': PARAMETERS, 'config': config().to_dict(), 'embedding_head_parameters': 395928,
                   'limitation': '95.81% parameters in untied vocabulary matrices; hidden6 is a severe representation bottleneck, FF472 chosen once to match total parameters, not by quality'},
         'hardware': {'GPU_uuid': preflight['GPU_uuid'], 'GPU_name': preflight['GPU_name'],
                      'CPU_affinity': preflight['training_affinity'], 'allocator_max_GiB': 12,
                      'minimum_free_GiB': 14, 'shared_GPU': True,
                      'note': 'Preflight CUDA ordinal0 resolved to physical RTX PRO6000; formal stages pin that exact UUID, not an assumed nvidia-smi index'},
         'data': {'cache': str(OLD/'small/tokens.pt'), 'train_objects': 48000, 'validation_objects': 256,
                  'order': 'Exact same cached sequences and order as13.43M ELDA-small; no truncation/TBPTT/data substitution',
                  'historical_population': 171192, 'parent_protocol_sha256': sha(OLD/'frozen_protocol.json')},
         'training': copy.deepcopy(parent['training']),
         'generation': {'attempts': 256, 'seed': '20260629+index', 'max_length': 24576,
                        'timeout_seconds': 1800, 'batch': 1, 'top_k': 20, 'temperature': 1.,
                        'mask': 'Same current reference CSM and safety processor as13.43M small; SOS only',
                        'precision': 'fp32 weights, bf16 autocast', 'retry_repair_replacement': False,
                        'selection': 'Freeze best real-validation tokenNLL checkpoint before any generation; retain all attempts and failures'},
         'profiling': {},
         'evaluation': {'native_methods': ['ELDA','ELDA_small','ELDA_tiny','FrequencySampler'],
                        'native_reference': 'Unchanged11390 historical-lineage deduplicated real objects',
                        'native_metrics': ['degree_MMD2','node_count_W1','edge_count_W1','density_W1','component_count_W1_refmean','component_fraction_W1','LCC_ratio_W1','hA2_mean_ratio_target1','source_kind_demand_fanout_TV'],
                        'native_kernel': 'Unchanged training-derived native sigma2; all complete outputs and equal common complete prefix, with all256 attempts as success denominator',
                        'DiGress_common_view': '139-dimensional cell-type inventory, exclude net139/boundary140, no edges or repair; first256attempts/alltyped and equal typed prefix',
                        'common_metrics': ['cell_count_W1','type_counts_MMD2','type_proportions_MMD2','pooled_cell_type_TV','distinct_type_count_W1','type_entropy_W1_nats'],
                        'common_kernels': 'Exactly previous train-only count/proportion calibration; no generated calibration',
                        'uncertainty': '5000 independent output-bootstrap replicates seed20261028, marginal95% for tiny-minus-DiGress count/proportion MMD2; fixed models/reference/kernels, exploratory'},
         'limitations': ['One fixed architecture/seed, no quality-based architecture/seed selection',
                        'Parameter count matched toDiGress; representation/mask/optimization and historical training exposure still differ',
                        'Full/small/tiny share cached exposure protocol, but full historical checkpoint has additional training',
                        'No cross-representation connectivity comparison; inventories do not establish functional correctness'],
         'sources_sha256': {str(f): sha(f) for f in sources}}
    p['training']['seed'] = SEED
    p['training_function_reuse'] = 'Exact prior GPU train function AST; replace only hardcoded13427680 metadata constant by413238. Config comes from fixed tiny config. No other training operations changed.'
    write(ROOT/'frozen_protocol.json', p); write(SMALL/'config.json', config().to_dict())
    for name in ('tokens.pt','tokenization_audit.json'):
        destination = SMALL/name
        assert not destination.exists()
        destination.symlink_to(OLD/'small'/name)
    core.status(ROOT, 'protocol_frozen', parameters=PARAMETERS)


def train():
    core.check()
    node = next(n for n in ast.parse(Path(gpu.__file__).read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'train')
    class Metadata(ast.NodeTransformer):
        count = 0
        def visit_Constant(self, node):
            if node.value == 13427680:
                self.count += 1
                return ast.copy_location(ast.Constant(PARAMETERS), node)
            return node
    patch = Metadata(); node = patch.visit(node); assert patch.count == 1
    namespace = dict(vars(gpu))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(Path(gpu.__file__)), 'exec'), namespace)
    namespace['train']()
    assert read(SMALL/'training_complete.json')['parameter_count'] == PARAMETERS


def sample():
    setup(); selected = read(SMALL/'training_complete.json')
    assert sha(SMALL/'best.pt') == selected['checkpoint_sha256']
    marker = SMALL/'model_selected_before_generation.json'
    if not marker.exists():
        write(marker, {'created_utc': core.stamp(), **selected})
    assert read(marker)['checkpoint_sha256'] == selected['checkpoint_sha256']
    model = core.LlamaForCausalLM(config()).cuda()
    model.load_state_dict(torch.load(SMALL/'best.pt', map_location='cpu', weights_only=False)['model']); model.eval()
    for index in range(256):
        directory = SMALL/f'attempts/attempt_{index:04d}'
        if not (directory/'report.json').exists():
            gpu.generate(model, index, directory, profiling=False, instrument=False)
        core.status(SMALL, 'sampling', completed=index+1, planned=256)
    write(SMALL/'all_attempts.json', [read(SMALL/f'attempts/attempt_{i:04d}/report.json') for i in range(256)])


def evaluate():
    core.check(); torch.set_num_threads(2)
    tok, _ = core.pilot.runtime(); functions = core.functions()
    refs = metrics.rows(NATIVE/'native_v61_reference_rows_dedup11390.jsonl')
    reference = [r['feature'] for r in refs]; matrix = np.stack([degree_vector(f) for f in reference])
    native_sigma = read(HERE/'run_20261025/evaluation_corrections/calibration.json')['native_sigma2']
    xx = kernel_mean(matrix, matrix, native_sigma)
    ref_hist = Counter()
    for r in refs:
        ref_hist.update({tuple(k.split('|',1)): v for k,v in r['fanout_hist'].items()})
    populations = {}; histograms = {}; details = []; inventories = {}
    for name, base in [('ELDA',HF/'attempts/ELDA'),('ELDA_small',OLD/'small'),('ELDA_tiny',SMALL),('FrequencySampler',HF/'attempts/FrequencySampler')]:
        features = []; hist = []; types = []
        for i in range(256):
            d = base/f'attempts/attempt_{i:04d}'; r = read(d/'report.json')
            details.append({'method':name,'attempt':i,'native_complete':complete(r),'archived_strict_yosys':bool(r.get('strict_pass') and r.get('yosys_valid')),'sequence_length':r.get('sequence_length'),'failure_stage':r.get('failure_stage','')})
            if not complete(r): continue
            graph = torch.load(d/'decoded_graph.pt', map_location='cpu', weights_only=False)
            features.append(functions['graph_feature_payload'](graph)); payload = read(d/'payload.json')
            hist.append(functions['source_load_hist'](payload))
            v = inventory({'labels':graph.x.reshape(-1).tolist(),'node_count':int(graph.num_nodes)})
            decoded = np.zeros(139)
            labels = {v:k for k,v in tok.label_to_cell.items()}
            for cell in payload['cells']: decoded[labels[cell['cell_type']]] += 1
            assert np.array_equal(v, decoded); types.append(v)
        populations[name] = features; histograms[name] = hist
        if name != 'FrequencySampler': inventories[name] = np.asarray(types).reshape(-1,139)
    common = min(map(len,populations.values())); results = []
    for name, fs in populations.items():
        for population, n in [('all_complete',len(fs)),('equal_complete_n',common)]:
            results.append({'method':name,'population':population,'attempts':256,
                            **metrics.feature_summary(fs[:n],reference,native_sigma,matrix,xx),
                            **metrics.add_metrics(fs[:n],reference,histograms[name][:n],ref_hist)})
    write_csv(OUT/'native_metrics.csv', results); write_csv(OUT/'attempt_coverage.csv',details)
    # Same-observable inventory comparison; deliberately omit connectivity.
    raw = {r['path']:inventory(r['feature']) for r in metrics.rows(RAW/'reference_dedup11392.jsonl')}
    assert len(raw) == len(refs) == 11390
    assert all(np.array_equal(raw[r['path']],inventory(r['feature'])) for r in refs)
    counts = np.stack([raw[r['path']] for r in refs]); prop = counts/counts.sum(1,keepdims=True)
    ent = -(prop*np.log(np.maximum(prop,1e-300))).sum(1)
    dig = []; coverage = []
    for i,r in enumerate(metrics.rows(RAW/'generated_digress_full.jsonl')[:256]):
        try:
            if r.get('error'): raise ValueError(r['error'])
            dig.append(inventory(r['feature'])); coverage.append({'method':'DiGress','attempt':i,'typed_complete':True})
        except ValueError as exc: coverage.append({'method':'DiGress','attempt':i,'typed_complete':False,'reason':str(exc)})
    inventories['DiGress'] = np.asarray(dig).reshape(-1,139)
    calibration = read(HERE/'run_20261028_digress_common_inventory/calibration.json')
    references = {'counts':counts,'proportions':prop}
    reference_k = {kind:kernel_mean(v,v,calibration[kind]) for kind,v in references.items()}
    common = min(len(v) for v in inventories.values()); table = []; draws = {}; rng = np.random.default_rng(20261028)
    for population in ('all_typed_complete','equal_typed_complete_n'):
        for name, values in inventories.items():
            v = values if population == 'all_typed_complete' else values[:common]
            row = {'method':name,'population':population,'attempts':256,'typed_complete':len(values),'distribution_n':len(v)}
            if not len(v):
                row.update({key:None for key in read(ROOT/'frozen_protocol.json')['evaluation']['common_metrics']}); table.append(row); continue
            p = v/v.sum(1,keepdims=True)
            row.update(cell_count_W1=w1(counts.sum(1).tolist(),v.sum(1).tolist()),
                       pooled_cell_type_TV=float(abs(v.sum(0)/v.sum()-counts.sum(0)/counts.sum()).sum()/2),
                       distinct_type_count_W1=w1((counts>0).sum(1).tolist(),(v>0).sum(1).tolist()),
                       type_entropy_W1_nats=w1(ent.tolist(),(-(p*np.log(np.maximum(p,1e-300))).sum(1)).tolist()))
            for kind,y in [('counts',v),('proportions',p)]:
                within = gaussian(y,y,calibration[kind]); cross = gaussian(y,references[kind],calibration[kind]).mean(1)
                row['type_'+kind+'_MMD2'] = float(reference_k[kind]+within.mean()-2*cross.mean())
                if population == 'equal_typed_complete_n':
                    weights = rng.multinomial(common,np.full(common,1/common),size=5000).astype(float)/common
                    draws[name,kind] = reference_k[kind]+np.einsum('bi,ij,bj->b',weights,within,weights,optimize=True)-2*weights@cross
            table.append(row)
    contrasts = []
    points = {r['method']:r for r in table if r['population']=='equal_typed_complete_n'}
    if common:
        for kind in ('counts','proportions'):
            difference = draws['ELDA_tiny',kind]-draws['DiGress',kind]
            contrasts.append({'contrast':'ELDA_tiny minus DiGress','metric':'type_'+kind+'_MMD2','n':common,'point_difference':points['ELDA_tiny']['type_'+kind+'_MMD2']-points['DiGress']['type_'+kind+'_MMD2'],'exploratory95_low':float(np.quantile(difference,.025)),'exploratory95_high':float(np.quantile(difference,.975))})
    write_csv(OUT/'inventory_metrics.csv',table); write_csv(OUT/'inventory_contrasts.csv',contrasts)
    if not contrasts:
        (OUT/'inventory_contrasts.csv').write_text('contrast,metric,n,point_difference,exploratory95_low,exploratory95_high\n')
    write_csv(OUT/'digress_coverage.csv',coverage)
    write(OUT/'results.json',{'native':results,'inventory':table,'contrasts':contrasts,'scope':read(ROOT/'frozen_protocol.json')['limitations']})


def audit():
    core.check(); tok,_ = core.pilot.runtime()
    trace = read(SMALL/'training_trace.json'); tc = read(SMALL/'training_complete.json')
    best = min(trace,key=lambda r:r['validation_NLL'])
    assert tc['parameter_count'] == PARAMETERS and tc['selected_step'] == best['step']
    data = torch.load(SMALL/'tokens.pt',map_location='cpu',weights_only=False,mmap=True)
    assert tc['selected_targets_seen'] == sum(len(s)-1 for s in data['train'][:tc['selected_step']*8])
    assert tc['terminal_targets_seen'] == sum(len(s)-1 for s in data['train'][:tc['terminal_step']*8])
    assert sha(SMALL/'best.pt') == tc['checkpoint_sha256']
    weight = torch.load(SMALL/'best.pt',map_location='cpu',weights_only=False)
    assert sum(v.numel() for v in weight['model'].values()) == PARAMETERS
    marker = SMALL/'model_selected_before_generation.json'
    attempts = read(SMALL/'all_attempts.json'); assert len(attempts) == 256
    for i,r in enumerate(attempts):
        d = SMALL/f'attempts/attempt_{i:04d}'
        assert r['seed'] == 20260629+i and r['checkpoint_sha256'] == tc['checkpoint_sha256']
        s = torch.load(d/'tokens.pt',map_location='cpu',weights_only=True)
        assert len(s) == r['sequence_length'] <= 24576
        assert complete(tok.audit_tokens(s)) == complete(r)
        assert marker.stat().st_mtime_ns < (d/'report.json').stat().st_mtime_ns
        if r.get('yosys_valid'):
            assert r['strict_pass']
            y = r['yosys']; assert all(y[k] for k in ('yosys_read_verilog_pass','yosys_check_pass','yosys_synth_pass'))
            assert 'ERROR:' not in Path(y['log']).read_text()
    write(OUT/'audit.json',{'passed':True,'parameter_count':PARAMETERS,'validation_selection_verified':True,'exposure_reconstructed':True,'all256_attempts_retained':True,'all_token_audits_rebuilt':True,'old_source_hashes_unchanged':True,'parameter_matched_DiGress':413234,'training_representation_masks_not_cross_method_matched':True})
    core.status(ROOT,'complete',attempts=256,parameters=PARAMETERS)


def pipeline():
    for action in ('train','sample','evaluate','audit'):
        core.status(ROOT,'running',action=action)
        subprocess.run([sys.executable,'-u',str(Path(__file__)),action],check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action',choices=('freeze','train','sample','evaluate','audit','pipeline'))
    args = parser.parse_args(); bind(); globals()[args.action]()
