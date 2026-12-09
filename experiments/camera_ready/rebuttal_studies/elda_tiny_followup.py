"""Frozen validation-only, three-trial follow-up to the negative tiny run."""
import argparse
import ast
import copy
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from transformers import LlamaForCausalLM

import elda_tiny_capacity as original
import elda_tiny_factorized_model as factorized
import elda_tiny_preflight as plain
import elda_gpu_p1_capacity as gpu
import elda_p1_capacity as core
from audit_frozen import HERE, read, sha, write

ROOT = HERE/'run_20261028_tiny_factorized_search'
PREVIOUS = HERE/'run_20261028_tiny_capacity_gpu'
TRIALS = {
    'plain_lr3e4': {'architecture':'plain_hidden6','lr':3e-4,'parameters':413238},
    'factorized_lr6e5': {'architecture':'shared_rank8_hidden64','lr':6e-5,'parameters':413264},
    'factorized_lr3e4': {'architecture':'shared_rank8_hidden64','lr':3e-4,'parameters':413264},
}


def status(stage, **values):
    core.status(ROOT,stage,**values)


def configure(name, selected=False):
    info = TRIALS[name]
    cfg = plain.config if info['architecture']=='plain_hidden6' else factorized.config
    factory = LlamaForCausalLM if info['architecture']=='plain_hidden6' else factorized.build_model
    folder = ROOT/'selected' if selected else ROOT/'trials'/name
    original.ROOT, original.SMALL, original.OUT = ROOT, folder, ROOT/'evaluation'
    original.PARAMETERS, original.config = info['parameters'], cfg
    core.ROOT, core.SMALL, core.config, core.LlamaForCausalLM = ROOT, folder, cfg, factory
    gpu.ROOT, gpu.SMALL, gpu.OUT, gpu.setup_gpu = ROOT, folder, ROOT/'evaluation', original.setup
    return info, folder, cfg, factory


def freeze():
    ROOT.mkdir(exist_ok=True); (ROOT/'evaluation').mkdir(exist_ok=True)
    assert not (ROOT/'frozen_protocol.json').exists()
    assert read(ROOT/'preflight.json')['passed']
    parent = read(PREVIOUS/'frozen_protocol.json')
    p = copy.deepcopy(parent)
    p['created_utc'] = core.stamp()
    p['study'] = 'Validation-only fixed3trial optimization/parameter-allocation follow-up to negative0.413M run'
    p['parent_negative_result'] = {'path':str(PREVIOUS/'POSTRUN_REVIEW.json'),'sha256':sha(PREVIOUS/'POSTRUN_REVIEW.json'),'preserved':True}
    p['model'] = {'trials':TRIALS,'factorized_config':factorized.config().to_dict(),
                  'factorized_allocation':factorized.allocation(factorized.build_model()),
                  'initialization':'Shared rank8 token matrix N(0,.02), independent input/output projections N(0,1/sqrt(8)) to preserve effective matrix variance; decoder uses original Llama initialization',
                  'change':'Explicit architectural adaptation: shared/factorized vocabulary matrix and hidden64 instead of hidden6; same32994token vocabulary, SD representation, CSM and export semantics',
                  'parameter_convention':'Unique physical parameters; tied vocabulary counted once, even though state_dict has duplicate aliases'}
    p['hardware'] = {**parent['hardware'],'GPU_uuid':read(ROOT/'preflight.json')['GPU_uuid'],'GPU_name':read(ROOT/'preflight.json')['GPU_name']}
    p['training']['learning_rate'] = 'Per frozen trial specification'
    p['training']['seed'] = 20261027
    p['search'] = {'order':list(TRIALS),'pilot_updates_each':500,'selection':'Minimum observed real-validation token-weighted NLL across0/250/500updates; fixed trial order breaks exact ties; no generator samples or test-distribution metrics before selection',
                   'continuation':'Continue exactly one selected trial from its500update optimizer/RNG state to6000totalupdates; preserve immutable copies of all pilot checkpoints/trajectories',
                   'new_total_updates_max':7000,'all_trials_retained':True,
                   'old_plain_lr6e5':'Old trace serves as context only; no new pilot or generation; not an eligible candidate for this new search',
                   'no_adaptive_expansion':'No extra architecture, seed or learning rate if pilot/generation outcome is unfavorable'}
    p['generation']['selection'] = 'All3 pilots and validation-only trial selection finish first; selected continuation chooses lowest validationNLL across0..6000 before any new256attempt generation'
    p['training_function_reuse'] = 'Prior GPU train AST; change hardcoded parameter metadata and initial AdamW learning rate only. Pilot loop ends at500 with the6000update schedule unchanged; chosen optimizer/RNG state resumes to6000. Fixed model factory implements explicit factorization where specified.'
    p['evaluation']['native_methods'] = ['ELDA','ELDA_small','ELDA_tiny_followup','FrequencySampler']
    p['limitations'] += ['New validation search budget exceeds the original singleconfiguration run; exploratory follow-up motivated by observed negative results',
                         'Parameter tying/factorization changes architecture, not merely learning rate; not a pure original-architecture capacity ablation',
                         'One seed, fixed limited validation search, historical DiGress training exposure/representation/constraints remain unmatched']
    files = [Path(__file__), Path(factorized.__file__), HERE/'elda_tiny_followup_preflight.py', ROOT/'preflight.json',
             Path(original.__file__), Path(plain.__file__), Path(gpu.__file__), Path(core.__file__),
             HERE/'launch_tiny_followup.py',
             PREVIOUS/'frozen_protocol.json', PREVIOUS/'POSTRUN_REVIEW.json']
    p['sources_sha256'].update({str(f):sha(f) for f in files})
    for f, value in p['sources_sha256'].items(): assert sha(f)==value
    write(ROOT/'frozen_protocol.json',p)
    cache = HERE/'run_20261027_p1_capacity_gpu/small'
    for name in TRIALS:
        info, folder, cfg, factory = configure(name)
        folder.mkdir(parents=True,exist_ok=True)
        model = factory(cfg()); assert sum(v.numel() for v in model.parameters())==info['parameters']
        write(folder/'config.json',{'trial':info,'config':cfg().to_dict()})
        for item in ('tokens.pt','tokenization_audit.json'):
            (folder/item).symlink_to(cache/item)
    status('protocol_frozen',trials=3,maximum_total_updates=7000)


def run_training(name, maximum, selected=False):
    info, folder, _, _ = configure(name,selected)
    core.check(); gpu.UPDATES = maximum
    node = next(n for n in ast.parse(Path(gpu.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='train')
    class Tune(ast.NodeTransformer):
        parameters = 0
        learning_rates = 0
        def visit_Constant(self,node):
            if node.value==13427680:
                self.parameters += 1
                return ast.copy_location(ast.Constant(info['parameters']),node)
            if isinstance(node.value,float) and node.value==6e-5:
                self.learning_rates += 1
                return ast.copy_location(ast.Constant(info['lr']),node)
            return node
    tune = Tune(); node = tune.visit(node)
    assert tune.parameters==tune.learning_rates==1
    namespace = dict(vars(gpu))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(Path(gpu.__file__)),'exec'),namespace)
    namespace['train']()
    assert read(folder/'training_complete.json')['parameter_count']==info['parameters']


def pilot(name):
    status('pilot_training',trial=name)
    run_training(name,500)
    folder = ROOT/'trials'/name; backup = folder/'pilot'
    backup.mkdir(exist_ok=True)
    for item in ('best.pt','last.pt','training_complete.json','training_trace.json'):
        assert not (backup/item).exists()
        shutil.copy2(folder/item,backup/item)
    status('pilot_complete',trial=name)


def select():
    configure(next(iter(TRIALS))); core.check()
    records = []
    for name,info in TRIALS.items():
        folder = ROOT/'trials'/name/'pilot'
        summary = read(folder/'training_complete.json'); trace = read(folder/'training_trace.json')
        assert summary['terminal_step']==500 and [r['step'] for r in trace]==[0,250,500]
        records.append({'trial':name,**info,'best_validation_NLL':min(r['validation_NLL'] for r in trace),
                        'selected_pilot_step':min(trace,key=lambda r:r['validation_NLL'])['step'],
                        'pilot_file_sha256':{str(folder/item):sha(folder/item) for item in ('best.pt','last.pt','training_complete.json','training_trace.json')}})
    chosen = min(records,key=lambda r:(r['best_validation_NLL'],list(TRIALS).index(r['trial'])))
    assert not (ROOT/'trial_selection.json').exists()
    write(ROOT/'trial_selection.json',{'created_utc':core.stamp(),'selected_trial':chosen['trial'],'all_pilots':records,'generator_sampling_used':False,'test_metric_selection':False})
    (ROOT/'selected').symlink_to(ROOT/'trials'/chosen['trial'],target_is_directory=True)
    status('trial_selected',trial=chosen['trial'],pilot_validation_NLL=chosen['best_validation_NLL'])


def finish_train():
    name = read(ROOT/'trial_selection.json')['selected_trial']
    status('selected_training',trial=name)
    run_training(name,6000,selected=True)


def sample():
    configure(read(ROOT/'trial_selection.json')['selected_trial'],selected=True)
    status('sampling')
    original.sample()


def evaluate():
    configure(read(ROOT/'trial_selection.json')['selected_trial'],selected=True)
    status('evaluating')
    node = next(n for n in ast.parse(Path(original.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
    class Label(ast.NodeTransformer):
        def visit_Constant(self,node):
            if isinstance(node.value,str):
                if node.value=='ELDA_tiny': return ast.copy_location(ast.Constant('ELDA_tiny_followup'),node)
                if node.value=='ELDA_tiny minus DiGress': return ast.copy_location(ast.Constant('ELDA_tiny_followup minus DiGress'),node)
            return node
    namespace = dict(vars(original))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[Label().visit(node)],type_ignores=[])),str(Path(original.__file__)),'exec'),namespace)
    namespace['evaluate']()


def audit():
    name = read(ROOT/'trial_selection.json')['selected_trial']
    info, folder, cfg, factory = configure(name,selected=True)
    core.check(); selection = read(ROOT/'trial_selection.json')
    for record in selection['all_pilots']:
        assert all(sha(f)==value for f,value in record['pilot_file_sha256'].items())
    expected = min(selection['all_pilots'],key=lambda r:(r['best_validation_NLL'],list(TRIALS).index(r['trial'])))
    assert expected['trial']==name
    completion = read(folder/'training_complete.json'); trace = read(folder/'training_trace.json')
    best = min(trace,key=lambda r:r['validation_NLL'])
    assert completion['terminal_step']==6000 and completion['selected_step']==best['step']
    assert completion['checkpoint_sha256']==sha(folder/'best.pt')
    model = factory(cfg()); model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=False)['model'])
    assert sum(v.numel() for v in model.parameters())==info['parameters']
    if info['architecture']!='plain_hidden6': assert model.model.embed_tokens.tokens.weight is model.lm_head.tokens.weight
    data = torch.load(folder/'tokens.pt',map_location='cpu',weights_only=False,mmap=True)
    assert completion['terminal_targets_seen']==sum(len(s)-1 for s in data['train'][:48000])
    assert completion['selected_targets_seen']==sum(len(s)-1 for s in data['train'][:completion['selected_step']*8])
    tok,_ = core.pilot.runtime(); rows = read(folder/'all_attempts.json')
    assert len(rows)==256
    marker = folder/'model_selected_before_generation.json'
    assert (ROOT/'trial_selection.json').stat().st_mtime_ns<marker.stat().st_mtime_ns
    for i,r in enumerate(rows):
        directory = folder/f'attempts/attempt_{i:04d}'
        sequence = torch.load(directory/'tokens.pt',map_location='cpu',weights_only=True)
        assert r['seed']==20260629+i and len(sequence)==r['sequence_length']<=24576
        assert r['checkpoint_sha256']==completion['checkpoint_sha256']
        assert marker.stat().st_mtime_ns<(directory/'report.json').stat().st_mtime_ns
        assert tok.audit_tokens(sequence)['token_decode_valid']==r['token_decode_valid']
        assert core.complete(tok.audit_tokens(sequence))==r['native_complete']
        if r.get('yosys_valid'):
            assert r['strict_pass'] and all(r['yosys'][k] for k in ('yosys_read_verilog_pass','yosys_check_pass','yosys_synth_pass'))
            assert 'ERROR:' not in Path(r['yosys']['log']).read_text()
    result = {'passed':True,'selected_trial':name,'parameters':info['parameters'],'all3pilots_retained':True,
              'validation_only_selection_verified':True,'unique_tied_parameter_count_verified':True,
              'all256_attempts_retained':True,'all_token_audits_rebuilt':True,'original_negative_result_preserved':True,
              'source_hashes_unchanged':True,'scope':'Exploratory architecture/learning-rate follow-up; not an unchanged-architecture or training-exposure-matched DiGress causal comparison'}
    write(ROOT/'evaluation/audit.json',result); write(ROOT/'DELIVERY_REVIEW.json',result)
    status('complete',trial=name,attempts=256)


def pipeline():
    script = str(Path(__file__))
    for name in TRIALS:
        subprocess.run([sys.executable,'-u',script,'pilot','--trial',name],check=True)
    for action in ('select','finish_train','sample','evaluate','audit'):
        subprocess.run([sys.executable,'-u',script,action],check=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action',choices=('freeze','pilot','select','finish_train','sample','evaluate','audit','pipeline')); parser.add_argument('--trial',choices=list(TRIALS))
    args = parser.parse_args()
    if args.action=='pilot': assert args.trial; pilot(args.trial)
    else: globals()[args.action]()
