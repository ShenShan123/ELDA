"""Original G2PT sampler helpers, fresh frozen seeds, incremental raw receipts."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE/'run_20261029_small_g2pt_repeat'
BASE = HERE.parents[2]/'eda_synthesis_baselines'


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def run(preflight=False):
    import torch
    import transformers
    sys.path.insert(0,str(BASE/'g2pt'))
    import sample
    from model import GPTConfig,GPT
    decoder_path=BASE/'eval_bridge/g2pt/decode_g2pt_sequences_to_graphs.py'
    spec=importlib.util.spec_from_file_location('repeat_g2pt_decoder',decoder_path)
    decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
    p=json.loads((ROOT/'frozen_protocol.json').read_text()) if not preflight else None
    checkpoint=BASE/'results/g2pt/phase6_full_labeled_e25_v2/checkpoints/ckpt_best.pt'
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    os.sched_setaffinity(0,set(range(8,12)))
    assert torch.cuda.is_available()
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid)=='1a815b7e-3174-7372-912e-2a82ce8fb5ef'
    torch.cuda.set_per_process_memory_fraction(min(.3,12*2**30/props.total_memory))
    assert torch.cuda.mem_get_info()[0]>=14*2**30
    device,ctx=sample.setup_device(2026102910,'cuda')
    tokenizer=sample.AutoTokenizer.from_pretrained(str(BASE/'g2pt/tokenizers/gc_full_full_labeled'),local_files_only=True)
    # Explicit load flag handles the newer torch default for trusted local checkpoints.
    obj=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=GPT(GPTConfig(**obj['model_args']))
    state={k.removeprefix('_orig_mod.'):v for k,v in obj['model'].items()}
    model.load_state_dict(state,strict=True)
    native_count=sum(x.numel() for x in model.parameters())
    assert native_count==13216896
    native=model.eval().to(device)
    model=native.to_hf().eval().to(device)
    bos,eos,pad=sample.configure_generation_special_tokens(model,tokenizer,eos_token='<eog>')
    input_ids=tokenizer(['<boc>'],return_tensors='pt')['input_ids'].to(device)
    with torch.inference_mode():
        native_logits=native.log_probs(input_ids)
        hf_logits=model(input_ids).logits
    conversion_error=float((native_logits-hf_logits).abs().max())
    # Historical to_hf uses GPT2's default GELU approximation whereas native
    # training uses nn.GELU. Do not silently change the historical sampling model.
    # Verify the wrapper against the original sampler's actual HF load path.
    if preflight:
        original_load=torch.load
        def trusted_load(*args,**kwargs):
            kwargs.setdefault('weights_only',False)
            return original_load(*args,**kwargs)
        try:
            torch.load=trusted_load
            old_path=sample.load_model(str(checkpoint.parent),device,checkpoint.name)
        finally:
            torch.load=original_load
        with torch.inference_mode():old_path_logits=old_path(input_ids).logits
        sampler_error=float((old_path_logits-hf_logits).abs().max())
        assert sampler_error<1e-6,'New adapter differs from the historical sampling path'
        original_acts=[block.mlp.act for block in model.transformer.h]
        for block in model.transformer.h:block.mlp.act=torch.nn.GELU()
        with torch.inference_mode():exact_gelu_logits=model(input_ids).logits
        exact_gelu_error=float((native_logits-exact_gelu_logits).abs().max())
        for block,act in zip(model.transformer.h,original_acts):block.mlp.act=act
        assert exact_gelu_error<1e-3,'Native/HF difference not explained by known activation conversion'
        del old_path,old_path_logits,exact_gelu_logits
    else:
        frozen=json.loads((ROOT/'preflight_g2pt.json').read_text())
        sampler_error=frozen['wrapper_original_sampler_max_abs_logit_error_fp32']
        exact_gelu_error=frozen['native_HF_exact_gelu_diagnostic_error_fp32']
    native_names=set(state)
    added_biases=[(name,param) for name,param in model.named_parameters() if name not in native_names]
    assert all(name.endswith('.bias') and torch.count_nonzero(param).item()==0 for name,param in added_biases)
    hf_count=sum(x.numel() for x in model.parameters())
    del native,native_logits,hf_logits
    with torch.inference_mode(),ctx:
        logits=model(input_ids).logits
    assert torch.isfinite(logits).all()
    metadata={'passed':True,'parameters':native_count,'checkpoint':str(checkpoint),'model_args':obj['model_args'],
        'device_name':props.name,'device_uuid':str(props.uuid),'torch':torch.__version__,
        'transformers':transformers.__version__,'tokenizer_length':len(tokenizer),'bos':bos,'eos':eos,'pad':pad,
        'effective_generation_config':model.generation_config.to_dict(),
        'load_adapter':'Explicit weights_only=False; same original GPT state_dict and original to_hf/setup_device/generate_sequences/special-token helpers',
        'HF_runtime_parameters_including_added_zero_bias':hf_count,
        'HF_added_zero_bias_elements':sum(param.numel() for _,param in added_biases),
        'native_HF_max_abs_logit_error_fp32':conversion_error,
        'wrapper_original_sampler_max_abs_logit_error_fp32':sampler_error,
        'native_HF_exact_gelu_diagnostic_error_fp32':exact_gelu_error,
        'historical_conversion_scope':'Original HF sampler GELU approximation preserved; exact-GELU diagnostic not used for any sampling',
        'outcome_selection_used':False,'no_generator_training':True}
    if preflight:
        save(ROOT/'preflight_g2pt.json',metadata);print(json.dumps(metadata),flush=True);return
    assert metadata['parameters']==p['parameters']['G2PT']
    # setup_device initialized RNG before the original model constructors, as in
    # the historical script. Deterministic forward checks do not consume RNG.
    assert p['G2PT']['seed']==2026102910
    save(ROOT/'G2PT/runtime.json',metadata)
    type_mapping=decoder.load_type_mapping(BASE.parent/'AutoGraph/mapping.txt')
    output=[]
    for batch in range(p['attempts_per_method']//16):
        folder=ROOT/f'G2PT/batches/batch_{batch:03d}'
        assert not (folder/'STARTED.json').exists(),'No retry of started batch'
        save(folder/'STARTED.json',{'batch':batch,'seed':p['G2PT']['seed'],'sampling_state':'continued global stream'})
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        with torch.inference_mode(),ctx:
            sequences=sample.generate_sequences(model,tokenizer,16,16,device,prefix=None,temperature=1.,max_length=6144)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        assert len(sequences)==16
        (folder/'generated_sequences.txt').write_text('\n'.join(sequences)+'\n')
        receipt={'batch':batch,'sequences':16,'seconds':elapsed,'GPU_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'GPU_peak_reserved_bytes':torch.cuda.max_memory_reserved()}
        save(folder/'receipt.json',receipt)
        for j,sequence in enumerate(sequences):
            index=batch*16+j;dest=ROOT/f'G2PT/attempts/attempt_{index:04d}'
            graph,meta,types=decoder.decode_sequence(sequence,type_mapping)
            eligible=graph.number_of_edges()>=1
            labels=[int(types[node]) for node in sorted(graph.nodes())] if meta['node_type_complete'] else []
            typed=bool(eligible and labels and any(value<139 for value in labels))
            reason='' if typed else ('Decoded graph has fewer than1 edges' if not eligible else
                'Missing cell-type labels' if not labels else 'Empty cell inventory')
            result={'method':'G2PT','attempt':index,'seed':p['G2PT']['seed'],'batch':batch,'graph_parse_complete':eligible,
                'typed_complete':typed,'native_completeness':'Not encoded by this representation',
                'decode_metadata':meta,'no_repair':True,'no_retry':True,
                'reason':reason}
            save(dest/'graph.json',{'nodes':sorted(graph.nodes()),'edges':[list(e) for e in sorted(graph.edges())],
                'node_types':labels,'decode_metadata':meta})
            (dest/'sequence.txt').write_text(sequence+'\n');save(dest/'report.json',result);output.append(sequence)
        save(ROOT/'G2PT/STATUS.json',{'stage':'sampling','completed':len(output),'planned':p['attempts_per_method']})
        print(json.dumps({'method':'G2PT','completed':len(output),'planned':p['attempts_per_method'],'batch_seconds':elapsed}),flush=True)
    (ROOT/'G2PT/generated_sequences.txt').write_text('\n'.join(output)+'\n')
    save(ROOT/'G2PT/STATUS.json',{'stage':'complete','completed':len(output),'planned':p['attempts_per_method']})


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['preflight','run']);args=ap.parse_args()
    run(preflight=args.action=='preflight')
