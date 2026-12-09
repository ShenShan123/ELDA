#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, csv
from pathlib import Path

SPECIAL = {'<mask>', '<icl>', '<sep>', 'structure_0', '<gsum>', '<edge_in>', '<edge_out>', '<edge_bi>', '<edge_jump>', '<eos>', '<bos>', '<new>'}

def load_vocab(path: Path):
    id_to_token = {0: '<pad>'}
    with path.open() as f:
        for line in f:
            parts = line.rstrip('\n').split(' ')
            if len(parts) >= 2:
                token = ' '.join(parts[:-1])
                try:
                    idx = int(parts[-1])
                except ValueError:
                    continue
                id_to_token[idx] = token
    return id_to_token

def decode_record(record, id_to_token):
    pred = record.get('predicted_tokens') or []
    node_tokens = []
    invalid = 0
    for row in pred:
        if not row:
            continue
        tok = id_to_token.get(int(row[0]), '<unk>')
        if tok in ('<pad>', '<eos>'):
            continue
        if tok.isdigit():
            node_tokens.append(int(tok))
        elif tok in SPECIAL:
            continue
        else:
            invalid += 1
    edges = []
    for a, b in zip(node_tokens[:-1], node_tokens[1:]):
        if a == b:
            continue
        edges.append([a, b])
    # Preserve only explicitly decoded edges; deduplicate for graph schema output.
    seen = set()
    dedup_edges = []
    for a, b in edges:
        key = (a, b)
        if key not in seen:
            seen.add(key)
            dedup_edges.append([a, b])
    nodes = sorted(set(node_tokens))
    ok = bool(nodes) and bool(dedup_edges) and invalid == 0
    return {
        'nodes': nodes,
        'edges': dedup_edges,
        'node_count': len(nodes),
        'edge_count': len(dedup_edges),
        'decode_success': ok,
        'decode_failure_reason': None if ok else ('no_decodable_edges_or_nodes' if not nodes or not dedup_edges else 'unknown_structure_tokens'),
        'invalid_structure_token_count': invalid,
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--predictions', default='/path/to/eda_synthesis_baselines/results/graphgpt/phase8_2_candidate_export/raw_outputs/tiny_predictions.jsonl')
    ap.add_argument('--vocab', default='/path/to/eda_synthesis_baselines/results/graphgpt/phase8_official_recovery/prepared_inputs/tiny/gc_full/vocab512')
    ap.add_argument('--out-dir', default='/path/to/eda_synthesis_baselines/results/graphgpt/phase8_2_candidate_export/reconstructed_graphs/tiny')
    ap.add_argument('--metrics-json', default='/path/to/eda_synthesis_baselines/results/graphgpt/phase8_2_candidate_export/candidate_metrics_tiny_reconstruction.json')
    ap.add_argument('--decode-report', default='/path/to/eda_synthesis_baselines/results/graphgpt/phase8_2_candidate_export/graph_decode_report_tiny_reconstruction.json')
    ap.add_argument('--eval-csv', default='/path/to/eda_synthesis_baselines/results/graphgpt/phase8_2_candidate_export/eval_inputs/tiny_reconstruction_eval_records.csv')
    args=ap.parse_args()
    pred_path=Path(args.predictions)
    out_dir=Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.eval_csv).parent.mkdir(parents=True, exist_ok=True)
    if not pred_path.exists():
        report={'status':'blocked','reason':'token_level_predictions_missing','predictions_path':str(pred_path),'decoded_reconstructed_graph_count':0,'reconstruction_sample_count':0,'source_is_conditioned':True,'unconditional_generation':False}
        Path(args.metrics_json).write_text(json.dumps(report,indent=2)+'\n')
        Path(args.decode_report).write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2)); return
    id_to_token=load_vocab(Path(args.vocab))
    records=[]; decoded=[]; failures={}
    with pred_path.open() as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    with open(args.eval_csv,'w',newline='') as cf:
        writer=csv.DictWriter(cf,fieldnames=['method_name','sample_id','graph_path','source_split','epoch','mask_ratio','source_is_conditioned','unconditional_generation'])
        writer.writeheader()
        for rec in records:
            dec=decode_record(rec,id_to_token)
            sample_id=int(rec.get('sample_id',len(decoded)))
            graph={
                'method_name':'official_graphgpt_masked_reconstruction',
                'sample_id':sample_id,
                'epoch':rec.get('epoch'),
                'mask_ratio':rec.get('mask_ratio'),
                'nodes':dec['nodes'],
                'edges':dec['edges'],
                'node_count':dec['node_count'],
                'edge_count':dec['edge_count'],
                'decode_success':dec['decode_success'],
                'decode_failure_reason':dec['decode_failure_reason'],
                'source_is_conditioned':True,
                'unconditional_generation':False,
                'verilog_export_available':False,
                'strict_yosys_available':False,
                'controlled_assembly_available':False,
                'prediction_accuracy':rec.get('prediction_accuracy'),
            }
            path=out_dir/f'tiny_reconstruction_{sample_id:05d}.json'
            path.write_text(json.dumps(graph,indent=2)+'\n')
            if graph['decode_success']:
                decoded.append(graph)
            else:
                failures[graph['decode_failure_reason']]=failures.get(graph['decode_failure_reason'],0)+1
            writer.writerow({'method_name':'official_graphgpt_masked_reconstruction','sample_id':sample_id,'graph_path':str(path),'source_split':rec.get('source_split'),'epoch':rec.get('epoch'),'mask_ratio':json.dumps(rec.get('mask_ratio')),'source_is_conditioned':True,'unconditional_generation':False})
    total=len(records)
    metrics={'reconstruction_sample_count':total,'decoded_reconstructed_graph_count':len(decoded),'decode_success_rate':(len(decoded)/total if total else 0.0),'graph_schema_valid_rate':(len(decoded)/total if total else 0.0),'mean_generation_acc':sum((r.get('prediction_accuracy') or 0.0) for r in records)/total if total else None,'mask_ratio_bins':sorted({tuple(r.get('mask_ratio') or []) for r in records}), 'source_is_conditioned':True,'unconditional_generation':False,'failure_reason_distribution':failures}
    Path(args.metrics_json).write_text(json.dumps(metrics,indent=2)+'\n')
    Path(args.decode_report).write_text(json.dumps({'metrics':metrics,'prediction_path':str(pred_path),'vocab':str(args.vocab)},indent=2)+'\n')
    print(json.dumps(metrics,indent=2))
if __name__=='__main__':
    main()
