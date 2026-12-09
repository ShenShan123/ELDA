"""Report every follow-up group at the original common 50% mixture; no fitting."""
import numpy as np
import torch
import sequential_wirelength_followup as f
from train_downstream import Predictor,tensors_from_rows,predict
from audit_frozen import read,write,write_csv

def main():
 torch.set_num_threads(2)
 write(f.OUT/'fixed50_diagnostic_protocol.json',{'scope':'Secondary after validation-selected outcomes observed. Every group evaluated at fixed original50% mixture, no per-group ratio selection or new training. All groups and both cohorts reported.'})
 cells,pins,_,_,oldtest,_=f.data('internal_hpwl_um');fresh,_,_=tensors_from_rows([{**r,'max_arrival_ns':r['internal_hpwl_um']} for r in f.load_jsonl(f.OUT/'additional_cohort/dataset.jsonl')],f.load_specs());config=read(f.OUT/'frozen_protocol.json')['predictor'];records=[]
 for g in f.GROUPS:
  count=0 if g=='real_only' else 8;scores={'original':[],'fresh':[]}
  for seed in f.old.SEEDS:
   obj=torch.load(f.OUT/'training/internal_hpwl_um'/f'R64_{g}_aug{count}_seed{seed}.pt',map_location='cpu',weights_only=False);model=Predictor(len(cells),len(pins),config['hidden'],config['layers']);model.load_state_dict(obj['model'])
   for split,items in [('original',oldtest),('fresh',fresh)]:
    y=np.asarray([r['y'] for r in items]);p=predict(model,items,obj['scalers'],obj['ymean'],obj['ystd']);scores[split].append(float(np.abs(p-y).mean()))
  records.extend({'group':g,'cohort':split,'count':count,'MAE_mean':float(np.mean(vals)),'MAE_seed_SD':float(np.std(vals,ddof=1))} for split,vals in scores.items())
 write_csv(f.OUT/'fixed50_diagnostic.csv',records);print(records)
if __name__=='__main__':main()
