"""Standalone research plots, preserving the two distinct target definitions."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sequential_wirelength_followup as f

ROOT=f.OUT;STABLE=f.HERE/'run_20261103_sequential_wirelength_mean4'

def table(p):return {r['group']:r for r in csv.DictReader(p.open())}
def main():
 rows={r['id']:r for r in f.load_jsonl(ROOT/'dataset.jsonl')};pools=f.read(ROOT/'pool_ids.json');test=f.read(ROOT/'cohort.json')['test_ids']
 fig,ax=plt.subplots(figsize=(7,4.2))
 for label,ids,color,style in [('Real test (250)',test,'#555555','-'),('ELDA, old filter (322)',pools['elda_pi'],'#4c78a8','--'),('ELDA, all sequential (833)',pools['elda_all'],'#165ba6','-'),('Frequency, all sequential (794)',pools['frequency_all'],'#d77d21','-')]:
  x=np.sort([rows[rid]['internal_hpwl_um'] for rid in ids]);ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',label=label,color=color,linestyle=style)
 ax.set(xlabel='Single-placement internal HPWL (um)',ylabel='Empirical cumulative fraction',xlim=(0,1200),ylim=(0,1.01));ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(ROOT/'coverage_cdf.pdf');fig.savefig(ROOT/'coverage_cdf.png',dpi=180);plt.close(fig)
 if not (STABLE/'summary.csv').exists():return
 conditions=[('Real only','real_only','#777777'),('+Frequency','frequency_all','#d77d21'),('+ELDA','elda_all','#165ba6'),('+256 real','extra_real','#37956b')]
 fig,axes=plt.subplots(2,2,figsize=(10,7))
 for i,(root,target) in enumerate([(ROOT,'Single-placement target'),(STABLE,'Mean-of-four placement target')]):
  for j,(path,cohort) in enumerate([(root/'summary.csv','Original 250 partitions'),(root/'additional_cohort/summary.csv','Fresh 192 partitions')]):
   t=table(path);ax=axes[i,j];vals=[float(t[g]['MAE_mean']) for _,g,_ in conditions];sd=[float(t[g]['MAE_seed_SD']) for _,g,_ in conditions];ax.bar(range(4),vals,yerr=sd,capsize=3,color=[c for _,_,c in conditions]);ax.set_xticks(range(4),[n for n,_,_ in conditions],fontsize=8);ax.set_ylabel('Prediction MAE (um)');ax.set_title(target+'\n'+cohort,fontsize=10);ax.set_ylim(0,max(vals)*1.28);ax.grid(axis='y',alpha=.2)
   for k,v in enumerate(vals):ax.text(k,v+sd[k]+.5,f'{v:.2f}',ha='center',fontsize=8)
 fig.text(.5,.012,'Bars: mean over 3 training seeds; error bars: seed SD. Each method uses validation-selected mixing.\nTarget definitions differ between rows; compare methods within each panel. All controls retained in CSV.',ha='center',fontsize=8);fig.tight_layout(rect=(0,.06,1,1));fig.savefig(ROOT/'prediction_comparison.pdf');fig.savefig(ROOT/'prediction_comparison.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
