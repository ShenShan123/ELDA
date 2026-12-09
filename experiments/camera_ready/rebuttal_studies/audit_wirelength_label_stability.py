"""Measure placement-label sensitivity to topology-preserving identifier changes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, random, re, subprocess
import sequential_downstream as seq
from audit_frozen import write, sha

OUT = seq.HERE/'run_20261103_sequential_wirelength_followup/label_stability'
IDS = ['real_train_0032','real_train_0644','real_test_0133']

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 specs=seq.load_specs();rows={r['id']:r for r in seq.load_jsonl(seq.OUT/'dataset.jsonl')}
 write(OUT/'frozen_protocol.json',{'cases':IDS,'seeds':list(range(6)),'perturbation':'seed0 unchanged; seeds1..5 consistently rename every signal and cell instance, preserving all connectivity, cell types and IO roles. Keep source statement and port declaration order.','comparison':'Report all labels and range; do not choose a favorable label. Placement flow unchanged; no timing stage.'})
 def run(job):
  rid,seed=job;r=rows[rid];text=Path(r['netlist']).read_text();first=text[:text.index('endmodule')+len('endmodule')]
  _,_,ins,outs,cells=seq.parse_module(first,specs)
  if seed:
   rng=random.Random(seed);names=sorted({n for _,_,cs in cells for n in cs.values() if re.fullmatch(r'\w+',n)})
   order=list(range(len(names)));rng.shuffle(order);rename={n:f'audit_net_{i}' for n,i in zip(names,order)}
   order=list(range(len(cells)));rng.shuffle(order);rename.update({inst:f'audit_cell_{i}' for (_,inst,_),i in zip(cells,order)})
   text=re.sub(r'\b\w+\b',lambda m:rename.get(m[0],m[0]),text)
  _,_,newins,newouts,newcells=seq.parse_module(text[:text.index('endmodule')+len('endmodule')],specs)
  assert seq.graph_features(newins,newouts,newcells,specs)==r['graph']
  folder=OUT/rid/str(seed);folder.mkdir(parents=True,exist_ok=True);net=folder/'design.v';net.write_text(text)
  tcl=seq.pd.PLACE_TCL.format(platform=seq.pd.PLATFORM,netlist=net.resolve()).split('source '+str(seq.pd.PLATFORM)+'/setRC.tcl')[0]+'exit\n';(folder/'label.tcl').write_text(tcl)
  proc=subprocess.run([seq.pd.OPENROAD,'-no_init','-threads','1','-exit',str((folder/'label.tcl').resolve())],capture_output=True,text=True,timeout=60);log=proc.stdout+proc.stderr;(folder/'label.log').write_text(log)
  assert proc.returncode==0 and '[ERROR' not in log
  val=float(re.search(r'^ELDA_INTERNAL_HPWL_UM (\S+)$',log,re.M)[1]);return {'id':rid,'seed':seed,'hpwl_um':val,'unchanged_predictor_graph':True,'netlist_sha256':sha(net)}
 with ThreadPoolExecutor(max_workers=6) as pool:records=list(pool.map(run,[(rid,s) for rid in IDS for s in range(6)]))
 summary=[]
 for rid in IDS:
  vals=[r['hpwl_um'] for r in records if r['id']==rid];assert vals[0]==rows[rid]['internal_hpwl_um']
  summary.append({'id':rid,'values_um':vals,'min_um':min(vals),'max_um':max(vals),'range_percent_of_original':100*(max(vals)-min(vals))/vals[0]})
 write(OUT/'RESULT.json',{'records':records,'summary':summary,'scope':'Identifier changes preserve connectivity and predictor graph. Variation is heuristic placement-label variability, not changed logical circuits; three chosen cases are not a population estimate.'});print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
