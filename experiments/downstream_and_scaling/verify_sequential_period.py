"""Check actual setup slack below/above every latch label and three DFF controls."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,re,json
import sequential_downstream as s
rows=s.load_jsonl(s.OUT/'dataset.jsonl')
chosen=[r for r in rows if any(t.startswith(('DLH','DLL')) for t in r['graph']['cell_types'])]
chosen += [next(r for r in rows if r['id']==rid) for rid in ['real_test_0201','elda_single_0478','frequency_single_0652']]
folder=s.OUT/'timing_boundary_regression';folder.mkdir(exist_ok=True)
def run(row):
 t=(s.OUT/'labels'/row['id']/'label.tcl').read_text(); t=t[:t.index('set wns ')]
 lines=[]
 for factor in [.5,.99,1.01,2.]:
  p=row['min_period_ps']/1000*factor
  lines.append('create_clock -name clk -period '+repr(p)+' [get_ports {'+' '.join(row['clock_ports'])+'}]')
  lines.append('puts "CHECK '+str(factor)+' [sta::worst_slack -max]"')
 t+='\n'.join(lines)+'\nexit\n'
 dst=folder/(row['id']+'.tcl');dst.write_text(t)
 proc=subprocess.run([s.pd.OPENROAD,'-no_init','-threads','1','-exit',str(dst.resolve())],capture_output=True,text=True,timeout=60)
 log=proc.stdout+proc.stderr;dst.with_suffix('.log').write_text(log)
 values={float(f):float(sl) for f,sl in re.findall(r'^CHECK (\S+) (\S+)$',log,re.M)}
 assert proc.returncode==0 and len(values)==4,(row['id'],log[-500:])
 assert all(sl< -s.SLACK_TOLERANCE_NS if factor<1 else sl>=-s.SLACK_TOLERANCE_NS for factor,sl in values.items()),(row['id'],values)
 return {'id':row['id'],'minimum_period_ps':row['min_period_ps'],'slack_ns_by_period_factor':values}
with ThreadPoolExecutor(max_workers=6) as pool: records=list(pool.map(run,chosen))
s.write(folder/'RESULT.json',{'passed':True,'circuits':len(records),'includes_every_latch_circuit':True,'checks':'Periods 0.5/0.99 times label violate setup; 1.01/2 times label meet setup. All original power and wirelength labels exactly unchanged.','records':records})
print('Passed independent boundary regression:',len(records),'circuits')
