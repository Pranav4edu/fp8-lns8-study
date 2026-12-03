"""Aggregate verified fixed-split seeds; SD is sample SD, not a confidence interval."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
inputs={42:ROOT/'results/imported_digits_2026-12-01/results/digits_seed42_lns8_001/metrics.csv'}
inputs.update({s:ROOT/f'results/imported_seeds43_44_2026-12-02/results/digits_seed{s}_lns8_001/metrics.csv' for s in (43,44)})
out=ROOT/'results/digits_three_seed_summary_2026-12-02'
out.mkdir(exist_ok=False)
rows=[]
for seed,path in inputs.items():
 with path.open() as f:
  values=list(csv.DictReader(f))
 baseline=float(next(r['accuracy'] for r in values if r['mode']=='fp32'))
 for r in values:rows.append({'seed':seed,'mode':r['mode'],'accuracy_percent':float(r['accuracy'])*100,'delta_vs_fp32_pp':(float(r['accuracy'])-baseline)*100,'normalized_logit_rmse':float(r['normalized_rmse'])})
summary=[]
for mode in dict.fromkeys(r['mode'] for r in rows):
 a=[r for r in rows if r['mode']==mode];acc=np.array([r['accuracy_percent'] for r in a]);delta=np.array([r['delta_vs_fp32_pp'] for r in a])
 summary.append({'mode':mode,'mean_accuracy_percent':float(acc.mean()),'sample_sd_pp':float(acc.std(ddof=1)),'mean_delta_vs_fp32_pp':float(delta.mean()),'sample_sd_delta_pp':float(delta.std(ddof=1)),'mean_normalized_logit_rmse':float(np.mean([r['normalized_logit_rmse'] for r in a]))})
for name,values in [('per_seed.csv',rows),('summary.csv',summary)]:
 with (out/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
(out/'provenance.json').write_text(json.dumps({'seeds':[42,43,44],'sd_ddof':1,'scope':'same 450 test images across seeds; training randomness only; not 1350 independent examples','training_caveat':'all three reached 400 iterations with convergence warnings','inputs':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs.values()},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
print(json.dumps(summary,indent=2))
