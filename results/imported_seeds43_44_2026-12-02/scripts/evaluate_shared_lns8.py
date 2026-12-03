"""Evaluate four LNS8 modes on an immutable shared digits package; no training."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from lns8_core import LNS8, forward
from train_shared_digits import reference_forward


def errors(actual, reference):
    actual,reference=np.asarray(actual,np.float64),np.asarray(reference,np.float64)
    delta=actual-reference
    rmse=float(np.sqrt(np.mean(delta**2)))
    norm=float(np.sqrt(np.mean(reference**2)))
    return {'rmse':rmse,'normalized_rmse':rmse/norm if norm else None,
            'max_absolute_error':float(np.max(np.abs(delta)))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.out.exists(): p.error('Output exists; use a new run directory')
    expected_names={'model.npz','data.npz','fp32_reference.npz','manifest.json'}
    hashes={}
    for line in (args.package/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        if name not in expected_names or name in hashes: raise ValueError('Unexpected checksum entry')
        actual=hashlib.sha256((args.package/name).read_bytes()).hexdigest()
        if actual!=digest: raise ValueError('Checksum mismatch: '+name)
        hashes[name]=actual
    if set(hashes)!=expected_names: raise ValueError('Missing checksum entries')
    with np.load(args.package/'model.npz',allow_pickle=False) as m:
        weights=[m['w0'],m['w1']]; biases=[m['b0'],m['b1']]; classes=m['classes']
    with np.load(args.package/'data.npz',allow_pickle=False) as d:
        x,y,indices=d['X_test'],d['y_test'],d['test_indices']
    with np.load(args.package/'fp32_reference.npz',allow_pickle=False) as r:
        ref,ref_predictions,hidden=r['logits'],r['predictions'],r['hidden_relu']
    if x.shape!=(450,64) or y.shape!=(450,) or indices.shape!=(450,): raise ValueError('Unexpected digits test shape')
    if [a.shape for a in weights+biases]!=[(64,32),(32,10),(32,),(10,)]: raise ValueError('Unexpected model shape')
    if any(a.dtype!=np.float32 or not np.all(np.isfinite(a)) for a in weights+biases+[x]): raise ValueError('Expected finite FP32 arrays')
    if not np.array_equal(classes,np.arange(10)): raise ValueError('Unexpected class mapping')
    reproduced,ref_layers=reference_forward(x,weights,biases)
    np.testing.assert_array_equal(reproduced,ref)
    np.testing.assert_array_equal(ref_layers[0],hidden)
    np.testing.assert_array_equal(classes[np.argmax(ref,axis=1)],ref_predictions)
    rows=[]; arrays={'test_indices':indices,'labels':y,'fp32_logits':ref,'fp32_predictions':ref_predictions}
    layer_metrics=[]
    rows.append(dict(mode='fp32',accuracy=float(np.mean(ref_predictions==y)),disagreement=0.,**errors(ref,ref)))
    for f in (4,8):
        for accumulation in ('fp32','lns8'):
            fmt=LNS8(f);mode=f'lns8_f{f}_{accumulation}acc'
            logits,layers=forward(x,weights,biases,fmt,accumulation,True)
            if not np.all(np.isfinite(logits)): raise ValueError('Nonfinite logits: '+mode)
            prediction=classes[np.argmax(logits,axis=1)]
            rows.append(dict(mode=mode,accuracy=float(np.mean(prediction==y)),
                disagreement=float(np.mean(prediction!=ref_predictions)),**errors(logits,ref)))
            arrays[mode+'_logits']=logits;arrays[mode+'_predictions']=prediction
            arrays[mode+'_example_rmse']=np.sqrt(np.mean((logits.astype(np.float64)-ref)**2,axis=1))
            for i,(a,b) in enumerate(zip(layers,ref_layers)):
                layer_metrics.append(dict(mode=mode,layer=i,stage='hidden_relu' if i==0 else 'logits',**errors(a,b)))
    args.out.mkdir(parents=True,exist_ok=False)
    for name,records in [('metrics.csv',rows),('layer_errors.csv',layer_metrics)]:
        with (args.out/name).open('w',newline='') as h:
            writer=csv.DictWriter(h,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    np.savez_compressed(args.out/'predictions_and_logits.npz',**arrays)
    sources=list((ROOT/'src/lns8_core').glob('*.py'))+[Path(__file__),ROOT/'scripts/train_shared_digits.py']
    meta=dict(package_path=str(args.package),package_hashes=hashes,reference_reproduced_exactly=True,
        host=platform.node(),platform=platform.platform(),python=sys.version,numpy=np.__version__,
        sample_count=len(y),formats=[LNS8(f).metadata() for f in (4,8)],
        source_sha256={str(s.relative_to(ROOT)):hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},
        command=sys.argv,training_performed=False,
        limitation='Single frozen model; no FP8 comparison, operator event counts, scaling, or performance measurement in this run')
    (args.out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    for r in rows:
        print('{}: accuracy={:.2%}, disagreement={:.2%}, normalized_logit_RMSE={:.6f}'.format(r['mode'],r['accuracy'],r['disagreement'],r['normalized_rmse']))
    print('Verified package checksums and exact FP32 reference. Saved:',args.out)

if __name__=='__main__': main()
