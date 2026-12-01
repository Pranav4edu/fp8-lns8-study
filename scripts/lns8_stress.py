"""Deterministic F=4/F=8 numerical stress study, not a timing benchmark."""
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
from lns8_core import LNS8


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=20261128)
    p.add_argument('--vectors',type=int,default=512)
    p.add_argument('--length',type=int,default=64)
    args=p.parse_args()
    if args.vectors<1 or args.length<2 or args.length%2:
        p.error('vectors must be positive and length must be positive, even, and at least 2')
    args.out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(args.seed)
    shape=(args.vectors,args.length)
    cases={}
    cases['signed_near_zero']=(rng.normal(0,.1,shape),rng.normal(0,.1,shape))
    cases['relu_signed']=(np.maximum(rng.normal(0,.15,shape),0),rng.normal(0,.12,shape))
    sparse=rng.normal(0,.1,shape); sparse[rng.random(shape)<.7]=0
    cases['sparse_70_percent']=(sparse,rng.normal(0,.1,shape))
    cases['tiny']=(rng.normal(0,.01,shape),rng.normal(0,.01,shape))
    half=rng.normal(0,.1,(args.vectors,args.length//2))
    w=rng.normal(0,.1,half.shape)
    # Group positive/negative pairs in opposite halves to expose accumulated error.
    cases['exact_cancellation']=(np.concatenate([half,-half],axis=1),np.concatenate([w,w],axis=1))
    rows=[]
    arrays={}
    for label,(a,b) in cases.items():
        a,b=a.astype(np.float32),b.astype(np.float32)
        arrays[label+'_a']=a; arrays[label+'_b']=b
        reference=np.sum(a.astype(np.float64)*b.astype(np.float64),axis=1)
        if label=='exact_cancellation': reference=np.zeros(args.vectors,np.float64)
        arrays[label+'_reference']=reference
        for f in (4,8):
            fmt=LNS8(f)
            ac,bc=fmt.encode(a),fmt.encode(b)
            products=fmt.multiply(ac,bc)
            mixed=np.zeros(args.vectors,np.float32)
            full=np.full(args.vectors,127,np.uint8)
            for j in range(args.length):
                mixed=np.add(mixed,fmt.decode(products[:,j],np.float32),dtype=np.float32)
                full=fmt.add(full,products[:,j])
            operand_zero=int(np.count_nonzero((a!=0)&((ac&127)==127))+np.count_nonzero((b!=0)&((bc&127)==127)))
            operand_sat=int(np.count_nonzero(np.abs(a)>fmt.maximum)+np.count_nonzero(np.abs(b)>fmt.maximum))
            qa,qb=(ac&127).astype(np.int16),(bc&127).astype(np.int16)
            nonzero=(qa!=127)&(qb!=127)
            product_under=int(np.count_nonzero(nonzero&((qa+qb-64)<-f)))
            product_over=int(np.count_nonzero(nonzero&((qa+qb-64)>126)))
            for mode,value in [('fp32',mixed.astype(np.float64)),('lns8',fmt.decode(full))]:
                error=value-reference
                rmse=float(np.sqrt(np.mean(error**2)))
                norm=float(np.sqrt(np.mean(reference**2)))
                rows.append(dict(distribution=label,f=f,accumulation=mode,vector_count=args.vectors,length=args.length,
                    rmse=rmse,normalized_rmse=rmse/norm if norm else '',max_absolute_error=float(np.max(np.abs(error))),
                    p95_absolute_error=float(np.percentile(np.abs(error),95)),operand_count=2*a.size,
                    operand_nonzero_to_zero=operand_zero,operand_above_maximum=operand_sat,product_count=a.size,
                    product_underflow_given_nonzero_operands=product_under,product_saturation_given_nonzero_operands=product_over))
                arrays[f'{label}_f{f}_{mode}']=value
    with (args.out/'metrics.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(args.out/'workloads_and_outputs.npz',**arrays)
    paths=list((ROOT/'src/lns8_core').glob('*.py'))+[Path(__file__)]
    meta={'purpose':'local numerical stress study; no model accuracy or timing claim',
          'platform':platform.platform(),'machine':platform.machine(),'python':sys.version,'numpy':np.__version__,
          'seed':args.seed,'vectors':args.vectors,'length':args.length,'command':sys.argv,
          'formats':[LNS8(f).metadata() for f in (4,8)],'reference':'FP64 dot product; exact cancellation reference fixed analytically to zero',
          'metric_note':'normalized RMSE omitted for zero reference; counters exclude accumulation events and are duplicated across accumulator modes',
          'source_sha256':{str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}}
    (args.out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Saved',len(rows),'metric rows to',args.out)

if __name__=='__main__': main()
