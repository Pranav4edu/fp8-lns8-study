"""Create a NEW shared digits checkpoint; not historical-result reproduction.

Standalone runner: numpy, scikit-learn and its dependencies only.
No test labels are used in training or hyperparameter selection.
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits, threadpool_info


def reference_forward(x, weights, biases):
    """Separate FP32 multiply/add, left-to-right; bias last; hidden ReLU."""
    a=np.asarray(x,dtype=np.float32)
    layers=[]
    for layer,(w,b) in enumerate(zip(weights,biases)):
        acc=np.zeros((a.shape[0],w.shape[1]),dtype=np.float32)
        for k in range(w.shape[0]):
            product=np.multiply(a[:,k,None],w[k,None,:],dtype=np.float32)
            acc=np.add(acc,product,dtype=np.float32)
        a=np.add(acc,b,dtype=np.float32)
        if layer<len(weights)-1:
            a=np.maximum(a,np.float32(0))
        layers.append(a.copy())
    return a,layers


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True,help='New directory; existing paths rejected')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--split-seed',type=int,default=20261123)
    parser.add_argument('--max-iter',type=int,default=400)
    args=parser.parse_args()
    if args.max_iter<1:parser.error('max-iter must be positive')
    if args.out.exists():parser.error('Output directory exists; choose a new version')
    data=load_digits()
    x=(data.data/16.0).astype(np.float32)
    y=data.target.astype(np.int64)
    train,test=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=args.split_seed)
    # Adam retains FP32 parameter arrays with FP32 inputs, unlike a blanket
    # assumption that every sklearn optimizer uses FP32. Record actual dtypes.
    config=dict(hidden_layer_sizes=(32,),activation='relu',solver='adam',alpha=.01,
                batch_size=128,learning_rate_init=.001,max_iter=args.max_iter,
                random_state=args.seed,shuffle=True,early_stopping=False,
                tol=1e-5,n_iter_no_change=30)
    model=MLPClassifier(**config)
    with threadpool_limits(limits=1):
        pools=threadpool_info()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit(x[train],y[train])
        weights=[w.copy() for w in model.coefs_]
        biases=[b.copy() for b in model.intercepts_]
        if any(v.dtype!=np.float32 for v in weights+biases):
            raise RuntimeError('Expected native FP32 parameters; refusing silent cast')
        if not all(np.all(np.isfinite(v)) for v in weights+biases):
            raise RuntimeError('Nonfinite trained parameters')
        logits,layers=reference_forward(x[test],weights,biases)
        classes=model.classes_.astype(np.int64)
        predictions=classes[np.argmax(logits,axis=1)]
        sklearn_predictions=model.predict(x[test])
    args.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.out/'model.npz',w0=weights[0],b0=biases[0],w1=weights[1],b1=biases[1],classes=classes)
    np.savez_compressed(args.out/'data.npz',X_train=x[train],y_train=y[train],X_test=x[test],y_test=y[test],train_indices=train,test_indices=test)
    np.savez_compressed(args.out/'fp32_reference.npz',logits=logits,predictions=predictions,hidden_relu=layers[0])
    metadata=dict(experiment='new-shared-digits-adam-v1',created_utc=datetime.now(timezone.utc).isoformat(),
        host=platform.node(),platform=platform.platform(),python=sys.version,
        packages={p:importlib.metadata.version(p) for p in ['numpy','scikit-learn','scipy','joblib','threadpoolctl']},
        thread_limit=1,threadpools=pools,training_config=config,split_seed=args.split_seed,
        dataset='sklearn.datasets.load_digits',preprocessing='divide raw pixels by 16, then cast float32; no fitted scaling',
        dataset_sha256=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest(),
        architecture=[64,32,10],hidden_activation='ReLU',output='logits; classes[argmax(logits)]',
        train_count=len(train),test_count=len(test),parameter_dtypes=[str(v.dtype) for v in weights+biases],
        training_precision_note='FP32 input and native FP32 parameters verified; no claim every optimizer intermediate is FP32',
        reference_policy='separate FP32 multiplication/addition; sequential input-index reduction; FP32 bias last; hidden ReLU',
        iterations=int(model.n_iter_),final_training_loss=float(model.loss_),loss_curve=[float(v) for v in model.loss_curve_],
        warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught],
        fp32_accuracy=float(np.mean(predictions==y[test])),
        reference_vs_sklearn_disagreement=float(np.mean(predictions!=sklearn_predictions)),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),command=sys.argv,
        historical_reproduction=False)
    (args.out/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    paths=[args.out/n for n in ('model.npz','data.npz','fp32_reference.npz','manifest.json')]
    (args.out/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in paths))
    # Reopen saved artifacts and require the exact saved reference to reproduce.
    with np.load(args.out/'model.npz',allow_pickle=False) as m, np.load(args.out/'data.npz',allow_pickle=False) as d:
        check,_=reference_forward(d['X_test'],[m['w0'],m['w1']],[m['b0'],m['b1']])
        np.testing.assert_array_equal(check,logits)
    print('Saved frozen package:',args.out)
    print('Training/test samples:',len(train),len(test))
    print('Parameter dtype: float32; iterations:',model.n_iter_)
    print('FP32 reference accuracy: {:.2%}'.format(metadata['fp32_accuracy']))
    print('Training warnings:',len(caught))
    for w in caught:print(w.category.__name__+': '+str(w.message))
    print('Saved checkpoint reload verified. Share this exact package; do not retrain per format.')

if __name__=='__main__':main()
