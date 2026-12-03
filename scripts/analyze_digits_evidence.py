"""Analyze saved evidence only; no retraining or test-driven model selection."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error('Choose a new output directory')
    for line in (a.package/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split()
        if name not in {'model.npz','data.npz','manifest.json','fp32_reference.npz'}:raise ValueError(name)
        assert hashlib.sha256((a.package/name).read_bytes()).hexdigest()==digest
    meta=json.loads((a.package/'manifest.json').read_text())
    z=np.load(a.evaluation/'predictions_and_logits.npz',allow_pickle=False)
    with np.load(a.package/'data.npz',allow_pickle=False) as d:
        np.testing.assert_array_equal(z['labels'],d['y_test'])
        np.testing.assert_array_equal(z['test_indices'],d['test_indices'])
    with np.load(a.package/'fp32_reference.npz',allow_pickle=False) as r:
        np.testing.assert_array_equal(z['fp32_logits'],r['logits'])
        np.testing.assert_array_equal(z['fp32_predictions'],r['predictions'])
    y=z['labels'];base=z['fp32_predictions'];correct=base==y
    sorted_logits=np.sort(z['fp32_logits'].astype(float),axis=1)
    margins=sorted_logits[:,-1]-sorted_logits[:,-2]
    rows=[];changed=[]
    for key in z.files:
        if not key.endswith('_predictions') or key=='fp32_predictions':continue
        mode=key.removesuffix('_predictions');pred=z[key];ok=pred==y;diff=pred!=base
        row=dict(mode=mode,samples=len(y),correct=int(ok.sum()),accuracy=float(ok.mean()),
                 accuracy_change_pp=float((ok.mean()-correct.mean())*100),
                 corrected_fp32_errors=int((~correct&ok).sum()),introduced_errors=int((correct&~ok).sum()),
                 different_wrong_prediction=int((~correct&~ok&diff).sum()),changed_predictions=int(diff.sum()),
                 median_fp32_margin_changed=float(np.median(margins[diff])) if diff.any() else None,
                 median_fp32_margin_unchanged=float(np.median(margins[~diff])) if (~diff).any() else None)
        assert row['corrected_fp32_errors']+row['introduced_errors']+row['different_wrong_prediction']==row['changed_predictions']
        rows.append(row)
        for i in np.flatnonzero(diff):
            changed.append(dict(mode=mode,test_position=int(i),dataset_index=int(z['test_indices'][i]),label=int(y[i]),fp32_prediction=int(base[i]),lns8_prediction=int(pred[i]),fp32_margin=float(margins[i])))
    losses=np.array(meta['loss_curve'],float)
    summary={'source_package_manifest_sha256':hashlib.sha256((a.package/'manifest.json').read_bytes()).hexdigest(),
             'source_predictions_sha256':hashlib.sha256((a.evaluation/'predictions_and_logits.npz').read_bytes()).hexdigest(),
             'analysis_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'numpy':np.__version__,'command':__import__('sys').argv,
             'training':{'iterations':len(losses),'initial_loss':float(losses[0]),'final_loss':float(losses[-1]),'loss_at_370':float(losses[369]),'last30_net_decrease':float(losses[-31]-losses[-1]),'warnings':meta['warnings']},
             'fp32_correct':int(correct.sum()),'prediction_comparison':rows}
    a.out.mkdir(parents=True)
    (a.out/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
    for name,records in [('paired_predictions.csv',rows),('changed_examples.csv',changed),('training_loss.csv',[{'iteration':i+1,'loss':float(v)} for i,v in enumerate(losses)])]:
        with (a.out/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
