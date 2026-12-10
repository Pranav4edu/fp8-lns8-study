"""Evaluate two FP8 E4M3 modes on an immutable shared digits package; no training.

Mirrors scripts/evaluate_shared_lns8.py: same package checks, same exact FP32
reference reproduction, same metrics.csv / layer_errors.csv schema, plus a
range_events.csv with FP8 saturation and underflow counts per layer.
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
from fp8_core import FP8E4M3, forward
from train_shared_digits import reference_forward
from evaluate_shared_lns8 import errors

MODES = {'fp8_e4m3_fp32acc': 'fp32', 'fp8_e4m3_fp8acc': 'fp8'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists(): p.error('Output exists; use a new run directory')
    expected_names = {'model.npz', 'data.npz', 'fp32_reference.npz', 'manifest.json'}
    hashes = {}
    for line in (args.package/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name not in expected_names or name in hashes: raise ValueError('Unexpected checksum entry')
        actual = hashlib.sha256((args.package/name).read_bytes()).hexdigest()
        if actual != digest: raise ValueError('Checksum mismatch: '+name)
        hashes[name] = actual
    if set(hashes) != expected_names: raise ValueError('Missing checksum entries')
    with np.load(args.package/'model.npz', allow_pickle=False) as m:
        weights = [m['w0'], m['w1']]; biases = [m['b0'], m['b1']]; classes = m['classes']
    with np.load(args.package/'data.npz', allow_pickle=False) as d:
        x, y, indices = d['X_test'], d['y_test'], d['test_indices']
    with np.load(args.package/'fp32_reference.npz', allow_pickle=False) as r:
        ref, ref_predictions, hidden = r['logits'], r['predictions'], r['hidden_relu']
    if x.shape != (450, 64) or y.shape != (450,) or indices.shape != (450,): raise ValueError('Unexpected digits test shape')
    if [a.shape for a in weights+biases] != [(64, 32), (32, 10), (32,), (10,)]: raise ValueError('Unexpected model shape')
    if any(a.dtype != np.float32 or not np.all(np.isfinite(a)) for a in weights+biases+[x]): raise ValueError('Expected finite FP32 arrays')
    if not np.array_equal(classes, np.arange(10)): raise ValueError('Unexpected class mapping')
    reproduced, ref_layers = reference_forward(x, weights, biases)
    np.testing.assert_array_equal(reproduced, ref)
    np.testing.assert_array_equal(ref_layers[0], hidden)
    np.testing.assert_array_equal(classes[np.argmax(ref, axis=1)], ref_predictions)

    fmt = FP8E4M3()
    rows = [dict(mode='fp32', accuracy=float(np.mean(ref_predictions == y)), disagreement=0., **errors(ref, ref))]
    arrays = {'test_indices': indices, 'labels': y, 'fp32_logits': ref, 'fp32_predictions': ref_predictions}
    layer_metrics, range_events = [], []
    for mode, accumulation in MODES.items():
        counters = []
        logits, layers = forward(x, weights, biases, fmt, accumulation, True, counters)
        if not np.all(np.isfinite(logits)): raise ValueError('Nonfinite logits: '+mode)
        prediction = classes[np.argmax(logits, axis=1)]
        rows.append(dict(mode=mode, accuracy=float(np.mean(prediction == y)),
                         disagreement=float(np.mean(prediction != ref_predictions)), **errors(logits, ref)))
        arrays[mode+'_logits'] = logits; arrays[mode+'_predictions'] = prediction
        arrays[mode+'_example_rmse'] = np.sqrt(np.mean((logits.astype(np.float64)-ref)**2, axis=1))
        for i, (a, b) in enumerate(zip(layers, ref_layers)):
            stage = 'hidden_relu' if i == 0 else 'logits'
            layer_metrics.append(dict(mode=mode, layer=i, stage=stage, **errors(a, b)))
            range_events.append(dict(mode=mode, layer=i, stage=stage, **counters[i]))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, records in [('metrics.csv', rows), ('layer_errors.csv', layer_metrics), ('range_events.csv', range_events)]:
        with (args.out/name).open('w', newline='') as h:
            writer = csv.DictWriter(h, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    np.savez_compressed(args.out/'predictions_and_logits.npz', **arrays)
    sources = list((ROOT/'src/fp8_core').glob('*.py'))+[Path(__file__), ROOT/'scripts/train_shared_digits.py']
    git_head = (ROOT/'.git/HEAD')
    meta = dict(package_path=str(args.package), package_hashes=hashes, reference_reproduced_exactly=True,
                host=platform.node(), platform=platform.platform(), python=sys.version, numpy=np.__version__,
                sample_count=len(y), format=fmt.metadata(), modes=MODES,
                source_sha256={str(s.relative_to(ROOT)): hashlib.sha256(s.read_bytes()).hexdigest() for s in sorted(sources)},
                command=sys.argv, training_performed=False,
                limitation='Single frozen model; FP8 products rounded to 8 bits before accumulation; no scaling; no performance measurement')
    (args.out/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    for r in rows:
        print('{}: accuracy={:.2%}, disagreement={:.2%}, normalized_logit_RMSE={:.6f}'.format(
            r['mode'], r['accuracy'], r['disagreement'], r['normalized_rmse']))
    for e in range_events:
        print('{} layer {}: product saturations={}, product underflows={}, accumulator saturations={}'.format(
            e['mode'], e['layer'], e['product_saturations'], e['product_underflows'], e['accumulator_saturations']))
    print('Verified package checksums and exact FP32 reference. Saved:', args.out)


if __name__ == '__main__': main()
