"""Count per-layer range events and require bitwise agreement with saved results."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from lns8_core import LNS8
from lns8_core.inference import linear
from lns8_core.diagnostics import RangeDiagnostics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', required=True, type=Path)
    p.add_argument('--baseline', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error('Output exists; use a new run directory')
    names = {'model.npz', 'data.npz', 'fp32_reference.npz', 'manifest.json'}
    hashes = {}
    for line in (args.package / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name not in names or name in hashes:
            raise ValueError('Unexpected checksum entry')
        hashes[name] = sha(args.package / name)
        if digest != hashes[name]:
            raise ValueError('Package checksum mismatch: ' + name)
    if set(hashes) != names:
        raise ValueError('Incomplete checksums')
    baseline_meta = json.loads((args.baseline / 'manifest.json').read_text())
    if baseline_meta['package_hashes'] != hashes:
        raise ValueError('Baseline belongs to a different package')
    with np.load(args.package / 'model.npz', allow_pickle=False) as m:
        weights = [m['w0'], m['w1']]; biases = [m['b0'], m['b1']]; classes = m['classes']
    with np.load(args.package / 'data.npz', allow_pickle=False) as d:
        x, indices, labels = d['X_test'], d['test_indices'], d['y_test']
    rows = []
    with np.load(args.baseline / 'predictions_and_logits.npz', allow_pickle=False) as reference:
        np.testing.assert_array_equal(indices, reference['test_indices'])
        np.testing.assert_array_equal(labels, reference['labels'])
        for f in (4, 8):
            for accumulation in ('fp32', 'lns8'):
                mode = f'lns8_f{f}_{accumulation}acc'
                a = x
                for layer, (w, b) in enumerate(zip(weights, biases)):
                    observer = RangeDiagnostics(LNS8(f), accumulation)
                    observer.dot_steps = w.shape[0]
                    a = linear(a, w, b, observer, accumulation)
                    if layer < len(weights) - 1:
                        a = np.maximum(a, np.float32(0))
                    rows.extend(dict(mode=mode, layer=layer, **row) for row in observer.rows)
                expected = reference[mode + '_logits']
                if a.dtype != expected.dtype or a.shape != expected.shape or a.tobytes() != expected.tobytes():
                    raise ValueError('Instrumentation changed logits: ' + mode)
                np.testing.assert_array_equal(classes[np.argmax(a, axis=1)], reference[mode + '_predictions'])
                print(mode + ': logits byte-identical; predictions identical')
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / 'range_events.csv').open('w', newline='') as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    sources = list((ROOT / 'src/lns8_core').glob('*.py')) + [Path(__file__)]
    meta = dict(package_hashes=hashes, baseline_hashes={n: sha(args.baseline/n) for n in ('manifest.json', 'predictions_and_logits.npz')},
                logits_byte_identical=True, predictions_identical=True, host=platform.node(),
                platform=platform.platform(), python=sys.version, numpy=np.__version__, command=sys.argv,
                source_sha256={str(s.relative_to(ROOT)): sha(s) for s in sources},
                definitions='Counts are events per layer. Operand counts count stored elements once. Products count every use. nonzero_to_zero excludes exact zeros/cancellation. above_maximum counts pre-round magnitude above maximum, not code clipping. Bias and bias_add only for LNS8 accumulation; mixed bias stays FP32. Accumulator sums assessed in float64 from decoded operands. No timing or hardware claims.')
    (args.out / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('Saved:', args.out)

if __name__ == '__main__':
    main()
