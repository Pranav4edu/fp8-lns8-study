"""One frozen MLP, three inference arithmetic paths on sklearn's 8x8 digits.

All results are software emulation.  Trained FP32 weights are identical for all
paths. FP8 (E4M3FN) and experimental LNS8 both quantize weights/activations.
The main paths use FP32 accumulation; an additional fully quantized LNS8
accumulation path is diagnostic. See fp8_lns8_sanity.py for LNS8 encoding.
"""
import warnings
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from fp8_lns8_sanity import e4m3_quant, lns_encode, lns_decode, lns_mul, lns_add, ZERO


def fp8_linear(A, W, bias):
    A8 = e4m3_quant(A)
    W8 = e4m3_quant(W)
    # Exact product of small significands in float32, sum into fp32.
    return (A8 @ W8).astype(np.float32) + bias


def lns_linear(A, W, bias, full_lns_accum=False):
    A8 = lns_encode(A)
    W8 = lns_encode(W)
    n, k = A8.shape
    k2, out = W8.shape
    assert k == k2
    if full_lns_accum:
        acc = np.full((n, out), ZERO, dtype=np.uint8)
        for i in range(k):
            products = lns_mul(A8[:, i, None], W8[i, None, :])
            acc = lns_add(acc, products)
        acc = lns_add(acc, lns_encode(bias)[None, :])
        return lns_decode(acc)
    else:
        acc = np.zeros((n, out), np.float32)
        for i in range(k):
            prod = lns_decode(lns_mul(A8[:, i, None], W8[i, None, :]))
            acc += prod
        return acc + bias


def forward(X, weights, biases, mode):
    A = X.copy().astype(np.float32)
    for i, (W, b) in enumerate(zip(weights, biases)):
        if mode == 'fp32':
            A = A @ W + b
        elif mode == 'fp8-fp32acc':
            A = fp8_linear(A, W, b)
        elif mode == 'lns8-fp32acc':
            A = lns_linear(A, W, b)
        elif mode == 'lns8-lns8acc':
            A = lns_linear(A, W, b, full_lns_accum=True)
        else:
            raise ValueError(mode)
        if i != len(weights) - 1:
            A = np.maximum(A, 0)
    return A


def main():
    data = load_digits()
    X = (data.data / 16.0).astype(np.float32)
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=20261123)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        model = MLPClassifier(hidden_layer_sizes=(32,), activation='relu', solver='lbfgs', alpha=.01, max_iter=200, random_state=42)
        model.fit(X_train, y_train)
    weights = [w.astype(np.float32) for w in model.coefs_]
    biases = [b.astype(np.float32) for b in model.intercepts_]
    ref_logits = forward(X_test, weights, biases, 'fp32')
    ref_preds = np.argmax(ref_logits, axis=1)
    print(f'Frozen classifier: 64 -> 32(ReLU) -> 10; train={len(X_train)}, test={len(X_test)}; fixed seed')
    print('LNS8: 1 sign + 7-bit quarter-log2 code, code 127 reserved for zero')
    print('Bias: FP32 for the mixed-accumulator paths; quantized in full-LNS8 path')
    for mode in ('fp32','fp8-fp32acc','lns8-fp32acc','lns8-lns8acc'):
        logits = ref_logits if mode=='fp32' else forward(X_test, weights, biases, mode)
        pred = np.argmax(logits, axis=1)
        acc = np.mean(pred == y_test) * 100
        disagree = np.mean(pred != ref_preds) * 100
        norm_rmse = np.sqrt(np.mean((logits - ref_logits)**2)) / np.sqrt(np.mean(ref_logits**2))
        print(f'{mode:18}  test_accuracy={acc:6.2f}%  disagreement_vs_fp32={disagree:6.2f}%  normalized_logit_rmse={norm_rmse:.4f}')

if __name__=='__main__':
    main()
