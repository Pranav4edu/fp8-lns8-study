"""Frozen-weight linear/ReLU inference in FP8 E4M3; mirrors lns8_core.inference."""
import numpy as np


def linear(inputs, weights, bias, fmt, accumulation='fp32', counters=None):
    """A[N,K] @ W[K,M] + b[M], left-to-right, FP8 products.

    fp32: decode each FP8 product to float32, separate float32 additions, FP32 bias.
    fp8:  every addition goes through the FP8 adder, then the FP8-encoded bias is
          added; the result is decoded to FP32.
    Both paths encode input operands and weights to FP8 and round each product
    to FP8 before accumulation (matching the 8-bit-product LNS8 policy).
    counters, if given, is a dict that receives range-event counts.
    """
    if accumulation not in ('fp32', 'fp8'):
        raise ValueError('accumulation must be fp32 or fp8')
    a, w, b = (np.asarray(x) for x in (inputs, weights, bias))
    if a.ndim != 2 or w.ndim != 2 or b.shape != (w.shape[1],) or a.shape[1] != w.shape[0]:
        raise ValueError('Expected inputs[N,K], weights[K,M], bias[M]')
    ac, wc, bc = fmt.encode(a), fmt.encode(w), fmt.encode(b)
    events = dict(operand_saturations=int(np.sum(np.abs(np.concatenate(
                      [a.ravel(), w.ravel(), b.ravel()]).astype(np.float64)) > fmt.MAX)),
                  product_saturations=0, product_underflows=0, accumulator_saturations=0)
    if accumulation == 'fp32':
        bias32 = np.asarray(b, dtype=np.float32)
        acc = np.zeros((a.shape[0], w.shape[1]), np.float32)
    else:
        acc = np.full((a.shape[0], w.shape[1]), fmt.ZERO, np.uint8)
    for k in range(a.shape[1]):
        x, y = ac[:, k, None], wc[k, None, :]
        product = fmt.multiply(x, y)
        events['product_saturations'] += int(np.sum(fmt.mul_saturates[x & 0x7F, y & 0x7F]))
        events['product_underflows'] += int(np.sum(fmt.mul_underflows[x & 0x7F, y & 0x7F]))
        if accumulation == 'fp32':
            acc = np.add(acc, fmt.decode(product, dtype=np.float32), dtype=np.float32)
        else:
            events['accumulator_saturations'] += int(np.sum(fmt.add_saturates[acc, product]))
            acc = fmt.add(acc, product)
    if counters is not None:
        for key, value in events.items():
            counters[key] = counters.get(key, 0) + value
    if accumulation == 'fp32':
        return np.add(acc, bias32, dtype=np.float32)
    bias_b = np.broadcast_to(bc, acc.shape)
    if counters is not None:
        counters['accumulator_saturations'] += int(np.sum(fmt.add_saturates[acc, bias_b]))
    return fmt.decode(fmt.add(acc, bias_b), dtype=np.float32)


def forward(inputs, weights, biases, fmt, accumulation='fp32', return_layers=False,
            layer_counters=None):
    """Apply frozen dense layers, ReLU after all but the final layer; return logits.

    layer_counters, if given, is a list that receives one event dict per layer.
    """
    if len(weights) == 0 or len(weights) != len(biases):
        raise ValueError('Provide matching nonempty lists of weights and biases')
    a = np.asarray(inputs)
    layers = []
    for index, (w, b) in enumerate(zip(weights, biases)):
        counters = {} if layer_counters is not None else None
        a = linear(a, w, b, fmt, accumulation, counters)
        if layer_counters is not None:
            layer_counters.append(counters)
        if index < len(weights) - 1:
            a = np.maximum(a, np.float32(0))
        layers.append(a.copy())
    return (a, layers) if return_layers else a
