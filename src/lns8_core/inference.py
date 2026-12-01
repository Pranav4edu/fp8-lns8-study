"""Frozen-weight linear/ReLU inference; no training or data splitting here."""
import numpy as np


def linear(inputs, weights, bias, fmt, accumulation='fp32'):
    """A[N,K] @ W[K,M] + b[M], left-to-right, encoded LNS8 products.

    fp32: decode each product to float32, separate float32 additions, FP32 bias.
    lns8: quantize each addition, then add encoded bias; decode result to FP32.
    Both paths encode input operands to LNS8. This is not a performance kernel.
    """
    if accumulation not in ('fp32','lns8'):
        raise ValueError('accumulation must be fp32 or lns8')
    a,w,b = (np.asarray(x) for x in (inputs,weights,bias))
    if a.ndim!=2 or w.ndim!=2 or b.shape!=(w.shape[1],) or a.shape[1]!=w.shape[0]:
        raise ValueError('Expected inputs[N,K], weights[K,M], bias[M]')
    ac,wc = fmt.encode(a),fmt.encode(w)
    # Bias conversion validates finite inputs for both modes.
    bc = fmt.encode(b)
    if accumulation=='fp32':
        bias32 = np.asarray(b,dtype=np.float32)
        if not np.all(np.isfinite(bias32)):
            raise ValueError('Bias must be representable as finite FP32')
        acc = np.zeros((a.shape[0],w.shape[1]),np.float32)
        for k in range(a.shape[1]):
            product = fmt.multiply(ac[:,k,None],wc[k,None,:])
            acc = np.add(acc,fmt.decode(product,dtype=np.float32),dtype=np.float32)
        return np.add(acc,bias32,dtype=np.float32)
    acc = np.full((a.shape[0],w.shape[1]),fmt.ZERO,np.uint8)
    for k in range(a.shape[1]):
        acc = fmt.add(acc,fmt.multiply(ac[:,k,None],wc[k,None,:]))
    return fmt.decode(fmt.add(acc,bc),dtype=np.float32)


def forward(inputs, weights, biases, fmt, accumulation='fp32', return_layers=False):
    """Apply frozen dense layers, ReLU after all but final layer; return logits."""
    if len(weights)==0 or len(weights)!=len(biases):
        raise ValueError('Provide matching nonempty lists of weights and biases')
    a = np.asarray(inputs)
    layers = []
    for index,(w,b) in enumerate(zip(weights,biases)):
        a = linear(a,w,b,fmt,accumulation)
        if index<len(weights)-1:
            a = np.maximum(a,np.float32(0))
        layers.append(a.copy())
    return (a,layers) if return_layers else a
