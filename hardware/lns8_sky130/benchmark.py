"""Small reproducible software proxy; not a neural network benchmark or PPA."""
import math
import random
from golden import encode, decode, grid_model

def lns_dot(q, k, wide):
    products = [grid_model(0, encode(a), encode(b)) for a, b in zip(q, k)]
    if wide:
        return math.fsum(decode(p) for p in products)
    accum = 0
    for p in products:
        accum = grid_model(1, accum, p)
    return decode(accum)

def int8_dot(q, k):
    # Fixed symmetric scale 1/127 for operands in [-1, 1].
    return sum(round(127*a)*round(127*b) for a,b in zip(q,k)) / (127*127)

def main():
    rng = random.Random(2026)
    errors = {name: [] for name in ("INT8 (wide)", "LNS8 (wide)", "LNS8 (narrow)")}
    refs = []
    for _ in range(1000):
        q = [rng.uniform(-1,1) for _ in range(16)]
        k = [rng.uniform(-1,1) for _ in range(16)]
        ref = math.fsum(a*b for a,b in zip(q,k))
        refs.append(ref)
        vals = [int8_dot(q,k), lns_dot(q,k,True), lns_dot(q,k,False)]
        for name,val in zip(errors,vals):
            errors[name].append(val-ref)
    rms = math.sqrt(math.fsum(x*x for x in refs)/len(refs))
    print("Workload: 1000 independent signed uniform [-1,1] dot16 trials, seed 2026")
    print("Reference: Python double precision; results in original numerical units")
    for name,e in errors.items():
        mae = math.fsum(abs(x) for x in e)/len(e)
        rmse = math.sqrt(math.fsum(x*x for x in e)/len(e))
        print(f"{name:15} MAE={mae:.6f} RMSE={rmse:.6f} NRMSE={100*rmse/rms:.2f}%")

if __name__ == "__main__":
    main()
