"""Observational counters around the unchanged LNS8 arithmetic implementation."""
import numpy as np


class RangeDiagnostics:
    """One instance per linear layer; encode calls are inputs, weights, bias.

    above_maximum describes decoded mathematical magnitudes, not rounded-code
    clipping. Nonzero-to-zero counts exclude exact cancellation. Counts are
    events, not unique examples; repeated uses of weights count in products.
    """
    def __init__(self, fmt, accumulation):
        self.fmt = fmt
        self.accumulation = accumulation
        self.rows = []
        self.encode_index = 0
        self.add_index = 0
        self.dot_steps = None

    def __getattr__(self, name):
        return getattr(self.fmt, name)

    def _record(self, stage, raw, output, eligible=None):
        raw, output = np.broadcast_arrays(raw, output)
        if eligible is None:
            eligible = np.ones(raw.shape, dtype=bool)
        record = next((r for r in self.rows if r['stage'] == stage), None)
        if record is None:
            record = dict(stage=stage, event_count=0, nonzero_count=0,
                          nonzero_to_zero=0, above_maximum=0, exact_zero=0)
            self.rows.append(record)
        nonzero = (raw != 0) & eligible
        record['event_count'] += int(raw.size)
        record['nonzero_count'] += int(np.count_nonzero(nonzero))
        record['nonzero_to_zero'] += int(np.count_nonzero(nonzero & ((output & 127) == 127)))
        record['above_maximum'] += int(np.count_nonzero(eligible & (np.abs(raw) > self.fmt.maximum)))
        record['exact_zero'] += int(np.count_nonzero(eligible & (raw == 0)))

    def encode(self, values):
        stage = ('input', 'weight', 'bias')[self.encode_index]
        self.encode_index += 1
        output = self.fmt.encode(values)
        # Mixed-mode bias encoding is validation only, never consumed.
        if stage != 'bias' or self.accumulation == 'lns8':
            self._record(stage, np.asarray(values, np.float64), output)
        return output

    def multiply(self, a, b):
        output = self.fmt.multiply(a, b)
        # Integer exponent comparisons avoid floating-point threshold ambiguity.
        qa, qb = np.broadcast_arrays((a & 127).astype(np.int16), (b & 127).astype(np.int16))
        nonzero = (qa != 127) & (qb != 127)
        raw = np.where(nonzero, np.exp2((qa + qb - 128) / self.fmt.f), 0.)
        self._record('product', raw, output)
        return output

    def add(self, a, b):
        output = self.fmt.add(a, b)
        stage = 'bias_add' if self.add_index == self.dot_steps else 'accumulator_add'
        self.add_index += 1
        raw = self.fmt.decode(a) + self.fmt.decode(b)
        self._record(stage, raw, output)
        return output
