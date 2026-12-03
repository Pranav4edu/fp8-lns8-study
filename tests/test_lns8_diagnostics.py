import unittest
import numpy as np
from lns8_core import LNS8
from lns8_core.diagnostics import RangeDiagnostics


class DiagnosticTests(unittest.TestCase):
    def test_operand_thresholds(self):
        for f in (4, 8):
            fmt = LNS8(f)
            d = RangeDiagnostics(fmt, 'lns8')
            threshold = fmt.minimum / 2
            d.encode(np.array([0, np.nextafter(threshold, 0), threshold, fmt.maximum * 2]))
            r = d.rows[0]
            self.assertEqual((r['event_count'], r['nonzero_count'], r['nonzero_to_zero'], r['above_maximum']), (4, 3, 1, 1))

    def test_product_range_and_zero(self):
        for f in (4, 8):
            d = RangeDiagnostics(LNS8(f), 'lns8')
            # qsum-64: -F-1 underflows, -F retained, 127 exceeds max.
            a = np.array([0, 0, 126, 127], np.uint8)
            b = np.array([63-f, 64-f, 65, 126], np.uint8)
            d.multiply(a, b)
            r = d.rows[0]
            self.assertEqual((r['event_count'], r['nonzero_count'], r['nonzero_to_zero'], r['above_maximum']), (4, 3, 1, 1))

    def test_cancellation_underflow_and_overflow(self):
        for f in (4, 8):
            d = RangeDiagnostics(LNS8(f), 'lns8'); d.dot_steps = 1
            # Equal opposite signs cancel; adjacent minimum magnitudes underflow.
            d.add(np.array([64, 1, 126], np.uint8), np.array([192, 128, 126], np.uint8))
            r = d.rows[0]
            self.assertEqual((r['exact_zero'], r['nonzero_to_zero'], r['above_maximum']), (1, 1, 1))
            d.add(np.array([127], np.uint8), np.array([64], np.uint8))
            self.assertEqual(d.rows[1]['stage'], 'bias_add')

    def test_mixed_bias_not_counted(self):
        d = RangeDiagnostics(LNS8(8), 'fp32')
        for _ in range(3):
            d.encode(np.array([1e10]))
        self.assertEqual([r['stage'] for r in d.rows], ['input', 'weight'])
