import unittest
from golden import decode, encode, golden, grid_model


class TestLNS8(unittest.TestCase):
    def test_roundtrip(self):
        for v in range(256):
            self.assertEqual(encode(decode(v)), 0 if v == 0x80 else v)

    def test_examples(self):
        self.assertEqual(encode(1), 0x40)
        self.assertEqual(encode(2), 0x48)
        self.assertEqual(encode(-2), 0xC8)
        self.assertEqual(decode(golden(0, encode(2), encode(4))), 8)
        self.assertEqual(decode(golden(1, encode(1), encode(-1))), 0)
        self.assertEqual(decode(golden(2, encode(4), encode(4))), 0)
        self.assertEqual(golden(0, 0x7F, 0x7F), 0x7F)
        self.assertEqual(golden(0, 0x01, 0x01), 0x00)

    def test_exhaustive_integer_model_against_real_reference(self):
        for op in range(3):
            for a in range(256):
                for b in range(256):
                    expected = golden(op, a, b)
                    actual = grid_model(op, a, b)
                    if actual != expected:
                        self.fail(f"op={op}, a={a:#04x}, b={b:#04x}, "
                                  f"actual={actual:#04x}, expected={expected:#04x}")
