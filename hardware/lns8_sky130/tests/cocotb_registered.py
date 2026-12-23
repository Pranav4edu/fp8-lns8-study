"""One-cycle latency, consecutive inputs, bubbles, and reset verification."""
import random
import cocotb
from cocotb.triggers import Timer
from golden import golden

@cocotb.test()
async def registered_stream(dut):
    rng = random.Random(2026)
    has_op = hasattr(dut, "op")
    has_sub = hasattr(dut, "sub")
    choices = (0, 1, 2, 3) if has_op else ((1, 2) if has_sub else (0,))
    pending = None

    async def tick(rst, valid=0, a=0, b=0, op=0):
        nonlocal pending
        dut.clk.value = 0
        dut.rst_n.value = rst
        dut.in_valid.value = valid
        dut.a.value = a
        dut.b.value = b
        if has_op:
            dut.op.value = op
        if has_sub:
            dut.sub.value = int(op == 2)
        await Timer(5, unit="ns")
        dut.clk.value = 1
        await Timer(4, unit="ns")
        expected = pending if rst else None
        assert int(dut.out_valid.value) == int(expected is not None)
        if expected is not None:
            assert int(dut.result.value) == expected
        if not rst:
            assert int(dut.result.value) == 0
        pending = golden(op, a, b) if rst and valid else None
        await Timer(1, unit="ns")
        dut.clk.value = 0

    await tick(0)
    # Back-to-back inputs: 1 valid result per cycle after pipeline fills.
    for _ in range(500):
        await tick(1, 1, rng.randrange(256), rng.randrange(256), rng.choice(choices))
    await tick(1)
    await tick(1)
    # Input bubbles, zero/cancellation/overflow, then reset in flight.
    for a, b in ((0, 128), (64, 192), (127, 127), (1, 1)):
        for op in choices:
            await tick(1, 1, a, b, op)
            await tick(1)
    await tick(1, 1, 72, 80, choices[0])
    await tick(0)
    await tick(1)
    for _ in range(200):
        await tick(1, rng.randrange(2), rng.randrange(256), rng.randrange(256), rng.choice(choices))
    await tick(1)
    await tick(1)
