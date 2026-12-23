import cocotb
from cocotb.triggers import Timer
from golden import golden


@cocotb.test()
async def exhaustive_alu(dut):
    # All 65,536 possible encoded input pairs per arithmetic operation,
    # including negative-zero aliases, overflow, underflow and cancellation.
    for op in range(3):
        dut.op.value = op
        for a in range(256):
            dut.a.value = a
            for b in range(256):
                dut.b.value = b
                await Timer(1, unit="ns")
                actual = int(dut.result.value)
                expected = golden(op, a, b)
                assert actual == expected, (
                    f"op={op} a={a:#04x} b={b:#04x} "
                    f"actual={actual:#04x} expected={expected:#04x}"
                )
        dut._log.info(f"Operation {op}: all 65,536 input pairs passed")

    dut.op.value = 3
    await Timer(1, unit="ns")
    assert int(dut.result.value) == 0
