"""Ascend device-side gather from a validated MemoryEngine peer mapping."""

import triton
import triton.language as tl


@triton.jit
def _gather(
    base,
    ids,
    output,
    scales,
    rows,
    count,
    columns,
    stride,
    width: tl.constexpr,
    packed: tl.constexpr,
):
    lane = tl.arange(0, width)
    source = base.to(tl.pointer_type(tl.uint8))
    for point in range(tl.program_id(0), count, tl.num_programs(0)):
        token = (point // columns).to(tl.int64)
        row = tl.load(ids + token * stride + point % columns).to(tl.int64)
        if (row >= 0) & (row < rows):
            source_row = point.to(tl.int64) if packed else row
            values = tl.load(source + source_row * width + lane)
            dest = output + point.to(tl.int64) * width + lane
            if scales is None:
                tl.store(dest, values)
            else:
                # E8M0 byte zero encodes 2**-127, a float32 subnormal.
                block = tl.arange(0, width // 32)
                exp = tl.load(scales + row * (width // 32) + block).to(tl.int32)
                bits = tl.where(exp == 0, 0x00400000, exp << 23)
                scale = bits.to(tl.float32, bitcast=True)
                codes = values.to(tl.int8, bitcast=True).to(tl.float32)
                decoded = tl.reshape(codes, (width // 32, 32)) * scale[:, None]
                tl.store(dest, tl.reshape(decoded, (width,)).to(tl.bfloat16))


def gather(base, rows, ids, output, scales=None, *, packed=False):
    count = ids.numel()
    _gather[(min(count, 64),)](
        base,
        ids,
        output,
        scales,
        rows,
        count,
        ids.size(1),
        ids.stride(0),
        output.size(2),
        packed,
    )
