"""Pack each owner's consecutive row ranges into one Host DRAM slice."""


class ShardLayout:
    def __init__(self, tables, shard, owners):
        self.offsets = {}
        self.shapes = {}
        self.size = 0
        for name, spec in sorted(tables.items()):
            rows, width = spec["num_rows"], spec["row_bytes"]
            count = rows * (shard + 1) // owners - rows * shard // owners
            self.offsets[name] = self.size
            self.shapes[name] = (count, width)
            self.size += count * width


def plan_copy(tables, bases, names, ids, offsets, output):
    """Validate all active rows before handing any addresses to BatchCopy."""
    owners = len(bases)
    width = output.shape[-1]
    dest = output.data_ptr()
    token_stride, column_stride, _ = output.stride()
    sources, targets = [], []
    for k, (name, offset) in enumerate(zip(names, offsets)):
        rows = tables[name]["num_rows"]
        for token, value in enumerate(ids[:, k].tolist()):
            if value == -1:
                continue
            row = value - offset
            if not 0 <= row < rows:
                raise IndexError(f"Row ID {value} outside table {name}")
            shard = ((row + 1) * owners - 1) // rows
            local = row - rows * shard // owners
            sources.append(bases[shard][name] + local * width)
            targets.append(dest + token * token_stride + k * column_stride)
    return sources, targets
