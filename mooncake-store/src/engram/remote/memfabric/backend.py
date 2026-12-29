"""Host DRAM tables backed by mapped SDMA or standalone BM providers."""

from contextlib import ExitStack
from select import select

import numpy as np

from mooncake.engram import _validate_strides

from ..rendezvous import fingerprint
from .layout import ShardLayout, plan_copy
from .rendezvous import Publisher, attach, endpoints


class MemFabricBackend:
    """One rank per process, with all tables packed into one immutable shard."""

    def __init__(self, config, tables):
        from mooncake import _engram_memory

        self.config = config
        self.tables = tables
        self.ready = None
        self.bases = []
        self.owner_ranks = []
        self.closing = False
        self.direct = False
        self.graph_warmups = set()
        engine = config.memory_engine_config
        url = engine["server_url"]
        world, window = engine["world_size"], engine["host_mem_max_gib"]
        owners, shard = config.group_size, config.shard_id
        if type(world) is not int or not owners < world <= 65535:
            raise ValueError("MemoryEngine needs rank capacity for owners and readers")
        if type(window) is not int or not 1 <= window <= 2048:
            raise ValueError("Expected a BM host window of 1 to 2048 GiB")
        if engine.get("device_mem_max_gib", 0) != 0:
            raise ValueError("BM EngramStore requires a DRAM-only pool")
        self.protocol = engine.get("transport")
        if self.protocol not in ("device_sdma", "device_rdma", "device_urma"):
            raise ValueError(f"Invalid MemoryEngine transport: {self.protocol}")
        self.scratch = None
        self.endpoints = endpoints(engine.get("owner_endpoints"), owners)
        self.identity = fingerprint(
            dict(
                version=5,
                endpoints=self.endpoints,
                protocol=self.protocol,
                window=window,
                world=world,
                tables=tables,
                owners=owners,
                server=url,
            )
        )
        self.layouts = [ShardLayout(tables, i, owners) for i in range(owners)]
        if not all(0 < layout.size <= window << 30 for layout in self.layouts):
            raise ValueError("Each shard must be nonempty and fit host_mem_max_gib")

        self.session = _engram_memory.Session()
        self.connections = []
        with ExitStack() as resources:
            if shard is None:
                import torch

                self.reader_device = torch.npu.current_device()
                for i, address in enumerate(self.endpoints):
                    sock, rank = resources.enter_context(
                        attach(address, self.identity, i, world, config.timeout)
                    )
                    if rank in self.owner_ranks:
                        raise ValueError(
                            f"Duplicate owner rank in manifest for shard {i}"
                        )
                    self.connections.append(sock)
                    self.owner_ranks.append(rank)
            size = 0 if shard is None else self.layouts[shard].size
            # BM must leave before the Owner connections close, including on failure.
            resources.callback(self.session.close)
            self.rank = self.session.join(url, world, window, size, self.protocol)
            for i, owner in enumerate(self.owner_ranks):
                self._check_owner(i)
                if owner == self.rank:
                    raise RuntimeError("Owner rank was reused")
                layout = self.layouts[i]
                base = self.session.resolve(owner, layout.size)
                if owners == 1 and self.protocol == "device_sdma":
                    self.device_base = self.session.device_base(base, layout.size)
                self.bases.append(
                    {name: base + offset for name, offset in layout.offsets.items()}
                )
            self.resources = resources.pop_all()

    def _check_owner(self, shard):
        if select([self.connections[shard]], [], [], 0)[0]:
            raise RuntimeError(f"MemoryEngine owner {shard} is offline")

    def publish_shard(self, local_tables):
        shard = self.config.shard_id
        if shard is None or self.ready is not None or self.closing:
            raise RuntimeError("Only an unpublished owner can publish a shard")
        if local_tables.keys() != self.tables.keys():
            raise ValueError("Supply every table in the shard")
        import torch

        layout = self.layouts[shard]
        tables = {name: torch.as_tensor(rows) for name, rows in local_tables.items()}
        for name, rows in tables.items():
            if (
                rows.device.type != "cpu"
                or rows.dtype != torch.uint8
                or rows.shape != layout.shapes[name]
                or not rows.is_contiguous()
            ):
                raise ValueError(f"Expected contiguous CPU uint8 shard for {name}")
        for name, rows in tables.items():
            if not rows.numel():
                continue
            offset = layout.offsets[name]
            if self.protocol == "device_sdma":
                self.session.upload(offset, rows.data_ptr(), rows.numel())
            else:
                dst = self.session.host_buffer().narrow(0, offset, rows.numel())
                dst.copy_(rows.view(-1))
        self.ready = Publisher(self.endpoints[shard], self.identity, shard, self.rank)

    def _check_output(self, output):
        import torch

        if not isinstance(output, torch.Tensor) or output.device.type != "npu":
            raise TypeError("Expected an NPU output tensor")
        if (
            output.device.index != self.reader_device
            or torch.npu.current_device() != self.reader_device
        ):
            raise ValueError("Use the NPU selected when joining MemoryEngine")

    def _validate_rows(self, name, ids, output, scales):
        import torch

        spec = self.tables[name]
        width = spec["row_bytes"]
        base = (
            self.bases[0][name]
            if self.protocol != "device_sdma"
            else self.device_base + self.layouts[0].offsets[name]
        )
        if width != 256 or base % 32:
            raise ValueError("Device lookup requires 32-byte aligned 256-byte rows")
        self._check_output(output)
        if (
            not isinstance(ids, torch.Tensor)
            or ids.device != output.device
            or ids.ndim != 2
            or ids.dtype not in (torch.int32, torch.int64)
            or ids.numel() > min(self.config.max_lookup_rows, 2**31 - 1)
            or ids.layout != torch.strided
            or ids.stride(1) != 1
        ):
            raise ValueError(
                "Expected NPU int32/int64 [T,K] IDs with unit column stride"
            )
        if scales is not None and (
            not isinstance(scales, torch.Tensor)
            or scales.device != ids.device
            or scales.dtype != torch.uint8
            or scales.shape != (spec["num_rows"], width // 32)
            or not scales.is_contiguous()
            or torch._C._overlaps(scales, output)
        ):
            raise ValueError("Expected separate contiguous NPU uint8 scales [rows,8]")
        dtype = torch.uint8 if scales is None else torch.bfloat16
        if (
            output.dtype != dtype
            or output.shape != (*ids.shape, width)
            or not output.is_contiguous()
            or torch._C._overlaps(ids, output)
        ):
            raise ValueError(f"Expected a separate contiguous {dtype} [T,K,256] output")
        return base, spec["num_rows"]

    def _read_packed(self, names, ids, outputs, scales):
        import torch

        from .kernels import gather

        if torch.npu.is_current_stream_capturing():
            raise RuntimeError(f"{self.protocol} lookup requires eager execution")
        if (
            not isinstance(ids, torch.Tensor)
            or ids.ndim != 3
            or not names
            or not len(names) == ids.size(1) == len(outputs) == len(scales)
            or ids.numel() > self.config.max_lookup_rows
        ):
            raise ValueError("Expected [T,L,K] IDs and one output and scale per table")
        indices = ids.unbind(1)
        tables = [
            self._validate_rows(*args)
            for args in zip(names, indices, outputs, scales, strict=True)
        ]
        if not ids.numel():
            return
        if self.scratch is None:
            self._check_owner(0)
            size = (self.config.max_lookup_rows * 256 + 4095) // 4096 * 4096
            raw = torch.empty(size + 4095, dtype=torch.uint8, device=ids.device)
            offset = -raw.data_ptr() % 4096
            scratch = raw[offset : offset + size]
            self.session.prepare(scratch.data_ptr(), size)
            self.scratch = scratch
            self.direct = True

        # One D2H synchronization and one descriptor batch for short decodes.
        host = ids.to(device="cpu", dtype=torch.int64).transpose(0, 1).contiguous()
        bases, counts = zip(*tables, strict=True)
        self.session.read_rows(bases, counts, host.numpy())
        stream = torch.npu.current_stream()
        ids.record_stream(stream)
        ptr = self.scratch.data_ptr()
        for n, index, out, scale in zip(counts, indices, outputs, scales, strict=True):
            out.record_stream(stream)
            if scale is not None:
                scale.record_stream(stream)
            gather(ptr, n, index, out, scale, packed=True)
            ptr += index.numel() * 256

    def lookup_device(self, name, ids, output, *, scales=None, allow_graph=False):
        import torch

        if self.closing or len(self.bases) != 1:
            raise RuntimeError("Device lookup requires a single-owner reader")
        if isinstance(name, tuple):
            if self.protocol == "device_sdma":
                raise ValueError("Batched device lookup requires a standalone provider")
            if scales is None:
                scales = (None,) * len(name)
            return self._read_packed(name, ids, output, scales)
        if self.protocol != "device_sdma":
            if self.tables[name]["row_bytes"] != 256:
                raise ValueError("Device lookup requires 32-byte aligned 256-byte rows")
            if not isinstance(ids, torch.Tensor) or ids.ndim != 2:
                raise ValueError("Expected NPU int32/int64 [T,K] IDs")
            return self._read_packed((name,), ids.unsqueeze(1), (output,), (scales,))
        base, rows = self._validate_rows(name, ids, output, scales)
        if not ids.numel():
            return
        capturing = torch.npu.is_current_stream_capturing()
        if capturing and not allow_graph:
            raise RuntimeError("Device lookup capture requires allow_graph=True")
        if allow_graph:
            # Triton specializes on shape, strides and pointer alignment.
            signature = (
                name,
                ids.dtype,
                tuple(ids.shape),
                ids.stride(),
                ids.data_ptr() % 16,
                output.data_ptr() % 16,
                None if scales is None else scales.data_ptr(),
            )
            if capturing and signature not in self.graph_warmups:
                raise RuntimeError("Warm up this device lookup before graph capture")
        from .kernels import gather

        # Graph replay relies on the caller keeping captured storage alive.
        if not capturing:
            if not self.direct:
                self._check_owner(0)
                self.direct = True
            stream = torch.npu.current_stream()
            for tensor in (ids, output, scales):
                if tensor is not None:
                    tensor.record_stream(stream)
        gather(base, rows, ids, output, scales)
        if allow_graph and not capturing:
            self.graph_warmups.add(signature)

    def lookup(self, names, ids, output, stream, offsets):
        import torch

        if not self.bases or self.closing:
            raise RuntimeError("Use a reader rank for lookup")
        self._check_output(output)
        if stream is not None and torch.npu.is_current_stream_capturing():
            raise RuntimeError("MemoryEngine BatchCopy requires eager execution")
        stream = torch.npu.current_stream() if stream is None else stream
        if stream.device != output.device:
            raise ValueError("Lookup stream must belong to the output device")
        with torch.npu.stream(stream):
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("MemoryEngine BatchCopy requires eager execution")
            if isinstance(ids, torch.Tensor):
                if ids.device.type != "cpu" and ids.device != output.device:
                    raise ValueError("IDs must be on CPU or the reader NPU")
                if ids.dtype not in (torch.int32, torch.int64):
                    raise TypeError("Expected int32 or int64 IDs")
                if ids.device == output.device and torch._C._overlaps(ids, output):
                    raise ValueError("IDs and output must not overlap")
                ids = ids.detach().cpu().numpy()
            width = self.tables[names[0]]["row_bytes"]
            if (
                not isinstance(ids, np.ndarray)
                or ids.dtype not in (np.int32, np.int64)
                or ids.ndim != 2
                or ids.shape[1] != len(names)
                or min(ids.strides) < 0
                or ids.size > self.config.max_lookup_rows
            ):
                raise ValueError(
                    "Expected int32/int64 [T,K] IDs within max_lookup_rows"
                )
            if output.dtype != torch.uint8 or output.shape != (*ids.shape, width):
                raise ValueError("Expected uint8 [T,K,row_bytes] output")
            if not ids.size:
                return
            _validate_strides(output.shape, output.stride())
            sources, targets = plan_copy(
                self.tables, self.bases, names, ids, offsets, output
            )
            if sources:
                stream.synchronize()
                self.session.read(sources, targets, width)

    def close(self):
        if self.ready is not None:
            self.ready.close()
            self.ready = None
        self.closing = True
        if self.direct:
            import torch

            torch.npu.synchronize(self.reader_device)
        self.resources.close()
        self.scratch = None
