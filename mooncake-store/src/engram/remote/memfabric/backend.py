"""Host DRAM tables with eager BatchCopy and NPU-initiated gather."""

import fcntl
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from mooncake.engram import _validate_strides

from .layout import ShardLayout, plan_copy


class MemFabricBackend:
    """One rank per process, with all tables packed into one immutable shard."""

    def __init__(self, config, namespace, tables):
        from mooncake import _engram_memory

        self.config = config
        self.tables = tables
        self.directory = (
            Path(config.manifest_dir) / hashlib.sha256(namespace.encode()).hexdigest()
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ready = None
        self.bases = []
        self.owner_ranks = []
        self.closing = False
        self.direct = False
        self.graph_warmups = set()
        with open(config.memory_engine_config) as f:
            engine = json.load(f)["memory_engine"]
        url = engine["server_url"]
        world, window = engine["world_size"], engine["host_mem_max_gib"]
        owners, shard = config.group_size, config.shard_id
        if type(world) is not int or not owners < world <= 65535:
            raise ValueError("MemoryEngine needs rank capacity for owners and readers")
        if type(window) is not int or not 1 <= window <= 2048:
            raise ValueError("Expected a BM host window of 1 to 2048 GiB")
        if engine.get("device_mem_max_gib", 0) != 0:
            raise ValueError("BM EngramStore requires a DRAM-only pool")
        self.identity = dict(
            version=2,
            window=window,
            world=world,
            namespace=namespace,
            tables=tables,
            owners=owners,
            server=url,
        )
        self.layouts = [ShardLayout(tables, i, owners) for i in range(owners)]
        if not all(0 < layout.size <= window << 30 for layout in self.layouts):
            raise ValueError("Each shard must be nonempty and fit host_mem_max_gib")

        self.session = _engram_memory.Session()
        self.files = ExitStack()
        with ExitStack() as rollback:
            rollback.callback(self.files.close)
            rollback.callback(self.session.close)
            if shard is None:
                import torch

                self.reader_device = torch.npu.current_device()
                for i in range(owners):
                    self._attach(i)
            else:
                lease = self.files.enter_context(
                    (self.directory / f"{shard}.lease").open("a+b")
                )
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.path = self.directory / f"{shard}.ready"
                if self.path.exists():
                    raise RuntimeError("Stale shard manifest; use a fresh namespace")
            size = 0 if shard is None else self.layouts[shard].size
            self.rank = self.session.join(url, world, window, size)
            for i, owner in enumerate(self.owner_ranks):
                self._check_owner(i)
                if owner == self.rank:
                    raise RuntimeError("Owner rank was reused")
                layout = self.layouts[i]
                base = self.session.resolve(owner, layout.size)
                self.bases.append(
                    {name: base + offset for name, offset in layout.offsets.items()}
                )
            rollback.pop_all()

    def _attach(self, shard):
        manifest = self.files.enter_context(
            (self.directory / f"{shard}.ready").open("rb")
        )
        fcntl.flock(manifest, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if not os.path.samestat(os.fstat(manifest.fileno()), os.stat(manifest.name)):
            raise RuntimeError("MemoryEngine shard changed during attach")
        self._check_owner(shard)
        record = json.load(manifest)
        rank = record.get("rank")
        if (
            record.get("identity") != self.identity
            or record.get("shard") != shard
            or type(rank) is not int
            or not 0 <= rank < self.identity["world"]
            or rank in self.owner_ranks
        ):
            raise ValueError(f"Incompatible MemoryEngine manifest for shard {shard}")
        self.owner_ranks.append(rank)

    def _check_owner(self, shard):
        with (self.directory / f"{shard}.lease").open("rb") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return
        raise RuntimeError(f"MemoryEngine owner {shard} is offline")

    def publish_shard(self, local_tables):
        shard = self.config.shard_id
        if shard is None or self.ready is not None or self.closing:
            raise RuntimeError("Only an unpublished owner can publish a shard")
        if local_tables.keys() != self.tables.keys():
            raise ValueError("Supply every table in the shard")
        layout = self.layouts[shard]
        arrays = {name: np.asarray(rows) for name, rows in local_tables.items()}
        for name, array in arrays.items():
            if (
                array.dtype != np.uint8
                or array.shape != layout.shapes[name]
                or not array.flags.c_contiguous
            ):
                raise ValueError(f"Expected contiguous CPU uint8 shard for {name}")
        for name, array in arrays.items():
            if array.size:
                self.session.upload(
                    layout.offsets[name], array.ctypes.data, array.nbytes
                )
        temporary = self.path.with_suffix(".loading")
        ready = self.files.enter_context(temporary.open("w"))
        json.dump({"identity": self.identity, "shard": shard, "rank": self.rank}, ready)
        ready.flush()
        os.replace(temporary, self.path)
        self.ready = ready

    def _check_output(self, output):
        import torch

        if not isinstance(output, torch.Tensor) or output.device.type != "npu":
            raise TypeError("Expected an NPU output tensor")
        if (
            output.device.index != self.reader_device
            or torch.npu.current_device() != self.reader_device
        ):
            raise ValueError("Use the NPU selected when joining MemoryEngine")

    def lookup_device(self, name, ids, output, *, scales=None, allow_graph=False):
        import torch

        if self.closing or len(self.bases) != 1:
            raise RuntimeError("Device lookup requires a single-owner reader")
        spec = self.tables[name]
        width = spec["row_bytes"]
        base = self.bases[0][name]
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
        gather(base, spec["num_rows"], ids, output, scales)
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
            try:
                fcntl.flock(self.ready, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Close readers before the owner") from error
            self.path.unlink()
            self.ready = None
        self.closing = True
        if self.direct:
            import torch

            torch.npu.synchronize(self.reader_device)
        self.session.close()
        self.files.close()
