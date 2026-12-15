"""Synchronous Ascend Host DRAM lookup through MemoryEngine."""

import fcntl
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def _layout(tables, shard, owners):
    offsets = {}
    size = 0
    for name, spec in sorted(tables.items()):
        rows = spec["num_rows"]
        count = rows * (shard + 1) // owners - rows * shard // owners
        offsets[name] = size
        size += count * spec["row_bytes"]
    if not 0 < size <= np.iinfo(np.intp).max:
        raise ValueError("Each MemoryEngine owner needs a nonempty addressable shard")
    return offsets, size


def _plan(tables, bases, names, ids, offsets):
    owners = len(bases)
    sources = []
    positions = []
    columns = [
        (name, offset, tables[name]["num_rows"], tables[name]["row_bytes"])
        for name, offset in zip(names, offsets)
    ]
    for token, values in enumerate(ids.tolist()):
        for column, value in enumerate(values):
            name, offset, rows, width = columns[column]
            if value == -1:
                continue
            row = value - offset
            if not 0 <= row < rows:
                raise IndexError(f"Row ID {value} outside table {name}")
            shard = ((row + 1) * owners - 1) // rows
            local = row - rows * shard // owners
            sources.append(bases[shard][name] + local * width)
            positions.append((token, column))
    return sources, positions


class HostBackend:
    """One rank per process, with all tables packed into one immutable shard."""

    def __init__(self, config, namespace, tables):
        from mooncake import _engram_memory

        self.config = config
        self.tables = tables
        self.directory = (
            Path(config.manifest_dir) / hashlib.sha256(namespace.encode()).hexdigest()
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        self.files = ExitStack()
        self.ready = None
        self.bases = []
        self.closing = False
        self.direct_device = None
        self.graph_warmups = set()
        self.session = _engram_memory.Session()
        settings = json.loads(Path(config.memory_engine_config).read_text())
        engine = settings["memory_engine"]
        self.identity = {
            "version": 1,
            "namespace": namespace,
            "tables": tables,
            "owners": config.group_size,
            "server": engine["server_url"],
        }
        if engine["world_size"] <= config.group_size:
            raise ValueError("MemoryEngine needs rank capacity for owners and readers")
        if engine.get("device_mem_max_gib", 0) < 1:
            raise ValueError("MemoryEngine needs a 1 GiB device staging window")
        if any(spec["row_bytes"] > 1 << 30 for spec in tables.values()):
            raise ValueError("Rows must fit in the 1 GiB staging window")
        self.layouts = [
            _layout(tables, shard, config.group_size)
            for shard in range(config.group_size)
        ]
        if (
            max(size for _, size in self.layouts)
            > engine.get("host_mem_max_gib", 0) << 30
        ):
            raise ValueError("Shard exceeds MemoryEngine host_mem_max_gib")
        try:
            if config.shard_id is None:
                import torch

                self.reader_device = torch.npu.current_device()
                for shard in range(config.group_size):
                    self._attach(shard)
            else:
                self.lease = self.files.enter_context(
                    (self.directory / f"{config.shard_id}.lease").open("a+b")
                )
                fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.path = self.directory / f"{config.shard_id}.ready"
                if self.path.exists():
                    raise RuntimeError("Stale shard manifest; use a fresh namespace")
            self.session.join(os.fspath(config.memory_engine_config))
        except BaseException:
            self.files.close()
            raise

    def _attach(self, shard):
        manifest = self.files.enter_context(
            (self.directory / f"{shard}.ready").open("rb")
        )
        fcntl.flock(manifest, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if not os.path.samestat(os.fstat(manifest.fileno()), os.stat(manifest.name)):
            raise RuntimeError("MemoryEngine shard changed during attach")
        self._check_owner(shard)
        record = json.load(manifest)
        offsets, size = self.layouts[shard]
        base = record.get("base")
        if (
            record.get("identity") != self.identity
            or record.get("shard") != shard
            or type(base) is not int
            or not 1 < base <= (1 << 64) - size
        ):
            raise ValueError(f"Incompatible MemoryEngine manifest for shard {shard}")
        self.bases.append({name: base + offset for name, offset in offsets.items()})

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
        owners = self.config.group_size
        arrays = {}
        for name, spec in self.tables.items():
            rows = spec["num_rows"]
            count = rows * (shard + 1) // owners - rows * shard // owners
            array = np.asarray(local_tables[name])
            if (
                array.dtype != np.uint8
                or array.shape != (count, spec["row_bytes"])
                or not array.flags.c_contiguous
            ):
                raise ValueError(f"Expected contiguous CPU uint8 shard for {name}")
            arrays[name] = array
        offsets, size = self.layouts[shard]
        base = self.session.allocate_host(size)
        for name, array in arrays.items():
            if array.size:
                self.session.upload(offsets[name], array.ctypes.data, array.nbytes)
        temporary = self.directory / f"{shard}.loading"
        ready = self.files.enter_context(temporary.open("w"))
        json.dump({"identity": self.identity, "shard": shard, "base": base}, ready)
        ready.flush()
        os.replace(temporary, self.path)
        self.ready = ready

    def lookup_device(self, name, ids, output, *, scales=None, allow_graph=False):
        import torch

        if self.closing or len(self.bases) != 1:
            raise RuntimeError("Device lookup requires a single-owner reader")
        spec = self.tables[name]
        width = spec["row_bytes"]
        base = self.bases[0][name]
        if width != 256 or base % 32:
            raise ValueError("Device lookup requires 32-byte aligned 256-byte rows")
        if not isinstance(ids, torch.Tensor) or not isinstance(output, torch.Tensor):
            raise TypeError("Expected NPU tensors")
        if (
            ids.device.type != "npu"
            or ids.device != output.device
            or ids.device.index != torch.npu.current_device()
            or ids.device.index != self.reader_device
        ):
            raise ValueError("Use the NPU selected when joining MemoryEngine")
        if (
            ids.ndim != 2
            or ids.dtype not in (torch.int32, torch.int64)
            or ids.numel() > min(self.config.max_lookup_rows, 2**31 - 1)
            or ids.layout != torch.strided
            or ids.stride(1) != 1
        ):
            raise ValueError("Expected int32/int64 [T,K] IDs with unit column stride")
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
        from .memfabric_gather import gather

        if capturing:
            # Graph-owned storage and external table lifetimes are managed by
            # the caller. Never join, synchronize or register during capture.
            gather(base, spec["num_rows"], ids, output, scales)
            return
        if self.direct_device is None:
            self._check_owner(0)
            self.session.validate_mapping(
                min(self.bases[0].values()), self.layouts[0][1]
            )
            self.direct_device = ids.device
        stream = torch.npu.current_stream()
        ids.record_stream(stream)
        output.record_stream(stream)
        if scales is not None:
            scales.record_stream(stream)
        gather(base, spec["num_rows"], ids, output, scales)
        if allow_graph:
            self.graph_warmups.add(signature)

    def lookup(self, names, ids, output, stream, offsets):
        import torch

        if not self.bases or self.closing:
            raise RuntimeError("Use a reader rank for lookup")
        if not isinstance(output, torch.Tensor) or output.device.type != "npu":
            raise TypeError("Expected an NPU output tensor")
        if output.device.index != torch.npu.current_device():
            raise ValueError("Select the reader NPU before lookup")
        if torch.npu.is_current_stream_capturing():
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
            span = width
            if output.stride(2) != 1:
                raise ValueError("Output rows must be contiguous")
            for stride, count in sorted(zip(output.stride()[:2], ids.shape)):
                if count > 1:
                    if stride < span:
                        raise ValueError("Output rows overlap")
                    span += stride * (count - 1)
            sources, positions = _plan(self.tables, self.bases, names, ids, offsets)
            if not sources:
                return
            base = output.data_ptr()
            token_stride, column_stride = output.stride()[:2]
            destinations = [
                base + token * token_stride + column * column_stride
                for token, column in positions
            ]
            stream.synchronize()
            self.session.read(sources, destinations, width)

    def close(self):
        if self.ready is not None:
            try:
                fcntl.flock(self.ready, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Close readers before the owner") from error
            self.path.unlink()
            self.ready = None
        self.closing = True
        if self.direct_device is not None:
            import torch

            torch.npu.synchronize(self.direct_device)
        self.session.close()
        self.files.close()
