"""Host-only protocol tests and an opt-in two-rank MemoryEngine smoke test."""

import contextlib
import ctypes
import json
import multiprocessing
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import mooncake
from mooncake.engram import EngramStore, EngramStoreConfig

ROWS = {
    "a": np.arange(15, dtype=np.uint8).reshape(5, 3),
    "b": np.arange(60, 81, dtype=np.uint8).reshape(7, 3),
}
TABLES = {
    name: {"num_rows": len(value), "row_bytes": 3} for name, value in ROWS.items()
}


class FakeSession:
    owners = {}

    def join(self, url, world, window, size, protocol):
        self.protocol = protocol
        self.active = True
        if size:
            self.region = ctypes.create_string_buffer(size)
            rank = next(i for i in reversed(range(world)) if i not in self.owners)
            self.owners[rank] = self.region
            self.rank = rank
            return rank
        return 0

    def resolve(self, rank, size):
        assert ctypes.sizeof(self.owners[rank]) == size
        return ctypes.addressof(self.owners[rank])

    def upload(self, offset, source, size):
        ctypes.memmove(ctypes.addressof(self.region) + offset, source, size)

    def host_buffer(self):
        return FakeHostTensor(np.ctypeslib.as_array(self.region).view(np.uint8))

    def read(self, sources, destinations, width):
        assert self.active
        for source, destination in zip(sources, destinations, strict=True):
            ctypes.memmove(destination, source, width)

    def close(self):
        if getattr(self, "active", False) and hasattr(self, "rank"):
            del self.owners[self.rank]
        self.active = False


class FakeHostTensor:
    device = SimpleNamespace(type="cpu")

    def __init__(self, array):
        self.array = array
        self.dtype = array.dtype
        self.shape = array.shape

    def is_contiguous(self):
        return self.array.flags.c_contiguous

    def numel(self):
        return self.array.size

    def data_ptr(self):
        return self.array.ctypes.data

    def narrow(self, dim, start, length):
        return FakeHostTensor(self.array[start : start + length])

    def view(self, size):
        return self.array.reshape(size)

    def copy_(self, src):
        self.array[:] = src


class FakeOutput:
    device = SimpleNamespace(type="npu", index=0)

    def __init__(self, array):
        self.array = array
        self.dtype = array.dtype
        self.shape = array.shape

    def stride(self, index=None):
        return self.array.strides if index is None else self.array.strides[index]

    def data_ptr(self):
        return self.array.ctypes.data


@pytest.fixture
def cluster(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "mooncake-store/src")
    )
    import engram

    monkeypatch.setitem(sys.modules, "mooncake._engram", engram)
    monkeypatch.setattr(
        mooncake, "_engram_memory", SimpleNamespace(Session=FakeSession), raising=False
    )
    stream = SimpleNamespace(device=FakeOutput.device, synchronize=lambda: None)
    npu = SimpleNamespace(
        current_device=lambda: 0,
        current_stream=lambda: stream,
        is_current_stream_capturing=lambda: False,
        stream=contextlib.nullcontext,
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            Tensor=FakeOutput, uint8=np.uint8, npu=npu, as_tensor=FakeHostTensor
        ),
    )
    with socket.socket() as a, socket.socket() as b:
        for s in (a, b):
            s.bind(("127.0.0.1", 0))
        addresses = [f"127.0.0.1:{s.getsockname()[1]}" for s in (a, b)]

    def create(shard=None, tables=TABLES, **overrides):
        engine = dict(
            server_url="test",
            transport="device_sdma",
            owner_endpoints=addresses,
            world_size=4,
            host_mem_max_gib=1,
        )
        engine.update(overrides)
        return EngramStore(
            tables=tables,
            config=EngramStoreConfig(
                backend="memfabric",
                memory_engine_config=engine,
                group_size=2,
                shard_id=shard,
                max_lookup_rows=12,
            ),
        )

    return create


def _publish(owner):
    shard = owner.shard_id
    owner.publish_shard(
        {
            name: rows[len(rows) * shard // 2 : len(rows) * (shard + 1) // 2]
            for name, rows in ROWS.items()
        }
    )


@pytest.mark.parametrize("protocol", ["device_sdma", "device_urma", "device_rdma"])
def test_protocol_selection(cluster, protocol):
    with (
        cluster(0, transport=protocol) as first,
        cluster(1, transport=protocol) as second,
    ):
        _publish(first)
        _publish(second)
        with cluster(transport=protocol) as reader:
            assert reader._remote.session.protocol == protocol
        other = "device_rdma" if protocol == "device_sdma" else "device_sdma"
        with pytest.raises(ValueError, match="manifest"):
            cluster(transport=other)


@pytest.mark.parametrize("protocol", [None, "unknown"])
def test_invalid_transport(cluster, protocol):
    with pytest.raises(ValueError, match="transport"):
        cluster(0, transport=protocol)


@pytest.mark.parametrize("protocol", ["device_urma", "device_rdma"])
def test_provider_copies_into_shared_dram(cluster, protocol):
    with (
        cluster(0, transport=protocol) as first,
        cluster(1, transport=protocol) as second,
    ):
        for i, owner in enumerate((first, second)):
            _publish(owner)
            expected = b"".join(
                rows[len(rows) * i // 2 : len(rows) * (i + 1) // 2].tobytes()
                for rows in ROWS.values()
            )
            assert owner._remote.session.region.raw == expected


def test_shards_offsets_masks_and_lifetime(cluster):
    with cluster(0) as first, cluster(1) as second:
        _publish(first)
        with pytest.raises(ConnectionRefusedError):
            cluster()
        _publish(second)
        with pytest.raises(RuntimeError, match="unpublished"):
            _publish(second)
        with pytest.raises(ValueError, match="manifest"):
            cluster(tables={**TABLES, "a": {"num_rows": 6, "row_bytes": 3}})
        with cluster() as reader, cluster() as another:
            ids = np.array([[11, 13], [3, 6], [4, -1]], np.int32).T
            output = np.full((3, 2, 3), 255, np.uint8).transpose(1, 0, 2)
            reader.lookup(["a", "b", "a"], ids, FakeOutput(output), offsets=[10, 0, 0])
            np.testing.assert_array_equal(output[:, 0], ROWS["a"][[1, 3]])
            np.testing.assert_array_equal(output[:, 1], ROWS["b"][[3, 6]])
            np.testing.assert_array_equal(output[0, 2], ROWS["a"][4])
            assert (output[1, 2] == 255).all()
            another.lookup(
                ["a"], np.empty((0, 1), np.int64), FakeOutput(output[:0, :1])
            )
            with pytest.raises(RuntimeError, match="Close readers"):
                first.close()
        first.close()
        first.close()


def test_lookup_requires_joined_device(cluster, monkeypatch):
    import torch

    with cluster(0) as first, cluster(1) as second:
        _publish(first)
        _publish(second)
        with cluster() as reader:
            output = FakeOutput(np.zeros((1, 1, 3), np.uint8))
            output.device = SimpleNamespace(type="npu", index=1)
            monkeypatch.setattr(torch.npu, "current_device", lambda: 1)
            torch.npu.current_stream().device = output.device
            with pytest.raises(ValueError, match="joining MemoryEngine"):
                reader.lookup(["a"], np.array([[0]], np.int32), output)


def test_validation_precedes_writes(cluster):
    with cluster(0) as first, cluster(1) as second:
        with pytest.raises(ValueError, match="shard"):
            first.publish_shard(ROWS)
        _publish(first)
        _publish(second)
        with cluster() as reader:
            output = np.full((2, 1, 3), 255, np.uint8)
            for bad in (-2, 5, 2**32):
                with pytest.raises(IndexError):
                    reader.lookup(
                        ["a"], np.array([[1], [bad]], np.int64), FakeOutput(output)
                    )
                assert (output == 255).all()
            with pytest.raises(ValueError, match="max_lookup_rows"):
                reader.lookup(["a"], np.full((13, 1), -1), FakeOutput(output))
            with pytest.raises(ValueError, match="overlap"):
                reader.lookup(
                    ["a"],
                    np.array([[1], [0]]),
                    FakeOutput(np.broadcast_to(output[:1], output.shape)),
                )


@pytest.mark.parametrize("bad_rank", [-1, 4, True, 3])
def test_reject_bad_owner_rank(cluster, bad_rank):
    with cluster(0) as first, cluster(1) as second:
        _publish(first)
        _publish(second)
        published = second._remote.ready
        record = json.loads(published.manifest)
        assert record[2] == 2 and len(record) == 3
        record[2] = bad_rank
        published.manifest = json.dumps(record).encode() + b"\n"
        with pytest.raises(ValueError, match="manifest"):
            cluster()


def test_independent_reader_configs(cluster):
    with cluster(0) as first, cluster(1) as second:
        _publish(first)
        _publish(second)
        with pytest.raises(ValueError, match="manifest"):
            cluster(host_mem_max_gib=2)
        with cluster() as a, cluster() as b:
            assert a._remote.owner_ranks == b._remote.owner_ranks == [3, 2]
            a.close()
            with pytest.raises(RuntimeError, match="Close readers"):
                second.close()
            output = np.empty((2, 1, 3), dtype=np.uint8)
            b.lookup(["a"], np.array([[0], [4]], np.int32), FakeOutput(output))
            np.testing.assert_array_equal(output[:, 0], ROWS["a"][[0, 4]])


def test_reject_hbm_window_before_join(cluster):
    with pytest.raises(ValueError, match="DRAM-only"):
        cluster(0, device_mem_max_gib=1)


def test_failed_resolution_releases_manifest(cluster, monkeypatch):
    def fail(*args):
        raise RuntimeError("missing mapping")

    with cluster(0) as first, cluster(1) as second:
        _publish(first)
        _publish(second)
        monkeypatch.setattr(FakeSession, "resolve", fail)
        with pytest.raises(RuntimeError, match="missing mapping"):
            cluster()


@pytest.mark.parametrize("protocol", ["device_sdma", "device_urma"])
def test_failed_upload_never_publishes(cluster, monkeypatch, protocol):
    def fail(*args):
        raise RuntimeError("copy failed")

    if protocol == "device_sdma":
        monkeypatch.setattr(FakeSession, "upload", fail)
    else:
        monkeypatch.setattr(FakeHostTensor, "copy_", fail)
    with cluster(0, transport=protocol) as first:
        with pytest.raises(RuntimeError, match="copy failed"):
            _publish(first)
        with pytest.raises(ConnectionRefusedError):
            cluster()


DEVICE_ROWS = np.random.default_rng(6226).integers(0, 256, (9, 256), dtype=np.uint8)
DEVICE_TABLES = {**TABLES, "0": {"num_rows": 9, "row_bytes": 256}}


def _hardware_reader(config):
    import torch
    import torch_npu

    torch_npu.npu.set_device(1)
    with EngramStore(
        tables=DEVICE_TABLES,
        config=EngramStoreConfig(
            backend="memfabric",
            memory_engine_config=config,
            group_size=1,
            max_lookup_rows=512,
        ),
    ) as reader:
        with pytest.raises(ValueError, match="256-byte"):
            reader.lookup_device("a", None, None)
        backend = reader._remote
        rank = backend.owner_ranks[0]
        assert backend.session.resolve(rank, 256) == backend.bases[0]["0"]
        with pytest.raises(RuntimeError):
            backend.session.resolve(rank, 0)
        for dtype in (torch.int32, torch.int64):
            with torch.npu.stream(torch.npu.Stream()):
                padded = torch.tensor(
                    [[0, 8, 2, 0], [-1, 9, -2, 0]], dtype=dtype, device="npu"
                )
                ids = padded[:, :3]
                result = torch.full((2, 3, 256), 77, dtype=torch.uint8, device="npu")
                reader.lookup_device("0", ids, result)
                actual = result.cpu().numpy()
                np.testing.assert_array_equal(actual[0], DEVICE_ROWS[[0, 8, 2]])
                assert (actual[1] == 77).all()
                exps = torch.arange(9 * 8).reshape(9, 8).add(90).byte()
                scales = exps.npu()
                decoded = torch.full_like(result, 77, dtype=torch.bfloat16)
                with pytest.raises(ValueError, match="scales"):
                    reader.lookup_device("0", ids, decoded, scales=scales[:8])
                with pytest.raises(ValueError, match="bfloat16"):
                    reader.lookup_device("0", ids, result, scales=scales)
                reader.lookup_device("0", ids, decoded, scales=scales)
                codes = torch.from_numpy(DEVICE_ROWS.view(np.int8)).float()
                expected = codes * torch.exp2(exps.float() - 127).repeat_interleave(
                    32, dim=1
                )
                host = decoded.cpu()
                torch.testing.assert_close(
                    host[0], expected[[0, 8, 2]].bfloat16(), rtol=0, atol=0
                )
                assert (host[1] == 77).all()
                if backend.protocol != "device_sdma":
                    from unittest.mock import patch

                    with patch.object(
                        torch.npu, "is_current_stream_capturing", return_value=True
                    ):
                        with pytest.raises(RuntimeError, match="eager"):
                            reader.lookup_device("0", ids, result, allow_graph=True)
                else:
                    _check_graph(reader, ids, scales, expected.bfloat16())
                with pytest.raises(ValueError, match="contiguous"):
                    reader.lookup_device(
                        "0", ids.T.contiguous(), result.transpose(0, 1)
                    )
        # Cross a 256-entry BatchCopy boundary. Invalid rows on either
        # side must not shift subsequent results or overwrite the sentinel.
        ids = torch.arange(512).remainder(9).reshape(16, 32)
        ids[7, -1] = -1
        ids[8, 0] = 9
        valid = (ids >= 0) & (ids < 9)
        output = torch.full((16, 32, 256), 77, dtype=torch.uint8, device="npu")
        reader.lookup_device("0", ids.npu(), output)
        actual = output.cpu()
        torch.testing.assert_close(
            actual[valid], torch.from_numpy(DEVICE_ROWS)[ids[valid]]
        )
        assert (actual[~valid] == 77).all()

        if backend.protocol != "device_sdma":
            # A 256-entry transfer spans both tables. Their invalid rows must
            # remain in place even when the first table ends mid-batch.
            batch = ids[:8].clone()
            pair = torch.stack([batch, batch.flip(0)], dim=1)
            outs = (torch.full_like(output[:8], 77), torch.full_like(output[:8], 77))
            reader.lookup_device(("0", "0"), pair.npu(), outs)
            torch.testing.assert_close(outs[0].cpu(), actual[:8])
            torch.testing.assert_close(outs[1].cpu(), actual[:8].flip(0))
            with pytest.raises(ValueError, match="one output"):
                reader.lookup_device(("0", "0"), pair.npu(), outs[:1])

        ids = torch.arange(512, device="npu").remainder(5).reshape(-1, 1)
        output = torch.empty((512, 1, 3), dtype=torch.uint8, device="npu")
        reader.lookup(["a"], ids, output)
        np.testing.assert_array_equal(
            output.cpu().numpy(), ROWS["a"][ids.cpu().numpy()]
        )


def _check_graph(reader, ids, scales, reference):
    from unittest.mock import patch

    import torch

    decoded = torch.empty((*ids.shape, 256), device="npu", dtype=torch.bfloat16)
    with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
        with pytest.raises(RuntimeError, match="allow_graph"):
            reader.lookup_device("0", ids, decoded, scales=scales)
        with pytest.raises(RuntimeError, match="Warm up"):
            reader.lookup_device("0", ids, decoded, scales=scales, allow_graph=True)

    stream = torch.npu.current_stream()
    reader.lookup_device("0", ids, decoded, scales=scales, allow_graph=True)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
        reader.lookup_device("0", ids, decoded, scales=scales, allow_graph=True)
    for row in (0, 8, 2):
        ids.fill_(row)
        graph.replay()
        torch.testing.assert_close(
            decoded.cpu(), reference[row].expand(decoded.shape), rtol=0, atol=0
        )
    stream.synchronize()


def _serve(url, ready, stop):
    from mooncake import _engram_memory

    _engram_memory.start_server(url)
    try:
        ready.set()
        stop.wait(300)
    finally:
        _engram_memory.stop_server()


@pytest.mark.skipif(
    not os.getenv("ENGRAM_ME_TEST_CONFIG"), reason="needs two Ascend devices"
)
def test_two_npu_late_join():
    import torch_npu

    path = Path(os.environ["ENGRAM_ME_TEST_CONFIG"])
    config = json.loads(path.read_text())["memory_engine"]
    torch_npu.npu.set_device(0)
    ctx = multiprocessing.get_context("spawn")
    ready, stop = ctx.Event(), ctx.Event()
    url = config["server_url"]
    server = ctx.Process(target=_serve, args=(url, ready, stop))
    server.start()
    try:
        assert ready.wait(30)
        with EngramStore(
            tables=DEVICE_TABLES,
            config=EngramStoreConfig(
                backend="memfabric",
                memory_engine_config=config,
                group_size=1,
                shard_id=0,
                max_lookup_rows=512,
            ),
        ) as owner:
            owner.publish_shard({**ROWS, "0": DEVICE_ROWS})
            reader = multiprocessing.get_context("spawn").Process(
                target=_hardware_reader, args=(config,)
            )
            reader.start()
            reader.join(timeout=180)
            if reader.is_alive():
                reader.terminate()
                reader.join(timeout=10)
                pytest.fail("Reader did not finish")
            assert reader.exitcode == 0
    finally:
        stop.set()
        server.join(30)
        if server.is_alive():
            server.terminate()
            server.join(10)
        assert server.exitcode == 0
