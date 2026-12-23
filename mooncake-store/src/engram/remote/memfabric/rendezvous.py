"""One TCP connection per reader pins a published shard until BM leave."""

import contextlib
import json
import socket
import socketserver
import threading


def endpoints(values, count):
    if not isinstance(values, list) or len(values) != count:
        raise ValueError("Expected one owner_endpoints entry per shard")
    addresses = []
    for value in values:
        host, _, port = value.rpartition(":")
        if not host or not port.isdecimal() or not 0 < int(port) < 65536:
            raise ValueError("Expected an owner endpoint of the form host:port")
        addresses.append((host, int(port)))
    if len(set(addresses)) != count:
        raise ValueError("Duplicate owner endpoint")
    return addresses


class _Reader(socketserver.BaseRequestHandler):
    def handle(self):
        owner = self.server
        with owner.lock:
            if owner.draining:
                return
            owner.readers += 1
        try:
            self.request.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            self.request.sendall(owner.manifest)
            self.request.recv(1)  # EOF after the reader leaves BM.
        except OSError:
            pass  # A disconnected reader releases its lease too.
        finally:
            with owner.lock:
                owner.readers -= 1


class Publisher(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, address, identity, shard, rank):
        self.manifest = json.dumps([identity, shard, rank]).encode() + b"\n"
        self.readers = 0
        self.draining = False
        self.lock = threading.Lock()
        super().__init__(address, _Reader)
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()

    def close(self):
        with self.lock:
            if self.readers:
                raise RuntimeError("Close readers before the owner")
            self.draining = True
        self.shutdown()
        self.server_close()


@contextlib.contextmanager
def attach(address, identity, shard, world, timeout):
    with socket.create_connection(address, timeout=timeout) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        try:
            with sock.makefile("rb") as stream:
                record = json.loads(stream.readline(256))
            if (
                not isinstance(record, list)
                or len(record) != 3
                or record[:2] != [identity, shard]
                or type(record[2]) is not int
                or not 0 <= record[2] < world
            ):
                raise ValueError(
                    f"Incompatible MemoryEngine manifest for shard {shard}"
                )
            yield sock, record[2]
        finally:
            # Wait for the server to drop this reader before returning to the caller.
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_WR)
                sock.recv(1)
