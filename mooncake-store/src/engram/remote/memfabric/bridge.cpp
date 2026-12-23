#include <acl/acl.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "memory_engine.h"

namespace mooncake {
namespace {
namespace nb = nanobind;

void check(const Status &status) {
    if (!status.ok()) nb::detail::raise("%s", status.ToString().c_str());
}

class Session {
   public:
    uint32_t join(const std::string &url, uint16_t world, uint32_t window,
                  size_t bytes, const std::string &protocol) {
        if (engine_ || bytes > (uint64_t{window} << 30) ||
            aclrtGetDevice(&device_) != ACL_SUCCESS)
            nb::detail::raise("Invalid BM session or device");
        MemoryEngineConfig config;
        if (protocol == "device_urma") {
            config.transport = MemoryEngineTransport::DEVICE_URMA;
        } else if (protocol == "device_rdma") {
            config.transport = MemoryEngineTransport::DEVICE_RDMA;
        } else if (protocol != "device_sdma") {
            nb::detail::raise("Unknown Engram transport");
        }
        transport_ = config.transport;
        config.standalone = transport_ != MemoryEngineTransport::DEVICE_SDMA;
        config.storeUrl = url;
        config.worldSize = world;
        config.deviceId = device_;
        config.maxHostMemSizeGiB = window;
        config.hostMemSizeGiB = (bytes + (1ULL << 30) - 1) >> 30;
        config.maxDeviceMemSizeGiB = 0;
        check(MemoryEngine::Create(config, engine_));
        check(engine_->Join());
        bytes_ = bytes;
        const auto rank = engine_->GetLocalRank();
        if (bytes_) {
            host_ = resolve(rank, bytes_);
            if (!config.standalone) host_ = deviceBase(host_, bytes_);
        }
        return rank;
    }

    uintptr_t resolve(uint32_t rank, size_t bytes) const {
        checkDevice();
        void *base = nullptr;
        check(engine_->GetGvaByRank(rank, MemoryEngineMemType::HOST, &base));
        const auto start = reinterpret_cast<uintptr_t>(base);
        if (!bytes || bytes - 1 > UINTPTR_MAX - start)
            nb::detail::raise("Invalid host table size");
        return start;
    }

    // BatchCopy uses global addresses.
    uintptr_t deviceBase(uintptr_t start, size_t bytes) const {
        checkDevice();
        auto translate = [&](uintptr_t addr) {
            void *device = nullptr;
            check(
                engine_->GetDeviceVa(reinterpret_cast<void *>(addr), &device));
            return reinterpret_cast<uintptr_t>(device);
        };
        const auto base = translate(start);
        if (translate(start + bytes - 1) - base != bytes - 1)
            nb::detail::raise("Non-contiguous SDMA mapping");
        return base;
    }

    nb::ndarray<nb::pytorch, uint8_t, nb::device::cpu> hostBuffer() {
        if (!host_ || transport_ == MemoryEngineTransport::DEVICE_SDMA)
            nb::detail::raise("Expected a standalone DRAM provider");
        return {reinterpret_cast<uint8_t *>(host_), {bytes_}, nb::find(this)};
    }

    void upload(size_t offset, uintptr_t source, size_t bytes) {
        checkDevice();
        if (!host_ || transport_ != MemoryEngineTransport::DEVICE_SDMA ||
            !source || offset > bytes_ || bytes > bytes_ - offset)
            nb::detail::raise("Invalid SDMA table upload");
        while (bytes) {
            const auto chunk = std::min(bytes, size_t{64} << 20);
            const auto ret =
                aclrtMemcpy(reinterpret_cast<void *>(host_ + offset), chunk,
                            reinterpret_cast<void *>(source), chunk,
                            ACL_MEMCPY_HOST_TO_DEVICE);
            if (ret) nb::detail::raise("BM upload error %d", ret);
            bytes -= chunk;
            source += chunk;
            offset += chunk;
        }
    }

    void read(const std::vector<uintptr_t> &sources,
              const std::vector<uintptr_t> &targets, size_t width) {
        checkDevice();
        if (sources.size() != targets.size())
            nb::detail::raise("Invalid row batch");
        if (sources.empty()) return;
        // A strided output is one allocation. Register its span once for
        // synchronous RDMA/URMA copies.
        void *base = nullptr;
        if (transport_ != MemoryEngineTransport::DEVICE_SDMA) {
            auto bounds = std::minmax_element(targets.begin(), targets.end());
            base = reinterpret_cast<void *>(*bounds.first);
            check(engine_->RegisterMemory(
                base, *bounds.second - *bounds.first + width));
        }
        std::vector<MemoryEngineCopyEntry> batch;
        batch.reserve(std::min(sources.size(), size_t{256}));
        for (size_t i = 0; i < sources.size(); ++i) {
            batch.push_back({reinterpret_cast<void *>(sources[i]),
                             reinterpret_cast<void *>(targets[i]), width});
            if (batch.size() == 256 || i + 1 == sources.size()) {
                auto status = engine_->BatchCopy(batch);
                if (!status.ok()) {
                    if (base) engine_->UnregisterMemory(base);
                    check(status);
                }
                batch.clear();
            }
        }
        if (base) check(engine_->UnregisterMemory(base));
    }

    void prepare(uintptr_t dst, size_t capacity) {
        checkDevice();
        check(engine_->RegisterMemory(reinterpret_cast<void *>(dst), capacity));
        registered_ = dst;
        capacity_ = capacity / rowBytes;
    }

    // Standalone proxies read provider DRAM into registered local HBM.
    void readRows(const std::vector<uintptr_t> &bases,
                  const std::vector<uint64_t> &rows,
                  nb::ndarray<nb::numpy, const int64_t, nb::device::cpu,
                              nb::c_contig, nb::ndim<3>>
                      ids) {
        checkDevice();
        if (!registered_ || ids.size() > capacity_ ||
            ids.shape(0) != bases.size() || rows.size() != bases.size())
            nb::detail::raise("Invalid row workspace");
        std::vector<MemoryEngineCopyEntry> batch;
        batch.reserve(std::min(ids.size(), size_t{256}));
        // Table-major IDs keep each layer's destination contiguous. Continue
        // the same BM batch across table boundaries, including short decodes.
        const auto count = ids.shape(1) * ids.shape(2);
        for (size_t layer = 0; layer < bases.size(); ++layer) {
            for (size_t j = 0; j < count; ++j) {
                const size_t i = layer * count + j;
                const auto id = static_cast<uint64_t>(ids.data()[i]);
                if (id >= rows[layer]) continue;
                batch.push_back(
                    {reinterpret_cast<void *>(bases[layer] + id * rowBytes),
                     reinterpret_cast<void *>(registered_ + i * rowBytes),
                     rowBytes});
                if (batch.size() == 256) {
                    check(engine_->BatchCopy(batch));
                    batch.clear();
                }
            }
        }
        if (!batch.empty()) check(engine_->BatchCopy(batch));
    }

    void close() {
        if (!engine_) return;
        checkDevice();
        if (registered_) {
            check(engine_->UnregisterMemory(
                reinterpret_cast<void *>(registered_)));
            registered_ = 0;
        }
        check(engine_->Leave());
        engine_.reset();
        bytes_ = host_ = 0;
    }

   private:
    void checkDevice() const {
        int32_t current = -1;
        if (!engine_ || aclrtGetDevice(&current) || current != device_)
            nb::detail::raise("Select the joined BM device");
    }
    static constexpr size_t rowBytes = 256;
    MemoryEngineTransport transport_ = MemoryEngineTransport::DEVICE_SDMA;
    size_t capacity_ = 0;
    uintptr_t registered_ = 0;
    int32_t device_ = -1;
    uintptr_t host_ = 0;
    size_t bytes_ = 0;
    std::unique_ptr<MemoryEngine> engine_;
};
}  // namespace

NB_MODULE(_engram_memory, module) {
    module.def("start_server", [](const std::string &url) {
        check(MemoryEngineServer::Instance().Start(url));
    });
    module.def("stop_server", [] { MemoryEngineServer::Instance().Stop(); });
    nb::class_<Session>(module, "Session")
        .def(nb::init<>())
        .def("join", &Session::join)
        .def("resolve", &Session::resolve)
        .def("device_base", &Session::deviceBase)
        .def("upload", &Session::upload)
        .def("host_buffer", &Session::hostBuffer)
        .def("read", &Session::read)
        .def("prepare", &Session::prepare)
        .def("read_rows", &Session::readRows)
        .def("close", &Session::close);
}
}  // namespace mooncake
