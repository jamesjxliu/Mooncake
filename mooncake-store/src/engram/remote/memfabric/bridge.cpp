#include <acl/acl.h>
#include <nanobind/nanobind.h>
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
                  size_t bytes) {
        if (engine_ || bytes > (uint64_t{window} << 30) ||
            aclrtGetDevice(&device_) != ACL_SUCCESS)
            nb::detail::raise("Invalid BM session or device");
        MemoryEngineConfig config;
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
        if (bytes_) host_ = resolve(rank, bytes_);
        return rank;
    }

    uintptr_t resolve(uint32_t rank, size_t bytes) const {
        checkDevice();
        void *base = nullptr;
        check(engine_->GetGvaByRank(rank, MemoryEngineMemType::HOST, &base));
        const auto start = reinterpret_cast<uintptr_t>(base);
        if (!bytes || bytes - 1 > UINTPTR_MAX - start)
            nb::detail::raise("Invalid host table size");
        // Engram owners contribute one immutable DRAM slice. Check both
        // endpoints before handing a device pointer to an NPU graph.
        for (auto addr : {start, start + bytes - 1}) {
            auto *gva = reinterpret_cast<void *>(addr);
            void *device = nullptr;
            check(engine_->GetDeviceVa(gva, &device));
            if (device != gva)
                nb::detail::raise("Engram requires an identity device mapping");
        }
        return start;
    }

    void upload(size_t offset, uintptr_t source, size_t bytes) {
        checkDevice();
        if (!host_ || !source || offset > bytes_ || bytes > bytes_ - offset)
            nb::detail::raise("Invalid host table upload");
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
        std::vector<MemoryEngineCopyEntry> batch;
        batch.reserve(std::min(sources.size(), size_t{256}));
        for (size_t i = 0; i < sources.size(); ++i) {
            batch.push_back({reinterpret_cast<void *>(sources[i]),
                             reinterpret_cast<void *>(targets[i]), width});
            if (batch.size() == 256 || i + 1 == sources.size()) {
                check(engine_->BatchCopy(batch));
                batch.clear();
            }
        }
    }

    void close() {
        if (!engine_) return;
        checkDevice();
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
        .def("upload", &Session::upload)
        .def("read", &Session::read)
        .def("close", &Session::close);
}
}  // namespace mooncake
