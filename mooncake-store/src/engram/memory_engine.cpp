#include <acl/acl.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "memory_engine_client.h"
#include "memory_engine_server.h"
#include "tent/common/config.h"

namespace mooncake::tent {
namespace {
namespace nb = nanobind;

constexpr size_t kWorkspaceBytes = 1ULL << 30;
constexpr size_t kUploadChunkBytes = 64ULL << 20;

void check(const Status &status) {
    if (!status.ok()) nb::detail::raise("%s", status.ToString().c_str());
}

void checkAcl(aclError code) {
    if (code != ACL_SUCCESS)
        nb::detail::raise("Engram MemoryEngine ACL error %d", code);
}

class Session {
   public:
    void join(const std::string &path) {
        if (engine_) nb::detail::raise("MemoryEngine already active");
        checkAcl(aclrtGetDevice(&device_));
        Config config;
        check(config.loadFile(path));
        const auto limit = config.get(
            "transports/memfabric/gva/max_pending_copies", int64_t{256});
        if (limit < 1) nb::detail::raise("Invalid MemoryEngine batch limit");
        batch_limit_ = static_cast<size_t>(limit);
        check(MemoryEngine::Create(config, &engine_));
        check(engine_->Join());
    }

    void validateMapping(uintptr_t base, size_t bytes) const {
        checkDevice();
        check(engine_->ValidateDeviceMapping(
            reinterpret_cast<const void *>(base), bytes));
    }

    uintptr_t allocateHost(size_t size) {
        checkDevice();
        if (host_) nb::detail::raise("Host shard already allocated");
        ensureWorkspace();
        void *base = nullptr;
        check(engine_->Allocate(size, MemoryEngineMemType::Host, &base));
        host_ = static_cast<uint8_t *>(base);
        size_ = size;
        return reinterpret_cast<uintptr_t>(base);
    }

    void upload(size_t offset, uintptr_t source, size_t bytes) {
        checkDevice();
        if (!host_ || !source || offset > size_ || bytes > size_ - offset)
            nb::detail::raise("Invalid Host shard upload");
        while (bytes) {
            const size_t chunk = std::min(bytes, kUploadChunkBytes);
            checkAcl(aclrtMemcpy(workspace_, chunk,
                                 reinterpret_cast<const void *>(source), chunk,
                                 ACL_MEMCPY_HOST_TO_DEVICE));
            copy({{workspace_, host_ + offset, chunk}});
            source += chunk;
            offset += chunk;
            bytes -= chunk;
        }
    }

    void read(const std::vector<uintptr_t> &sources,
              const std::vector<uintptr_t> &destinations, size_t width) {
        checkDevice();
        if (!width || width > kWorkspaceBytes ||
            sources.size() != destinations.size())
            nb::detail::raise("Invalid Engram row batch");
        ensureWorkspace();
        const auto limit = std::min(batch_limit_, kWorkspaceBytes / width);
        std::vector<MemoryEngineCopyEntry> entries;
        for (size_t start = 0; start < sources.size();) {
            const auto count = std::min(limit, sources.size() - start);
            entries.clear();
            for (size_t index = 0; index < count; ++index) {
                entries.push_back(
                    {reinterpret_cast<const void *>(sources[start + index]),
                     workspace_ + index * width, width});
            }
            copy(entries);
            for (size_t index = 0; index < count;) {
                const auto target = destinations[start + index];
                size_t end = index + 1;
                while (end < count && destinations[start + end] ==
                                          target + (end - index) * width)
                    ++end;
                const auto bytes = (end - index) * width;
                checkAcl(aclrtMemcpy(reinterpret_cast<void *>(target), bytes,
                                     workspace_ + index * width, bytes,
                                     ACL_MEMCPY_DEVICE_TO_DEVICE));
                index = end;
            }
            start += count;
        }
    }

    void close() {
        if (!engine_) return;
        checkDevice();
        check(engine_->Leave());
        engine_.reset();
        workspace_ = nullptr;
        host_ = nullptr;
    }

   private:
    void checkDevice() const {
        int32_t current = -1;
        checkAcl(aclrtGetDevice(&current));
        if (!engine_ || current != device_)
            nb::detail::raise("Select the joined MemoryEngine NPU");
    }

    void ensureWorkspace() {
        if (workspace_) return;
        void *workspace = nullptr;
        check(engine_->Allocate(kWorkspaceBytes, MemoryEngineMemType::Device,
                                &workspace));
        workspace_ = static_cast<uint8_t *>(workspace);
    }

    void copy(const std::vector<MemoryEngineCopyEntry> &entries) {
        std::vector<int32_t> results;
        check(engine_->BatchCopy(entries, &results));
        if (results.size() != entries.size())
            nb::detail::raise("Incomplete MemoryEngine copy results");
        for (size_t index = 0; index < results.size(); ++index) {
            if (results[index] !=
                static_cast<int32_t>(MemoryEngineCopyResult::Ok))
                nb::detail::raise("MemoryEngine copy entry %zu failed: %d",
                                  index, results[index]);
        }
    }

    int32_t device_ = -1;
    size_t batch_limit_ = 0;
    size_t size_ = 0;
    uint8_t *workspace_ = nullptr;
    uint8_t *host_ = nullptr;
    std::unique_ptr<MemoryEngine> engine_;
};
}  // namespace

NB_MODULE(_engram_memory, module) {
    module.def("start_server", [](const std::string &path) {
        Config config;
        check(config.loadFile(path));
        check(MemoryEngineServer::Instance().Start(config));
    });
    module.def("stop_server", [] { MemoryEngineServer::Instance().Stop(); });
    nb::class_<Session>(module, "Session")
        .def(nb::init<>())
        .def("join", &Session::join)
        .def("validate_mapping", &Session::validateMapping)
        .def("allocate_host", &Session::allocateHost)
        .def("upload", &Session::upload)
        .def("read", &Session::read)
        .def("close", &Session::close);
}
}  // namespace mooncake::tent
