// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include <torch/library.h>
#include <c10/util/Exception.h>
#include <cstdint>
#include <limits>
#include <set>
#include <vector>
#include <utility>

#ifdef VLLM_ASCEND_HAS_ACL_GRAPH_EDIT
#include <acl/acl_rt.h>
#include <dlfcn.h>
#include <cstring>
#endif

namespace vllm_ascend {
namespace {
#ifdef VLLM_ASCEND_HAS_ACL_GRAPH_EDIT
template <typename Function>
Function graph_api(const char* name)
{
    static void* const handle = dlopen("libacl_rt.so", RTLD_NOW | RTLD_LOCAL);
    TORCH_CHECK(handle != nullptr, "Cannot load CANN ACL graph APIs");
    auto function = reinterpret_cast<Function>(dlsym(handle, name));
    TORCH_CHECK(function != nullptr, "SuperKernel batched reset requires CANN API ", name);
    return function;
}

void check_acl(aclError error, const char* operation)
{
    TORCH_CHECK(error == ACL_SUCCESS, operation, " failed, ACL error ", error);
}

struct GraphTask {
    aclmdlRITask handle;
    aclmdlRITaskParams params{};
};
using GraphStreams = std::vector<std::vector<GraphTask>>;

GraphStreams get_tasks(aclmdlRI model)
{
    constexpr uint32_t MAX_GRAPH_STREAMS = 256;
    constexpr uint32_t MAX_STREAM_TASKS = 8192;
    uint32_t stream_count = MAX_GRAPH_STREAMS;
    std::vector<aclrtStream> streams(stream_count);
    check_acl(graph_api<decltype(&aclmdlRIGetStreams)>("aclmdlRIGetStreams")(
                  model, streams.data(), &stream_count), "aclmdlRIGetStreams");
    TORCH_CHECK(stream_count <= MAX_GRAPH_STREAMS, "Too many graph streams for batched reset");
    GraphStreams result;
    result.reserve(stream_count);
    for (uint32_t i = 0; i < stream_count; ++i) {
        uint32_t task_count = MAX_STREAM_TASKS;
        std::vector<aclmdlRITask> handles(task_count);
        check_acl(graph_api<decltype(&aclmdlRIGetTasksByStream)>("aclmdlRIGetTasksByStream")(
                      streams[i], handles.data(), &task_count), "aclmdlRIGetTasksByStream");
        TORCH_CHECK(task_count <= MAX_STREAM_TASKS, "Too many graph tasks for batched reset");
        auto& tasks = result.emplace_back();
        tasks.reserve(task_count);
        for (uint32_t j = 0; j < task_count; ++j) {
            auto& task = tasks.emplace_back();
            task.handle = handles[j];
            check_acl(graph_api<decltype(&aclmdlRITaskGetType)>("aclmdlRITaskGetType")(
                          task.handle, &task.params.type), "aclmdlRITaskGetType");
            // DEFAULT tasks are opaque and do not support parameter queries.
            if (task.params.type != ACL_MODEL_RI_TASK_DEFAULT) {
                check_acl(graph_api<decltype(&aclmdlRITaskGetParams)>("aclmdlRITaskGetParams")(
                              task.handle, &task.params), "aclmdlRITaskGetParams");
            }
        }
    }
    return result;
}

std::vector<const GraphTask*> tail_writes(const GraphStreams& streams)
{
    std::vector<const GraphTask*> result;
    size_t fused_kernels = 0;
    bool has_zero_write = false;
    for (const auto& tasks : streams) {
        std::vector<const GraphTask*> local;
        for (const auto& task : tasks) {
            const auto type = task.params.type;
            if (type == ACL_MODEL_RI_TASK_KERNEL) {
                char name[2048]{};
                check_acl(graph_api<decltype(&aclrtGetFunctionName)>("aclrtGetFunctionName")(
                              task.params.kernelTaskParams.funcHandle, sizeof(name), name),
                          "aclrtGetFunctionName");
                fused_kernels += std::strncmp(name, "sk_", 3) == 0;
            }
            if (type == ACL_MODEL_RI_TASK_VALUE_WRITE && task.params.valueWriteTaskParams.value == 0) {
                has_zero_write = true;
                local.push_back(&task);
            } else if (type != ACL_MODEL_RI_TASK_DEFAULT && type != ACL_MODEL_RI_TASK_EVENT_RESET) {
                // AIV graphs also clear flags between collectives. Only the
                // final run of zero writes can move after graph completion.
                local.clear();
            }
        }
        if (!local.empty()) {
            TORCH_CHECK(result.empty(), "SuperKernel zero writes span multiple streams");
            result = std::move(local);
        }
    }
    TORCH_CHECK(!has_zero_write || !result.empty(),
                "SuperKernel zero writes are interleaved with executable tasks and have no batchable tail");
    TORCH_CHECK(result.empty() || fused_kernels > 0,
                "Batched reset requires an optimized SuperKernel graph");
    return result;
}

std::vector<int64_t> write_offsets(const std::vector<const GraphTask*>& writes, int64_t base)
{
    TORCH_CHECK(base > 0 && base % alignof(int64_t) == 0, "Invalid NPU base address for batched reset");
    std::vector<int64_t> offsets;
    offsets.reserve(writes.size());
    std::set<uintptr_t> addresses;
    for (const auto* task : writes) {
        const auto address = reinterpret_cast<uintptr_t>(task->params.valueWriteTaskParams.devAddr);
        TORCH_CHECK(address > 0 && address <= static_cast<uintptr_t>(std::numeric_limits<int64_t>::max())
                    && address % alignof(int64_t) == 0, "Invalid aligned SuperKernel reset address");
        TORCH_CHECK(addresses.insert(address).second, "Duplicate SuperKernel tail reset address");
        offsets.push_back((static_cast<int64_t>(address) - base) / static_cast<int64_t>(sizeof(int64_t)));
    }
    return offsets;
}
#endif
}  // namespace

int64_t get_captured_super_kernel_graph(int64_t stream)
{
#ifdef VLLM_ASCEND_HAS_ACL_GRAPH_EDIT
    aclmdlRI model = nullptr;
    aclmdlRICaptureStatus status{};
    check_acl(graph_api<decltype(&aclmdlRICaptureGetInfo)>("aclmdlRICaptureGetInfo")(
                  reinterpret_cast<aclrtStream>(stream), &status, &model), "aclmdlRICaptureGetInfo");
    TORCH_CHECK(status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE && model != nullptr,
                "Query the SuperKernel graph handle during active capture");
    return reinterpret_cast<int64_t>(model);
#else
    TORCH_CHECK(false, "Rebuild vllm-ascend with CANN ACL graph editing headers to enable batched reset");
#endif
}

std::vector<int64_t> get_super_kernel_tail_reset_offsets(int64_t graph, int64_t base)
{
#ifdef VLLM_ASCEND_HAS_ACL_GRAPH_EDIT
    TORCH_CHECK(graph != 0, "Invalid SuperKernel graph handle");
    const auto tasks = get_tasks(reinterpret_cast<aclmdlRI>(graph));
    return write_offsets(tail_writes(tasks), base);
#else
    TORCH_CHECK(false, "CANN ACL graph editing is unavailable in this vllm-ascend build");
#endif
}

int64_t disable_super_kernel_tail_resets(int64_t graph, int64_t base, const std::vector<int64_t>& offsets)
{
#ifdef VLLM_ASCEND_HAS_ACL_GRAPH_EDIT
    TORCH_CHECK(graph != 0 && !offsets.empty(), "Invalid SuperKernel tail reset plan");
    const auto model = reinterpret_cast<aclmdlRI>(graph);
    const auto tasks = get_tasks(model);
    const auto writes = tail_writes(tasks);
    TORCH_CHECK(write_offsets(writes, base) == offsets, "SuperKernel graph changed during reset preparation");
    // The caller allocates and compiles the replacement before mutation.
    // Any error aborts capture so a partially edited graph cannot replay.
    for (const auto* task : writes) {
        check_acl(graph_api<decltype(&aclmdlRITaskDisable)>("aclmdlRITaskDisable")(task->handle),
                  "aclmdlRITaskDisable");
    }
    check_acl(graph_api<decltype(&aclmdlRIUpdate)>("aclmdlRIUpdate")(model), "aclmdlRIUpdate");
    return writes.size();
#else
    TORCH_CHECK(false, "CANN ACL graph editing is unavailable in this vllm-ascend build");
#endif
}
}  // namespace vllm_ascend

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def("get_captured_super_kernel_graph(int stream) -> int",
            &vllm_ascend::get_captured_super_kernel_graph);
    ops.def("get_super_kernel_tail_reset_offsets(int graph, int base) -> int[]",
            &vllm_ascend::get_super_kernel_tail_reset_offsets);
    ops.def("disable_super_kernel_tail_resets(int graph, int base, int[] offsets) -> int",
            &vllm_ascend::disable_super_kernel_tail_resets);
}
