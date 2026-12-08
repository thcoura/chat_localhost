#include "batch-copy.cuh"
#include "input-pack.cuh"
#include "common.cuh"
#include "ggml-cpp.h"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"

#include <climits>
#include <cstring>
#include <mutex>
#include <unordered_map>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct ggml_cuda_batch_copy_descriptor {
    const unsigned char * src;
    unsigned char * dst;
    size_t size;
};

static __global__ void ggml_cuda_batch_copy_kernel(const ggml_cuda_batch_copy_descriptor * copies, size_t count) {
    // Blocks along y cooperate on each descriptor.
    const size_t index = blockIdx.x;
    if (index >= count) {
        return;
    }
    const size_t first = (size_t) blockIdx.y * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.y * blockDim.x;
    const auto copy = copies[index];
    // Use 16-, 8-, 4-, or 2-byte copies when both pointers meet that alignment; threads copy separate chunks.
    const uintptr_t alignment = (uintptr_t) copy.src | (uintptr_t) copy.dst;
    size_t tail = 0;
    if (alignment % 16 == 0) {
        for (size_t i = first; i < copy.size / 16; i += stride) {
            ggml_cuda_memcpy_1<16>(copy.dst + 16*i, copy.src + 16*i);
        }
        tail = copy.size / 16 * 16;
    } else if (alignment % 8 == 0) {
        for (size_t i = first; i < copy.size / 8; i += stride) {
            ggml_cuda_memcpy_1<8>(copy.dst + 8*i, copy.src + 8*i);
        }
        tail = copy.size / 8 * 8;
    } else if (alignment % 4 == 0) {
        for (size_t i = first; i < copy.size / 4; i += stride) {
            ggml_cuda_memcpy_1<4>(copy.dst + 4*i, copy.src + 4*i);
        }
        tail = copy.size / 4 * 4;
    } else if (alignment % 2 == 0) {
        for (size_t i = first; i < copy.size / 2; i += stride) {
            ggml_cuda_memcpy_1<2>(copy.dst + 2*i, copy.src + 2*i);
        }
        tail = copy.size / 2 * 2;
    }
    // Copy trailing bytes, or the entire range when no wider alignment is available.
    for (size_t i = tail + first; i < copy.size; i += stride) {
        ggml_cuda_memcpy_1<1>(copy.dst + i, copy.src + i);
    }
}

struct ggml_cuda_batch_copy_mapping {
    void * host = nullptr;
    unsigned char * device = nullptr;

    ggml_cuda_batch_copy_mapping(void * host, size_t size) {
        const cudaError_t err = cudaHostRegister(host, size, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
            return;
        }
        this->host = host;
        if (cudaHostGetDevicePointer((void **) &device, host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            device = nullptr;
            return;
        }
    }

    ggml_cuda_batch_copy_mapping(const ggml_cuda_batch_copy_mapping &) = delete;
    ggml_cuda_batch_copy_mapping & operator=(const ggml_cuda_batch_copy_mapping &) = delete;

    ~ggml_cuda_batch_copy_mapping() {
        if (host) {
            // Release only the registration acquired by this object.
            CUDA_CHECK(cudaHostUnregister(host));
        }
    }
};
#endif

static bool ggml_cuda_copy_tensor_n(int device, cudaMemcpyKind direction,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    GGML_UNUSED(direction);
    GGML_UNUSED(tensors);
    GGML_UNUSED(data);
    GGML_UNUSED(offsets);
    GGML_UNUSED(sizes);
    GGML_UNUSED(n_tensors);
    return false;
#else
    const bool to_host = direction == cudaMemcpyDeviceToHost;
    // Provisional dispatch values based on experiments.
    constexpr size_t min_batch_reads = 128;
    constexpr size_t max_kernel_read_bytes = 128 * 1024;
    // Collect destination ranges; repeated sources are allowed.
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    ranges.reserve(n_tensors);
    size_t payload_bytes = 0;
    uintptr_t begin = UINTPTR_MAX;
    uintptr_t end = 0;
    // Number of non-empty reads whose size is at most max_kernel_read_bytes.
    size_t n_reads_small = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        const uintptr_t address = (uintptr_t) data[i];
        GGML_ASSERT(address <= UINTPTR_MAX - sizes[i]);
        GGML_ASSERT(payload_bytes <= SIZE_MAX - sizes[i]);
        payload_bytes += sizes[i];
        n_reads_small += sizes[i] <= max_kernel_read_bytes;
        begin = std::min(begin, address);
        end = std::max(end, address + sizes[i]);
        const uintptr_t destination = to_host ? address : (uintptr_t) tensors[i]->data + offsets[i];
        GGML_ASSERT(destination <= UINTPTR_MAX - sizes[i]);
        ranges.emplace_back(destination, destination + sizes[i]);
    }
    if (ranges.empty()) {
        return true;
    }
    // Total number of non-empty reads.
    const size_t n_reads = ranges.size();
    if (n_reads > SIZE_MAX / sizeof(ggml_cuda_batch_copy_descriptor) || n_reads > INT_MAX) {
        return false;
    }
    if (n_reads < 2 || (n_reads < min_batch_reads && n_reads_small == n_reads)) {
        return false;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        // Preserve the ordered copy path when destinations overlap.
        if (ranges[i].first < ranges[i - 1].second) {
            return false;
        }
    }
    // Limit gaps in the CPU span without underflow when sources overlap.
    if (end - begin > payload_bytes && end - begin - payload_bytes > payload_bytes) {
        return false;
    }
    // Register and map the CPU span for direct kernel access.
    ggml_cuda_batch_copy_mapping mapping((void *) begin, end - begin);
    if (!mapping.host) {
        return false;
    }
    // Reads selected for the kernel; zero means all reads use DMA.
    size_t n_reads_kernel = mapping.device && n_reads_small >= min_batch_reads ? n_reads_small : 0;
    // Keep descriptor storage alive until the final stream synchronization.
    constexpr size_t max_batch_descriptors = 128 * 1024;
    const size_t bytes = std::min(n_reads_kernel, max_batch_descriptors) * sizeof(ggml_cuda_batch_copy_descriptor);
    ggml_backend_buffer_ptr descriptors(n_reads_kernel ? ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), bytes) : nullptr);
    if (!descriptors) {
        n_reads_kernel = 0;
    }
    const auto host_type = ggml_backend_cuda_host_buffer_type();
    ggml_backend_buffer_ptr host_descriptors(n_reads_kernel ? ggml_backend_buft_alloc_buffer(host_type, bytes) : nullptr);
    if (!host_descriptors || ggml_backend_buffer_get_type(host_descriptors.get()) != host_type) {
        n_reads_kernel = 0;
    }
    if (n_reads_kernel) {
        auto * copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(host_descriptors.get()));
        auto * device_copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(descriptors.get()));
        const int threads = 256;
        const size_t nsm = ggml_cuda_info().devices[device].nsm;
        size_t i = 0;
        for (size_t first = 0; first < n_reads_kernel; first += max_batch_descriptors) {
            const size_t n_batch = std::min(n_reads_kernel - first, max_batch_descriptors);
            size_t count = 0;
            for (; i < n_tensors && count < n_batch; ++i) {
                if (sizes[i] == 0 || sizes[i] > max_kernel_read_bytes) {
                    continue;
                }
                auto * host = mapping.device + ((uintptr_t) data[i] - begin);
                auto * tensor = (unsigned char *) tensors[i]->data + offsets[i];
                copies[count++] = {to_host ? tensor : host, to_host ? host : tensor, sizes[i]};
            }
            const size_t blocks_per_copy = std::min<size_t>(UINT16_MAX, std::max<size_t>(1, (nsm + n_batch - 1) / n_batch));
            const dim3 blocks((unsigned int) n_batch, (unsigned int) blocks_per_copy);
            // Stream ordering keeps each kernel ahead of the next descriptor overwrite.
            CUDA_CHECK(cudaMemcpyAsync(device_copies, copies, n_batch * sizeof(copies[0]), cudaMemcpyHostToDevice, cudaStreamPerThread));
            ggml_cuda_batch_copy_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(device_copies, n_batch);
            CUDA_CHECK(cudaGetLastError());
            if (first + n_batch < n_reads_kernel) {
                // Wait before refilling the pinned host descriptor buffer.
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            }
        }
    }
    // Keep the CPU span pinned for DMA too; overlapping destinations already declined above.
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] && (!n_reads_kernel || sizes[i] > max_kernel_read_bytes)) {
            void * host = const_cast<void *>(data[i]);
            void * tensor = (char *) tensors[i]->data + offsets[i];
            CUDA_CHECK(cudaMemcpyAsync(to_host ? host : tensor, to_host ? tensor : host, sizes[i], direction, cudaStreamPerThread));
        }
    }
    // Wait for transfers before releasing the CPU mapping and descriptor buffers.
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
#endif
}

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyDeviceToHost, tensors, data, offsets, sizes, n_tensors);
}

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyHostToDevice, tensors, data, offsets, sizes, n_tensors);
}

// GGML_SCHED_INPUT_PACK (input-pack.cuh): small host inputs of a graph in one kernel per device

#define GGML_CUDA_INPUT_PACK_SLOTS      8
#define GGML_CUDA_INPUT_PACK_SLOT_BYTES (64*1024)

struct ggml_cuda_input_pack_desc {
    unsigned char * dst;
    unsigned int    off;  // byte offset of the source in the slot
    unsigned int    size;
};

struct ggml_cuda_input_pack_args {
    const unsigned char *     src;  // the slot, device view of the mapped host ring
    int                       n;
    ggml_cuda_input_pack_desc d[GGML_CUDA_INPUT_PACK_MAX_N];
};

// one block per input; the sources sit 16-byte aligned in the slot, each input is copied byte for byte
static __global__ void ggml_cuda_input_pack_kernel(const ggml_cuda_input_pack_args a) {
    const int i = blockIdx.x;
    if (i >= a.n) {
        return;
    }
    const ggml_cuda_input_pack_desc d = a.d[i];
    const unsigned char * s = a.src + d.off;
    unsigned char       * t = d.dst;
    unsigned int tail = 0;
    if ((((uintptr_t) s | (uintptr_t) t) % 16) == 0) {
        for (unsigned int k = threadIdx.x; k < d.size/16; k += blockDim.x) {
            ((int4 *) t)[k] = ((const int4 *) s)[k];
        }
        tail = d.size/16*16;
    } else if ((((uintptr_t) s | (uintptr_t) t) % 4) == 0) {
        for (unsigned int k = threadIdx.x; k < d.size/4; k += blockDim.x) {
            ((int *) t)[k] = ((const int *) s)[k];
        }
        tail = d.size/4*4;
    }
    for (unsigned int k = tail + threadIdx.x; k < d.size; k += blockDim.x) {
        t[k] = s[k];
    }
}

struct ggml_cuda_input_pack_ring {
    int           device = -1;
    char        * host   = nullptr;  // cudaHostAlloc, mapped and portable
    char        * dev    = nullptr;  // its device address
    cudaEvent_t   ev[GGML_CUDA_INPUT_PACK_SLOTS] = {};
    bool          recorded[GGML_CUDA_INPUT_PACK_SLOTS] = {};
    int           next   = 0;
};

// one ring per CUDA backend context (each has its own streams); kept until the process ends
static ggml_cuda_input_pack_ring * ggml_cuda_input_pack_get_ring(const ggml_backend_cuda_context * ctx) {
    static std::mutex mtx;
    static std::unordered_map<const void *, ggml_cuda_input_pack_ring *> rings;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = rings.find(ctx);
    if (it != rings.end() && it->second != nullptr && it->second->device == ctx->device) {
        return it->second;
    }
    // a context freed and another one allocated at the same address on another device: a new ring (the old one leaks)
    ggml_cuda_set_device(ctx->device);
    auto * r = new ggml_cuda_input_pack_ring();
    r->device = ctx->device;
    if (cudaHostAlloc((void **) &r->host, (size_t) GGML_CUDA_INPUT_PACK_SLOTS*GGML_CUDA_INPUT_PACK_SLOT_BYTES,
            cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        delete r;
        rings[ctx] = nullptr;
        GGML_LOG_WARN("%s: no pinned ring for device %d, GGML_SCHED_INPUT_PACK falls back to per-tensor copies\n", __func__, ctx->device);
        return nullptr;
    }
    if (cudaHostGetDevicePointer((void **) &r->dev, r->host, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        CUDA_CHECK(cudaFreeHost(r->host));
        delete r;
        rings[ctx] = nullptr;
        return nullptr;
    }
    for (int s = 0; s < GGML_CUDA_INPUT_PACK_SLOTS; ++s) {
        CUDA_CHECK(cudaEventCreateWithFlags(&r->ev[s], cudaEventDisableTiming));
    }
    rings[ctx] = r;
    return r;
}

bool ggml_backend_cuda_set_tensors_packed(ggml_backend_t backend, void * const * dsts, const void * const * srcs,
        const size_t * sizes, size_t n, bool dry_run) {
    if (backend == nullptr || !ggml_backend_is_cuda(backend) || n == 0 || n > GGML_CUDA_INPUT_PACK_MAX_N) {
        return false;
    }
    size_t total = 0;
    for (size_t i = 0; i < n; ++i) {
        if (sizes[i] == 0 || sizes[i] > GGML_CUDA_INPUT_PACK_MAX_BYTES || dsts[i] == nullptr || srcs[i] == nullptr) {
            return false;
        }
        total += GGML_PAD(sizes[i], 16);
    }
    if (total > GGML_CUDA_INPUT_PACK_SLOT_BYTES) {
        return false;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_input_pack_ring * r = ggml_cuda_input_pack_get_ring(ctx);
    if (r == nullptr) {
        return false;
    }
    if (dry_run) {
        return true;
    }

    ggml_cuda_set_device(ctx->device);
    const int s = r->next;
    r->next = (s + 1) % GGML_CUDA_INPUT_PACK_SLOTS;
    if (r->recorded[s]) {
        // the kernel that read this slot before
        CUDA_CHECK(cudaEventSynchronize(r->ev[s]));
    }
    char * h = r->host + (size_t) s*GGML_CUDA_INPUT_PACK_SLOT_BYTES;
    ggml_cuda_input_pack_args args;
    args.src = (const unsigned char *) (r->dev + (size_t) s*GGML_CUDA_INPUT_PACK_SLOT_BYTES);
    args.n   = (int) n;
    size_t off = 0;
    for (size_t i = 0; i < n; ++i) {
        memcpy(h + off, srcs[i], sizes[i]);
        args.d[i].dst  = (unsigned char *) dsts[i];
        args.d[i].off  = (unsigned int) off;
        args.d[i].size = (unsigned int) sizes[i];
        off += GGML_PAD(sizes[i], 16);
    }
    for (size_t i = n; i < GGML_CUDA_INPUT_PACK_MAX_N; ++i) {
        args.d[i] = { nullptr, 0, 0 };
    }
    cudaStream_t stream = ctx->stream();
    ggml_cuda_input_pack_kernel<<<(unsigned int) n, 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(r->ev[s], stream));
    r->recorded[s] = true;
    return true;
}
