#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <vector>
#include <cstdint>

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>

#define CHUNK_SIZE 8        // number of vectors for one chunk
#define DATA_BYTES 2        // input data type, 2 use bf16/fp16, 4 use fp32
#define PTYPE int2          // int4 for 16 Bytes, int2 for 8 Bytes

#if DATA_BYTES == 4
#define MYTPE uint32_t
#else
#define MYTPE uint16_t
#endif

#include "copy_kernel.cuh"


// gather copy keys, values and metadata in vector-level
void gather_copy_vectors(
    torch::Tensor& key_data,        // input, shape (groups, num_vectors, dim)
    torch::Tensor& key_buffer,      // output, shape (groups, buffer_size, dim)
    torch::Tensor& value_data,      // input, shape (groups, num_vectors, dim)
    torch::Tensor& value_buffer,    // output, shape (groups, buffer_size, dim)
    torch::Tensor& src_metadata,    // input, shape (groups, num_vectors)
    torch::Tensor& dst_metadata,    // output, shape (groups, buffer_size)
    
    torch::Tensor& data_offsets,    // input, shape (groups, index_size)

    int groups, 
    int data_length,                // num_vectors
    int buffer_length,              // buffer_size
    int index_size,                 // index_size
    int copy_start,                 // start vector index for copy
    int copy_num                    // number of vectors need to copy from data
) {
    const int blockSize = BLOCK_SIZE_CP;
    const int numBlocks = groups * SPLIT_FACTOR;
    const int maxSMBytes = copy_num * sizeof(int);

    PTYPE* key_data_ptr;
    PTYPE* key_buffer_ptr;
    PTYPE* value_data_ptr;
    PTYPE* value_buffer_ptr;
    MYTPE* src_metadata_ptr;
    MYTPE* dst_metadata_ptr;

    // Cast fp32/fp16 data pointers to int4(16 Bytes)
#if DATA_BYTES == 4
    key_data_ptr = reinterpret_cast<PTYPE*>(key_data.data_ptr<float>());
    key_buffer_ptr = reinterpret_cast<PTYPE*>(key_buffer.data_ptr<float>());
    value_data_ptr = reinterpret_cast<PTYPE*>(value_data.data_ptr<float>());
    value_buffer_ptr = reinterpret_cast<PTYPE*>(value_buffer.data_ptr<float>());
    src_metadata_ptr = reinterpret_cast<MYTPE*>(src_metadata.data_ptr<float>());
    dst_metadata_ptr = reinterpret_cast<MYTPE*>(dst_metadata.data_ptr<float>());
#else
    if (key_data.dtype() == torch::kFloat16) {     // fp16
        key_data_ptr = reinterpret_cast<PTYPE*>(key_data.data_ptr<at::Half>());
        key_buffer_ptr = reinterpret_cast<PTYPE*>(key_buffer.data_ptr<at::Half>());
        value_data_ptr = reinterpret_cast<PTYPE*>(value_data.data_ptr<at::Half>());
        value_buffer_ptr = reinterpret_cast<PTYPE*>(value_buffer.data_ptr<at::Half>());
        src_metadata_ptr = reinterpret_cast<MYTPE*>(src_metadata.data_ptr<at::Half>());
        dst_metadata_ptr = reinterpret_cast<MYTPE*>(dst_metadata.data_ptr<at::Half>());
    } else {    // bf16
        key_data_ptr = reinterpret_cast<PTYPE*>(key_data.data_ptr<at::BFloat16>());
        key_buffer_ptr = reinterpret_cast<PTYPE*>(key_buffer.data_ptr<at::BFloat16>());
        value_data_ptr = reinterpret_cast<PTYPE*>(value_data.data_ptr<at::BFloat16>());
        value_buffer_ptr = reinterpret_cast<PTYPE*>(value_buffer.data_ptr<at::BFloat16>());
        src_metadata_ptr = reinterpret_cast<MYTPE*>(src_metadata.data_ptr<at::BFloat16>());
        dst_metadata_ptr = reinterpret_cast<MYTPE*>(dst_metadata.data_ptr<at::BFloat16>());
    }
#endif
    
    int64_t* data_offsets_ptr = reinterpret_cast<int64_t*>(data_offsets.data_ptr<int64_t>());
    
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaFuncSetAttribute(random_gather_copy_vector<PTYPE, MYTPE>, cudaFuncAttributeMaxDynamicSharedMemorySize, maxSMBytes);
    random_gather_copy_vector<PTYPE, MYTPE><<<numBlocks, blockSize, maxSMBytes, stream>>>(
        key_data_ptr, 
        key_buffer_ptr, 
        value_data_ptr,
        value_buffer_ptr,
        src_metadata_ptr,
        dst_metadata_ptr,
        data_length,
        buffer_length,
        data_offsets_ptr,
        index_size,
        copy_start,
        copy_num);
}


// gather copy keys, values and from three src and concat into one buffer
void gather_copy_and_concat(
    torch::Tensor& key_data1,    // input, shape (groups, num_vectors1, dim)
    torch::Tensor& key_data2,    // input, shape (groups, num_vectors2, dim)
    torch::Tensor& key_data3,    // input, shape (groups, num_units3, unit_size, dim)
    torch::Tensor& key_buffer,   // output, shape (groups, buffer_num_vectors, dim)
    torch::Tensor& value_data1,  // input, shape (groups, num_vectors1, dim)
    torch::Tensor& value_data2,  // input, shape (groups, num_vectors2, dim)
    torch::Tensor& value_data3,  // input, shape (groups, num_units3, unit_size, dim)
    torch::Tensor& value_buffer, // output, shape (groups, buffer_num_vectors, dim)
    
    torch::Tensor& data_offsets2,       // input, shape (groups, offset_length)
    torch::Tensor& data_copy_sizes2,    // input, shape (groups, offset_length)
    torch::Tensor& buffer_offsets2,     // input, shape (groups, offset_length)
    torch::Tensor& copy_chunks2,        // input, shape (groups,)
    torch::Tensor& data_offsets3,       // input, shape (groups, offset_length)
    torch::Tensor& data_copy_sizes3,    // input, shape (groups, offset_length)
    torch::Tensor& buffer_offsets3,     // input, shape (groups, offset_length)
    torch::Tensor& copy_chunks3,        // input, shape (groups,)

    torch::Tensor& valid_lengths,       // output, shape (groups,)

    int groups, 
    int data_length1,           // num_vectors1
    int data_length2,           // num_vectors2
    int data_length3,           // num_units3
    int buffer_length,          // buffer_num_vectors
    int offset_length,
    int copy_vectors1           // number of vectors need to copy from data1
) {
    printf("version 1.0 \n");
    const int blockSize = BLOCK_SIZE_CP;
    const int numBlocks = groups * SPLIT_FACTOR;
    const int maxSMBytes = (CHUNK_SIZE + 1 + offset_length * 3) * sizeof(int);

    PTYPE* key_data_ptr1;
    PTYPE* key_data_ptr2;
    PTYPE* key_data_ptr3;
    PTYPE* key_buffer_ptr;
    PTYPE* value_data_ptr1;
    PTYPE* value_data_ptr2;
    PTYPE* value_data_ptr3;
    PTYPE* value_buffer_ptr;

    // Cast fp32/fp16 data pointers to int4(16 Bytes)
#if DATA_BYTES == 4
    key_data_ptr1 = reinterpret_cast<PTYPE*>(key_data1.data_ptr<float>());
    key_data_ptr2 = reinterpret_cast<PTYPE*>(key_data2.data_ptr<float>());
    key_data_ptr3 = reinterpret_cast<PTYPE*>(key_data3.data_ptr<float>());
    key_buffer_ptr = reinterpret_cast<PTYPE*>(key_buffer.data_ptr<float>());
    value_data_ptr1 = reinterpret_cast<PTYPE*>(value_data1.data_ptr<float>());
    value_data_ptr2 = reinterpret_cast<PTYPE*>(value_data2.data_ptr<float>());
    value_data_ptr3 = reinterpret_cast<PTYPE*>(value_data3.data_ptr<float>());
    value_buffer_ptr = reinterpret_cast<PTYPE*>(value_buffer.data_ptr<float>());
#else
    if (key_data1.dtype() == torch::kFloat16) {     // fp16
        key_data_ptr1 = reinterpret_cast<PTYPE*>(key_data1.data_ptr<at::Half>());
        key_data_ptr2 = reinterpret_cast<PTYPE*>(key_data2.data_ptr<at::Half>());
        key_data_ptr3 = reinterpret_cast<PTYPE*>(key_data3.data_ptr<at::Half>());
        key_buffer_ptr = reinterpret_cast<PTYPE*>(key_buffer.data_ptr<at::Half>());
        value_data_ptr1 = reinterpret_cast<PTYPE*>(value_data1.data_ptr<at::Half>());
        value_data_ptr2 = reinterpret_cast<PTYPE*>(value_data2.data_ptr<at::Half>());
        value_data_ptr3 = reinterpret_cast<PTYPE*>(value_data3.data_ptr<at::Half>());
        value_buffer_ptr = reinterpret_cast<PTYPE*>(value_buffer.data_ptr<at::Half>());
    } else {    // bf16
        key_data_ptr1 = reinterpret_cast<PTYPE*>(key_data1.data_ptr<at::BFloat16>());
        key_data_ptr2 = reinterpret_cast<PTYPE*>(key_data2.data_ptr<at::BFloat16>());
        key_data_ptr3 = reinterpret_cast<PTYPE*>(key_data3.data_ptr<at::BFloat16>());
        key_buffer_ptr = reinterpret_cast<PTYPE*>(key_buffer.data_ptr<at::BFloat16>());
        value_data_ptr1 = reinterpret_cast<PTYPE*>(value_data1.data_ptr<at::BFloat16>());
        value_data_ptr2 = reinterpret_cast<PTYPE*>(value_data2.data_ptr<at::BFloat16>());
        value_data_ptr3 = reinterpret_cast<PTYPE*>(value_data3.data_ptr<at::BFloat16>());
        value_buffer_ptr = reinterpret_cast<PTYPE*>(value_buffer.data_ptr<at::BFloat16>());
    }
#endif
    
    int* data_offsets_ptr2 = reinterpret_cast<int*>(data_offsets2.data_ptr<int32_t>());
    int* data_copy_sizes_ptr2 = reinterpret_cast<int*>(data_copy_sizes2.data_ptr<int32_t>());
    int* buffer_offsets_ptr2 = reinterpret_cast<int*>(buffer_offsets2.data_ptr<int32_t>());
    int* copy_chunks_ptr2 = reinterpret_cast<int*>(copy_chunks2.data_ptr<int32_t>());
    int* data_offsets_ptr3 = reinterpret_cast<int*>(data_offsets3.data_ptr<int32_t>());
    int* data_copy_sizes_ptr3 = reinterpret_cast<int*>(data_copy_sizes3.data_ptr<int32_t>());
    int* buffer_offsets_ptr3 = reinterpret_cast<int*>(buffer_offsets3.data_ptr<int32_t>());
    int* copy_chunks_ptr3 = reinterpret_cast<int*>(copy_chunks3.data_ptr<int32_t>());

    int* valid_lengths_ptr = reinterpret_cast<int*>(valid_lengths.data_ptr<int32_t>());
    
    // [DEBUG_V2_BUILD] Version marker for detecting old vs new build
    printf("[GATHER_COPY_V2] BUILD_VERSION=20260212_DETAILED_DEBUG\n");
    printf("[GATHER_COPY_PARAMS] groups=%d data_length1=%d data_length2=%d data_length3=%d buffer_length=%d offset_length=%d copy_vectors1=%d\n",
           groups, data_length1, data_length2, data_length3, buffer_length, offset_length, copy_vectors1);
    printf("[GATHER_COPY_PARAMS] blockSize=%d numBlocks=%d maxSMBytes=%d CHUNK_SIZE=%d\n",
           blockSize, numBlocks, maxSMBytes, CHUNK_SIZE);
    printf("[GATHER_COPY_PTRS] key_data_ptr1=%p key_data_ptr2=%p key_data_ptr3=%p key_buffer_ptr=%p\n",
           key_data_ptr1, key_data_ptr2, key_data_ptr3, key_buffer_ptr);
    printf("[GATHER_COPY_PTRS] value_data_ptr1=%p value_data_ptr2=%p value_data_ptr3=%p value_buffer_ptr=%p\n",
           value_data_ptr1, value_data_ptr2, value_data_ptr3, value_buffer_ptr);
    
    // Check first element of index arrays

    printf("[sha] %p, %p, %p, %p\n",data_offsets_ptr2 , data_copy_sizes_ptr2, buffer_offsets_ptr2, copy_chunks_ptr2);
    int a = data_offsets_ptr2[0];
    printf("[sha] 1 data_offsets=%d\n", a);
    a = data_copy_sizes_ptr2[0];
    printf("[sha] 2 data_copy_sizes=%d\n", a);
    a = buffer_offsets_ptr2[0];
    printf("[sha] 3 buffer_offsets=%d\n", a);
    a = copy_chunks_ptr2[0];
    printf("[sha] 4 copy_chunks=%d\n", a);

    printf("[GATHER_COPY_INDICES] data_offsets2[0]=%d data_copy_sizes2[0]=%d buffer_offsets2[0]=%d copy_chunks2[0]=%d\n",
           data_offsets_ptr2[0], data_copy_sizes_ptr2[0], buffer_offsets_ptr2[0], copy_chunks_ptr2[0]);
    printf("[GATHER_COPY_INDICES] data_offsets3[0]=%d data_copy_sizes3[0]=%d buffer_offsets3[0]=%d copy_chunks3[0]=%d\n",
           data_offsets_ptr3[0], data_copy_sizes_ptr3[0], buffer_offsets_ptr3[0], copy_chunks_ptr3[0]);
    
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaFuncSetAttribute(concat_gather_copy<PTYPE>, cudaFuncAttributeMaxDynamicSharedMemorySize, maxSMBytes);
    printf("[GATHER_COPY_LAUNCH] About to launch concat_gather_copy kernel\n");
    concat_gather_copy<PTYPE><<<numBlocks, blockSize, maxSMBytes, stream>>>(
        key_data_ptr1, 
        key_data_ptr2,
        key_data_ptr3,
        key_buffer_ptr, 
        value_data_ptr1,
        value_data_ptr2,
        value_data_ptr3,
        value_buffer_ptr,
        data_length1,
        data_length2,
        data_length3*CHUNK_SIZE,
        buffer_length,
        copy_vectors1,
        offset_length,
        data_offsets_ptr2,
        data_copy_sizes_ptr2,
        buffer_offsets_ptr2,
        copy_chunks_ptr2,
        data_offsets_ptr3,
        data_copy_sizes_ptr3,
        buffer_offsets_ptr3,
        copy_chunks_ptr3,
        valid_lengths_ptr
    );
}


// gather copy from src and scatter to dst
void gather_copy_and_scatter(
    torch::Tensor& key_data,    // input, src values, shape (groups, num_vectors, dim)
    torch::Tensor& key_buffer,  // inout, dst values, shape (groups, buffer_num_units, unit_size, dim)
    torch::Tensor& value_data,  // input, src values, shape (groups, num_vectors, dim)
    torch::Tensor& value_buffer,// inout, dst values, shape (groups, buffer_num_units, unit_size, dim)

    torch::Tensor& s_offsets,   // input, src offsets (groups, offset_length)
    torch::Tensor& copy_sizes,  // input, copy vector number for each chunk (groups, offset_length)
    torch::Tensor& d_offsets,   // input, dst offsets (groups, offset_length)
    torch::Tensor& copy_chunks, // input, number of chunks need to copy (groups,) 

    int groups, 
    int data_length,            // num_vectors
    int buffer_length,          // buffer_num_units
    int offset_length,
    int s_copy_start            // start vector index for copy src
) {
    const int blockSize = BLOCK_SIZE_CP;
    const int numBlocks = groups;
    const int maxSMBytes = (CHUNK_SIZE + 1 + offset_length * 3) * sizeof(int);

    PTYPE* key_data_ptr;
    PTYPE* key_buffer_ptr;
    PTYPE* value_data_ptr;
    PTYPE* value_buffer_ptr;

    // Cast fp32/fp16 data pointers to int4(16 Bytes)
#if DATA_BYTES == 4
    key_data_ptr = reinterpret_cast<PTYPE*>(key_data.data_ptr<float>());
    key_buffer_ptr = reinterpret_cast<PTYPE*>(key_buffer.data_ptr<float>());
    value_data_ptr = reinterpret_cast<PTYPE*>(value_data.data_ptr<float>());
    value_buffer_ptr = reinterpret_cast<PTYPE*>(value_buffer.data_ptr<float>());
#else
    if (key_data.dtype() == torch::kFloat16) {      // fp16
        key_data_ptr = reinterpret_cast<PTYPE*>(key_data.data_ptr<at::Half>());
        key_buffer_ptr = reinterpret_cast<PTYPE*>(key_buffer.data_ptr<at::Half>());
        value_data_ptr = reinterpret_cast<PTYPE*>(value_data.data_ptr<at::Half>());
        value_buffer_ptr = reinterpret_cast<PTYPE*>(value_buffer.data_ptr<at::Half>());
    } else {    // bf16
        key_data_ptr = reinterpret_cast<PTYPE*>(key_data.data_ptr<at::BFloat16>());
        key_buffer_ptr = reinterpret_cast<PTYPE*>(key_buffer.data_ptr<at::BFloat16>());
        value_data_ptr = reinterpret_cast<PTYPE*>(value_data.data_ptr<at::BFloat16>());
        value_buffer_ptr = reinterpret_cast<PTYPE*>(value_buffer.data_ptr<at::BFloat16>());
    }
#endif

    int* src_offsets_ptr = reinterpret_cast<int*>(s_offsets.data_ptr<int32_t>());
    int* copy_sizes_ptr = reinterpret_cast<int*>(copy_sizes.data_ptr<int32_t>());
    int* dst_offsets_ptr = reinterpret_cast<int*>(d_offsets.data_ptr<int32_t>());
    int* copy_chunks_ptr = reinterpret_cast<int*>(copy_chunks.data_ptr<int32_t>());
    
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaFuncSetAttribute(gather_copy_scatter<PTYPE>, cudaFuncAttributeMaxDynamicSharedMemorySize, maxSMBytes);
    gather_copy_scatter<PTYPE><<<numBlocks, blockSize, maxSMBytes, stream>>>(
        key_data_ptr, 
        key_buffer_ptr, 
        value_data_ptr,
        value_buffer_ptr,
        data_length*128, 
        buffer_length*CHUNK_SIZE*128,
        offset_length,
        s_copy_start,
        src_offsets_ptr,
        copy_sizes_ptr,
        dst_offsets_ptr,
        copy_chunks_ptr
    );
}

// Host helpers to clear and fetch device diagnostic buffer
void retro_clear_diag() {
    int zero = 0;
    cudaError_t err = cudaMemcpyToSymbol(retro_diag_pos, &zero, sizeof(int));
    if (err != cudaSuccess) {
        printf("[HOST-err] cudaMemcpyToSymbol retro_diag_pos failed: %s\n", cudaGetErrorString(err));
    }
}

torch::Tensor retro_get_diag() {
    int host_pos = 0;
    // Use cudaGetSymbolAddress + cudaMemcpy to improve robustness after kernel aborts
    void* dev_pos_ptr = nullptr;
    cudaError_t err = cudaGetSymbolAddress(&dev_pos_ptr, retro_diag_pos);
    if (err != cudaSuccess || dev_pos_ptr == nullptr) {
        printf("[HOST-err] cudaGetSymbolAddress retro_diag_pos failed: %s\n", cudaGetErrorString(err));
        return torch::empty({0,7}, torch::kLong).to(at::kCPU);
    }
    err = cudaMemcpy(&host_pos, dev_pos_ptr, sizeof(int), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        printf("[HOST-err] cudaMemcpy dev_pos_ptr->host_pos failed: %s\n", cudaGetErrorString(err));
        return torch::empty({0,7}, torch::kLong).to(at::kCPU);
    }
    int n = host_pos;
    if (n <= 0) return torch::empty({0,7}, torch::kLong).to(at::kCPU);

    // copy entries to host
    std::vector<RetroDiagEntry> host_buf(n);
    void* dev_buf_ptr = nullptr;
    err = cudaGetSymbolAddress(&dev_buf_ptr, retro_diag_buf);
    if (err != cudaSuccess || dev_buf_ptr == nullptr) {
        printf("[HOST-err] cudaGetSymbolAddress retro_diag_buf failed: %s\n", cudaGetErrorString(err));
        return torch::empty({0,7}, torch::kLong).to(at::kCPU);
    }
    err = cudaMemcpy(host_buf.data(), dev_buf_ptr, n * sizeof(RetroDiagEntry), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        printf("[HOST-err] cudaMemcpy dev_buf_ptr->host_buf failed: %s\n", cudaGetErrorString(err));
        return torch::empty({0,7}, torch::kLong).to(at::kCPU);
    }

    // create tensor and fill
    auto options = torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU);
    torch::Tensor out = torch::empty({n, 7}, options);
    auto out_acc = out.accessor<int64_t,2>();
    for (int i = 0; i < n; ++i) {
        out_acc[i][0] = host_buf[i].bid;
        out_acc[i][1] = host_buf[i].blockx;
        out_acc[i][2] = host_buf[i].threadx;
        out_acc[i][3] = host_buf[i].offset_idx;
        out_acc[i][4] = host_buf[i].src_idx;
        out_acc[i][5] = host_buf[i].src_addr;
        out_acc[i][6] = host_buf[i].dst_addr;
    }
    return out;
}


namespace py = pybind11;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gather_copy_vectors", &gather_copy_vectors, "Gather copy keys, values and metadata in vector-level (CUDA)",
    py::arg("key_data"), py::arg("key_buffer"), py::arg("value_data"), py::arg("value_buffer"),
    py::arg("src_metadata"), py::arg("dst_metadata"), py::arg("data_offsets"),
    py::arg("groups"), py::arg("data_length"), py::arg("buffer_length"), py::arg("index_size"), py::arg("copy_start"), py::arg("copy_num")),

    m.def("gather_copy_and_concat", &gather_copy_and_concat, "Gather copy and concat from different sources (CUDA)",
    py::arg("key_data1"), py::arg("key_data2"), py::arg("key_data3"), py::arg("key_buffer"),
    py::arg("value_data1"), py::arg("value_data2"), py::arg("value_data3"), py::arg("value_buffer"),
    py::arg("data_offsets2"), py::arg("data_copy_sizes2"), py::arg("buffer_offsets2"), py::arg("copy_chunks2"),
    py::arg("data_offsets3"), py::arg("data_copy_sizes3"), py::arg("buffer_offsets3"), py::arg("copy_chunks3"),
    py::arg("valid_lengths"), py::arg("groups"), py::arg("data_length1"), py::arg("data_length2"), py::arg("data_length3"), 
    py::arg("buffer_length"), py::arg("offset_length"), py::arg("copy_vectors1")),

    m.def("gather_copy_and_scatter", &gather_copy_and_scatter, "Gather copy from src and scatter to dst (CUDA)",
    py::arg("key_data"), py::arg("key_buffer"), py::arg("value_data"), py::arg("value_buffer"),
    py::arg("s_offsets"), py::arg("copy_sizes"), py::arg("d_offsets"), py::arg("copy_chunks"),
    py::arg("groups"), py::arg("data_length"), py::arg("buffer_length"), py::arg("offset_length"), py::arg("s_copy_start"));

    m.def("retro_clear_diag", &retro_clear_diag, "Clear device diagnostic buffer (CUDA)");
    m.def("retro_get_diag", &retro_get_diag, "Get device diagnostic buffer as tensor (CPU) -> shape (N,7) [bid,block,thread,offset,src_idx,src_addr,dst_addr]");
}