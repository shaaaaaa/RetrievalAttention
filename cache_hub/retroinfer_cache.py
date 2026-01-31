import math
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from retroinfer_kernels import ThreadPool, WaveBufferCPU
from retroinfer_kernels import gather_copy_and_concat, gather_copy_and_scatter, gather_copy_vectors, batch_gemm_softmax

from .cache import KV_Cache
from .kmeans import segment_k_means
from weighted_flash_decoding import weighted_flash_decoding


# update segment size
THRESHOLD_LENGTH = 1024


class retroinfer_cache(KV_Cache):
    """
    A class representing the KV Cache of RetroInfer.
    """

    def __init__(
        self,
        valid_start,
        layer_num: int,
        batch_size: int,
        max_length: int,
        num_key_value_heads: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        layer_mapping: dict,
        max_new_length: int,
        static_pattern_start: int,
        static_pattern_end: int,
        core: int,
        n_centroids: int,
        n_segment: int,
        nprobe: int,
        max_compute_cluster_num: int,
        cache_unit_size: int,
        cache_cluster_num: int,
        num_gpus: int,
        model_size: int,
        prefill_topk_query_window: int = 8,
        debug_important_enable: bool = False,
        debug_important_pos = None,
        debug_important_labels = None,
        debug_important_layer: int = 0,
        debug_important_group: int = 0,
        sparse_stats_enable: bool = False,
        sparse_topk_ratio: float = 0.05,
        sparse_output_dir: str = None,
        sparse_report_topk: int = 5
    ) -> None:
        super().__init__(layer_num, batch_size, max_length, num_key_value_heads, num_heads, head_dim, dtype, layer_mapping, num_gpus, model_size)
        self.valid_start = valid_start
        self.debug_important_enable = bool(debug_important_enable)
        self.debug_important_labels = debug_important_labels
        self.debug_important_positions = debug_important_pos
        self.debug_important_layer = debug_important_layer
        self.debug_important_group = debug_important_group
        self.debug_important_mid_positions = None
        self.debug_important_cluster_ids = None
        self.debug_important_out_of_range = None

        self.sparse_stats_enable = bool(sparse_stats_enable)
        self.sparse_topk_ratio = float(sparse_topk_ratio)
        self.sparse_output_dir = sparse_output_dir
        self.sparse_report_topk = int(sparse_report_topk)
        self.sparse_sum = None
        self.sparse_count = None
        if self.sparse_stats_enable:
            self.sparse_sum = torch.zeros((layer_num, num_heads), dtype=torch.float64)
            self.sparse_count = torch.zeros((layer_num, num_heads), dtype=torch.int64)

        self.static_pattern_start = static_pattern_start
        self.static_pattern_end = static_pattern_end
        self.static_pattern_total = self.static_pattern_start + self.static_pattern_end

        self.group_size = self.num_heads // self.kv_head
        self.batch_groups = self.batch_size * self.kv_head

        self.page_size = cache_unit_size

        self.core = core
        self.dtype = dtype

        self.input_length = self.max_length - max_new_length
        self.max_new_length = min(max_new_length-1, THRESHOLD_LENGTH)   # already generated one token when prefilling
        # used for index update, when exceed THRESHOLD_LENGTH, we need to update the index
        self.input_length_new = ((max_new_length-2) // THRESHOLD_LENGTH) * THRESHOLD_LENGTH
        self.n_centroids_per_update_segment = THRESHOLD_LENGTH // 16    # default avg 16 vectors per cluster
        self.n_centroids_per_update_segment = (self.n_centroids_per_update_segment // 32) * 32 # must be divisible by 32
        self.n_centroids_new = ((max_new_length-2) // THRESHOLD_LENGTH) * self.n_centroids_per_update_segment  
        if self.input_length_new > 0:
            self.offload_update_keys = torch.empty(
                (self.batch_size*self.kv_head, THRESHOLD_LENGTH, self.head_dim), dtype=self.dtype, pin_memory=True
            ).contiguous()
            self.offload_update_values = torch.empty(
                (self.batch_size*self.kv_head, THRESHOLD_LENGTH, self.head_dim), dtype=self.dtype, pin_memory=True
            ).contiguous()

        # constant values
        self.RSQRT_DIM = 1.0 / math.sqrt(self.head_dim)
        self.DTYPE_MIN = torch.finfo(self.dtype).min

        # store steady zone
        self.steady_zone_keys = [
            torch.zeros((self.batch_size, self.kv_head, self.static_pattern_total+self.max_new_length, self.head_dim), 
            dtype=self.dtype, device=self.layer_mapping[str(ldx)]
            ) for ldx in range(self.layer_num)
        ]
        self.steady_zone_values = [
            torch.zeros((self.batch_size, self.kv_head, self.static_pattern_total+self.max_new_length, self.head_dim), 
            dtype=self.dtype, device=self.layer_mapping[str(ldx)]
            ) for ldx in range(self.layer_num)
        ]
        self.static_stride = self.static_pattern_total + self.max_new_length

        # index parameters
        self.n_centroids = n_centroids
        self.n_segment = n_segment
        self.nprobe = nprobe    # retrieve zone size
        self.max_compute_cluster_num = max_compute_cluster_num
        self.es_cluster_num = max_compute_cluster_num - nprobe  # estimation zone size

        # pre-select clusters once after prefill using the last x query tokens (per layer),
        # and reuse the selection during decode (avoid per-token topk search).
        self.prefill_topk_query_window = max(int(prefill_topk_query_window), 0)
        self.use_prefill_topk = self.prefill_topk_query_window > 0
        self._prefill_topk_ready = [False for _ in range(self.layer_num)]
        # cache last-x query vectors (CPU pinned) for each layer, filled during prefill
        if self.use_prefill_topk:
            self.prefill_query_cache = [
                torch.zeros(
                    (self.batch_size, self.prefill_topk_query_window, self.num_heads, self.head_dim),
                    dtype=self.dtype, pin_memory=True
                ).contiguous()
                for _ in range(self.layer_num)
            ]
            # per batch, how many tokens are actually valid in the cached window (<= x)
            self.prefill_query_lens = torch.zeros((self.batch_size,), dtype=torch.int32, pin_memory=True).contiguous()
            # cached topk cluster ids for wave buffer (CPU pinned), per layer
            self.prefill_cluster_ids = [
                torch.empty((self.batch_size * self.kv_head, self.nprobe), dtype=torch.int64, pin_memory=True).contiguous()
                for _ in range(self.layer_num)
            ]
            # cached topk (max_compute_cluster_num) ids for estimation zone (GPU), per layer
            self.prefill_cI = [None for _ in range(self.layer_num)]

        # initialize thread pool
        self.thread_pool = ThreadPool(core)
        thread_pool_pointer = self.thread_pool.get()

        # calculate the gpu cache size, buffer size and max total pages for each group
        avg_cluster_size = (self.input_length - self.static_pattern_total) // self.n_centroids
        pages_per_cluster = math.ceil(avg_cluster_size / self.page_size)
        self.cache_size = cache_cluster_num * pages_per_cluster
        # enlarge these values may solve warning and error when decoding
        self.buffer_size = max(int(self.nprobe * 4), 16) * pages_per_cluster

        # whether to pre-allocate GPU buffer and cache before prefilling
        self.allocated = self.pre_allocate_decision()

        # initialize the CPU Wave Buffer
        self.wave_buffer = [WaveBufferCPU(
            self.batch_size, self.kv_head, self.head_dim, self.nprobe, self.page_size, self.n_centroids, 
            self.n_centroids+self.n_centroids_new, self.buffer_size, self.cache_size, self.core, thread_pool_pointer)
            for _ in range(self.layer_num)
        ]

        # pin memory indices for hit clusters
        self.hit_unit_idices = [
            torch.zeros((self.batch_size*self.kv_head, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.hit_unit_sizes = [
            torch.zeros((self.batch_size*self.kv_head, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.hit_unit_sizes_cumsum = [
            torch.zeros((self.batch_size*self.kv_head, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.hit_num_units = [
            torch.zeros((self.batch_size*self.kv_head), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        # pin memory indices for missing clusters
        self.miss_unit_idices = [
            torch.zeros((self.batch_size*self.kv_head, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.miss_unit_sizes = [
            torch.zeros((self.batch_size*self.kv_head, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.miss_unit_sizes_cumsum = [
            torch.zeros((self.batch_size*self.kv_head, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.miss_num_units = [
            torch.zeros((self.batch_size*self.kv_head), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        # pin memory indices for cache update clusters
        self.update_buffer_indices = [
            torch.zeros((self.batch_size*self.kv_head, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.update_unit_sizes = [
            torch.zeros((self.batch_size*self.kv_head, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.update_cache_indices = [
            torch.zeros((self.batch_size*self.kv_head, self.buffer_size), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]
        self.update_num_units = [
            torch.zeros((self.batch_size*self.kv_head), dtype=torch.int32, pin_memory=True).contiguous()
            for _ in range(self.layer_num)
        ]

        # store searched topk cluster ids
        self.cluster_ids = torch.empty((self.batch_size*self.kv_head, self.nprobe), dtype=torch.int64, pin_memory=True).contiguous()

        for ldx in range(self.layer_num):
            self.wave_buffer[ldx].set_indices(
                self.hit_unit_idices[ldx], self.hit_unit_sizes[ldx], self.hit_unit_sizes_cumsum[ldx], self.hit_num_units[ldx],
                self.miss_unit_idices[ldx], self.miss_unit_sizes[ldx], self.miss_unit_sizes_cumsum[ldx], self.miss_num_units[ldx],
                self.update_buffer_indices[ldx], self.update_unit_sizes[ldx], self.update_cache_indices[ldx], self.update_num_units[ldx], 
                self.cluster_ids
            )

        if self.allocated:
            self.cache_keys = []
            self.cache_values = []
            self.centroids = []
            self.value_sum = []
            self.centroids_mask = []
            self.cluster_size = []
            # allocate GPU Cache data and meta index
            for ldx in range(self.layer_num):
                self.cache_keys.append(
                    torch.zeros((self.batch_size, self.kv_head, self.cache_size, self.page_size, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.cache_values.append(
                    torch.zeros((self.batch_size, self.kv_head, self.cache_size, self.page_size, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.centroids.append(
                    torch.zeros((self.batch_size*self.kv_head, self.n_centroids, self.head_dim), 
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.value_sum.append(
                    torch.zeros((self.batch_size*self.kv_head, self.n_centroids, self.head_dim), 
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.centroids_mask.append(
                    torch.zeros((self.batch_size*self.kv_head, self.n_centroids), 
                                dtype=torch.bool, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.cluster_size.append(
                    torch.zeros((self.batch_size*self.kv_head, self.n_centroids),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
            self.cache_stride = self.cache_size
            self.allocate_computation_buffer()
        else:
            # allocate meta index in CPU
            self.centroids = [
                torch.zeros((self.batch_size*self.kv_head, self.n_centroids, self.head_dim), 
                            dtype=self.dtype, device="cpu").contiguous()
                for ldx in range(self.layer_num)
            ]
            self.value_sum = [
                torch.zeros((self.batch_size*self.kv_head, self.n_centroids, self.head_dim), 
                            dtype=self.dtype, device="cpu").contiguous()
                for ldx in range(self.layer_num)
            ]
            self.centroids_mask = [
                torch.zeros((self.batch_size*self.kv_head, self.n_centroids), 
                            dtype=torch.bool, device="cpu").contiguous()
                for ldx in range(self.layer_num)
            ]
            self.cluster_size = [
                torch.zeros((self.batch_size*self.kv_head, self.n_centroids),
                            dtype=self.dtype, device="cpu").contiguous()
                for ldx in range(self.layer_num)
            ]

        # layer-share cpu pin buffer, transfer gpu keys & values to cpu for segmented k-means
        self.offload_keys = torch.empty(
            (self.kv_head, self.input_length-self.static_pattern_total, self.head_dim), 
            dtype=self.dtype, pin_memory=True
        ).contiguous()
        self.offload_values = torch.empty(
            (self.kv_head, self.input_length-self.static_pattern_total, self.head_dim), 
            dtype=self.dtype, pin_memory=True
        ).contiguous()

        # allocate pin memory to store organized keys & values in CPU
        self.list_keys = []
        self.list_values = []
        for _ in range(self.layer_num):
            self.list_keys.append(
                torch.empty((self.batch_size, self.kv_head, self.input_length-self.static_pattern_total+self.input_length_new, self.head_dim), 
                            dtype=self.dtype, pin_memory=True).contiguous()
            )
            self.list_values.append(
                torch.empty((self.batch_size, self.kv_head, self.input_length-self.static_pattern_total+self.input_length_new, self.head_dim),
                            dtype=self.dtype, pin_memory=True).contiguous()
            )
        self.list_stride = self.input_length-self.static_pattern_total+self.input_length_new
        for ldx in range(self.layer_num):
            self.wave_buffer[ldx].set_kv(self.list_keys[ldx], self.list_values[ldx], self.offload_keys, self.offload_values)

        # create multi-streams and events
        self.copystream = torch.cuda.Stream()
        self.mainevents = {}
        self.copyevents = {}
        device_list = sorted(set(self.layer_mapping.values()), key=lambda x: int(x.split(':')[-1]))
        for device_idx in device_list:
            with torch.cuda.device(device_idx):
                self.mainevents[device_idx] = torch.cuda.Event()
                self.copyevents[device_idx] = torch.cuda.Event()

    def set_debug_important(self, positions_by_batch, labels):
        """
        Set important token positions for hit-rate statistics.
        positions_by_batch: list[batch] -> list[label] -> list[int positions]
        labels: list[str]
        """
        if not positions_by_batch or not labels:
            self.debug_important_enable = False
            self.debug_important_labels = None
            self.debug_important_positions = None
            self.debug_important_mid_positions = None
            self.debug_important_cluster_ids = None
            self.debug_important_out_of_range = None
            return
        self.debug_important_enable = True
        self.debug_important_labels = labels
        self.debug_important_positions = positions_by_batch
        self.debug_important_mid_positions = [
            [[[] for _ in labels] for _ in range(self.batch_size)]
            for _ in range(self.layer_num)
        ]
        self.debug_important_cluster_ids = [
            [
                [[[] for _ in range(self.kv_head)] for _ in labels]
                for _ in range(self.batch_size)
            ]
            for _ in range(self.layer_num)
        ]
        self.debug_important_out_of_range = [
            [[0 for _ in labels] for _ in range(self.batch_size)]
            for _ in range(self.layer_num)
        ]

    def _collect_important_cluster_ids(
        self,
        layer_idx,
        batch_idx,
        valid_start,
        seq_len,
        cluster_size_cpu,
        clusters_cpu
    ):
        if not self.debug_important_enable or not self.debug_important_positions:
            return

        labels = self.debug_important_labels
        positions_by_label = self.debug_important_positions[batch_idx]
        if not positions_by_label or not labels:
            return

        range_start = int(valid_start) + int(self.static_pattern_start)
        range_end = int(seq_len) - int(self.static_pattern_end)
        valid_length = max(int(range_end - range_start), 0)

        mid_positions = []
        out_of_range = []
        for label_idx, pos_list in enumerate(positions_by_label):
            mids = []
            out_cnt = 0
            for pos in pos_list:
                if range_start <= pos < range_end:
                    mids.append(int(pos - range_start))
                else:
                    out_cnt += 1
            mid_positions.append(mids)
            out_of_range.append(out_cnt)
            self.debug_important_mid_positions[layer_idx][batch_idx][label_idx] = mids
            self.debug_important_out_of_range[layer_idx][batch_idx][label_idx] = out_cnt

        if valid_length <= 0:
            return

        for gdx in range(self.kv_head):
            token_to_cluster = torch.full(
                (valid_length,), -1, dtype=torch.int32
            )
            for cdx in range(self.n_centroids):
                size = int(cluster_size_cpu[gdx, cdx].item())
                if size <= 0:
                    continue
                positions = clusters_cpu[gdx, cdx, :size].to(torch.int64)
                token_to_cluster[positions] = cdx

            for label_idx, mids in enumerate(mid_positions):
                cluster_ids = []
                for mp in mids:
                    if 0 <= mp < valid_length:
                        cluster_id = int(token_to_cluster[mp].item())
                        if cluster_id >= 0:
                            cluster_ids.append(cluster_id)
                self.debug_important_cluster_ids[layer_idx][batch_idx][label_idx][gdx] = cluster_ids
    
    # decide whether to pre-allocate GPU memory before prefilling
    def pre_allocate_decision(self):
        # estimate the KV Cache GPU memory consumption
        self.esitimate_gpu_memory = 2 * self.layer_num * self.batch_size * self.kv_head * (self.cache_size*self.page_size + self.n_centroids + self.static_pattern_total + self.max_new_length) * self.head_dim * 2
        self.esitimate_gpu_memory += 2 * self.batch_size * self.kv_head * self.buffer_size * self.page_size * self.head_dim * 2
        self.esitimate_gpu_memory += 2 * self.batch_size * self.kv_head * self.es_cluster_num * self.head_dim * 2
        self.esitimate_gpu_memory += 4 * self.batch_size * self.kv_head * self.group_size * self.n_centroids * 2
        self.esitimate_gpu_memory /= 1024 * 1024 * 1024
        # print(f"Estimate KV Cache GPU memory consumption: {self.esitimate_gpu_memory:.4f} GB")

        return self.free_memory > self.esitimate_gpu_memory*1.5
    
    # allocate layer-share buffer for computation
    def allocate_computation_buffer(self):
        # execution buffer to store keys & values used to compute attention, shared across layers
        self.execution_buffer_keys = torch.zeros((self.batch_size*self.kv_head, self.buffer_size*self.page_size+self.static_stride, 1, self.head_dim), 
                                                 dtype=self.dtype, device=self.layer_mapping[str(0)]).contiguous()
        self.execution_buffer_values = torch.zeros((self.batch_size*self.kv_head, self.buffer_size*self.page_size+self.static_stride, 1, self.head_dim), 
                                                   dtype=self.dtype, device=self.layer_mapping[str(0)]).contiguous()
        self.valid_lengths = torch.zeros((self.batch_size*self.kv_head), dtype=torch.int32, 
                                          device=self.layer_mapping[str(0)]).contiguous()
        self.execution_stride = self.buffer_size * self.page_size + self.static_stride
        
        # allocate layer-share buffer for batch_gemm_softmax kernel
        self.gemm_o = torch.zeros((self.batch_size, self.kv_head, self.group_size, self.n_centroids), 
                                  device=self.layer_mapping[str(0)], dtype=self.dtype).contiguous()
        self.softmax_o = torch.zeros((self.batch_size*self.kv_head, self.group_size, self.n_centroids),
                                     device=self.layer_mapping[str(0)], dtype=self.dtype).contiguous()
        self.norm = torch.zeros((self.batch_size*self.kv_head, self.group_size, (self.n_centroids+256-1)//256),
                                 device=self.layer_mapping[str(0)], dtype=torch.float32).contiguous()
        self.sum = torch.zeros((self.batch_size*self.kv_head, self.group_size, (self.n_centroids+256-1)//256),
                                device=self.layer_mapping[str(0)], dtype=torch.float32).contiguous()
        
        # allocate layer-share buffer for estimation zone
        self.es_centroids = torch.zeros((self.batch_size*self.kv_head, self.es_cluster_num, 1, self.head_dim),
                                        dtype=self.dtype, device=self.layer_mapping[str(0)]).contiguous()
        self.es_value_sum = torch.zeros((self.batch_size*self.kv_head, self.es_cluster_num, 1, self.head_dim),
                                         dtype=self.dtype, device=self.layer_mapping[str(0)]).contiguous()
        self.es_cluster_size = torch.zeros((self.batch_size*self.kv_head, 1, 1, self.es_cluster_num),
                                           dtype=self.dtype, device=self.layer_mapping[str(0)]).contiguous()

    def prepare_cache(self):
        # sync the last batch of the last layer
        torch.cuda.synchronize()
        self.wave_buffer[self.layer_num-1].construction_sync()
        # clear temp memory
        self.clusters_cpu = None
        self.cluster_size_cpu = None
        self.temp_keys = None
        self.temp_values = None

        if not self.allocated:  # allocate GPU memory after prefilling
            self.cache_keys = []
            self.cache_values = []
            for ldx in range(self.layer_num):
                # allocate GPU Cache data
                self.cache_keys.append(
                    torch.zeros((self.batch_size, self.kv_head, self.cache_size, self.page_size, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                self.cache_values.append(
                    torch.zeros((self.batch_size, self.kv_head, self.cache_size, self.page_size, self.head_dim),
                                dtype=self.dtype, device=self.layer_mapping[str(ldx)]).contiguous()
                )
                # move meta index to gpu
                self.centroids[ldx] = self.centroids[ldx].to(self.layer_mapping[str(ldx)]).contiguous()
                self.value_sum[ldx] = self.value_sum[ldx].to(self.layer_mapping[str(ldx)]).contiguous()
                self.centroids_mask[ldx] = self.centroids_mask[ldx].to(self.layer_mapping[str(ldx)]).contiguous()
                self.cluster_size[ldx] = self.cluster_size[ldx].to(self.layer_mapping[str(ldx)]).contiguous()
            self.cache_stride = self.cache_size
            self.allocate_computation_buffer()
        
        # Prepare prefill topk selection if enabled
        if self.use_prefill_topk:
            self._prepare_prefill_topk()
        
        # Statistics: count actual number of non-empty clusters
        if hasattr(self, 'cluster_size') and len(self.cluster_size) > 0:
            for ldx in range(self.layer_num):
                # cluster_size shape: [batch_size*kv_head, n_centroids]
                cluster_size_layer = self.cluster_size[ldx]  # on GPU or CPU
                if cluster_size_layer.device.type == 'cuda':
                    cluster_size_layer = cluster_size_layer.cpu()
                # Count non-empty clusters (size > 0) per batch*kv_head, then average
                non_empty = (cluster_size_layer > 0).sum(dim=1).float().mean().item()  # average across batch*kv_head
                if ldx == 0:  # print once for first layer as representative
                    print(f"[Cluster Statistics] Layer {ldx}: Total allocated clusters (n_centroids) = {self.n_centroids}, "
                          f"Average non-empty clusters = {non_empty:.1f}, "
                          f"Cache cluster num (max limit) = {self.cache_size // math.ceil((self.input_length - self.static_pattern_total) // self.n_centroids / self.page_size) if self.n_centroids > 0 else 0}")
        
        # Statistics for topk retrieval: count vectors in selected clusters
        if self.use_prefill_topk and hasattr(self, 'prefill_cI') and len(self.prefill_cI) > 0:
            for ldx in range(self.layer_num):
                if self._prefill_topk_ready[ldx] and self.prefill_cI[ldx] is not None:
                    # prefill_cI shape: [batch_size*kv_head, max_compute_cluster_num]
                    selected_cluster_ids = self.prefill_cI[ldx]  # GPU tensor
                    cluster_size_layer = self.cluster_size[ldx]  # GPU or CPU
                    
                    # Move to CPU for statistics
                    if selected_cluster_ids.device.type == 'cuda':
                        selected_cluster_ids = selected_cluster_ids.cpu()
                    if cluster_size_layer.device.type == 'cuda':
                        cluster_size_layer = cluster_size_layer.cpu()
                    
                    # For first batch*kv_head group (representative)
                    # selected_cluster_ids[0] shape: [max_compute_cluster_num]
                    # cluster_size_layer[0] shape: [n_centroids]
                    selected_ids = selected_cluster_ids[0].numpy()  # [max_compute_cluster_num]
                    cluster_sizes = cluster_size_layer[0].numpy()  # [n_centroids]
                    
                    # Count unique selected clusters and their vector counts
                    unique_selected = set(selected_ids.tolist())
                    num_selected_clusters = len(unique_selected)
                    
                    # Sum vectors in selected clusters
                    total_vectors = 0
                    cluster_vector_counts = {}
                    for cluster_id in unique_selected:
                        if 0 <= cluster_id < len(cluster_sizes):
                            vec_count = int(cluster_sizes[cluster_id])
                            cluster_vector_counts[int(cluster_id)] = vec_count
                            total_vectors += vec_count
                    
                    print(f"[TopK Retrieval Statistics] Layer {ldx}: Selected {num_selected_clusters} clusters (max_compute_cluster_num={self.max_compute_cluster_num}), "
                          f"Total vectors in selected clusters = {total_vectors}")
                    
                    # Calculate statistics
                    if cluster_vector_counts:
                        vec_counts = list(cluster_vector_counts.values())
                        avg_vectors = sum(vec_counts) / len(vec_counts)
                        min_vectors = min(vec_counts)
                        max_vectors = max(vec_counts)
                        print(f"  Average vectors per cluster: {avg_vectors:.1f}, Min: {min_vectors}, Max: {max_vectors}")
                    
                    # Print all cluster vector counts
                    sorted_counts = sorted(cluster_vector_counts.items())
                    print(f"  All {num_selected_clusters} clusters vector counts (cluster_id: vector_count):")
                    # Print in a more compact format: 10 clusters per line
                    for i in range(0, len(sorted_counts), 10):
                        batch = sorted_counts[i:i+10]
                        batch_str = ", ".join([f"{cid}:{cnt}" for cid, cnt in batch])
                        print(f"    {batch_str}")
                    break  # Only print for first layer

        # after meta index is ready on GPU, pre-select topk clusters once using cached prefill queries
        if self.use_prefill_topk:
            self._prepare_prefill_topk()
    

    def prefill_update_kv_cache(self, query_states, key_states, value_states, layer_idx, batch_idx): 
        """
        Prefill update the key & value cache for per batch for per layer
        Args:
            query_states: [bsz, seq_len, head_num, head_dim]
            key_states: [bsz, seq_len, group_num, head_dim]
            value_states: [bsz, seq_len, group_num, head_dim]
            layer_idx: layer index
            batch_idx: batch index
        """    
        bsz, seq_len, group_num, head_dim = key_states.shape
        assert bsz == 1, f"Multi-batch prefilling only support prefill single batch one by one."
        assert seq_len <= self.input_length, f"seq_len({seq_len}) should less than input_length({self.input_length})"
        # assert group_num == self.kv_head, f"kv_head({self.kv_head}) should equal to group_num({group_num})"
        # assert head_dim == self.head_dim, f"head_dim({head_dim}) should equal to self.head_dim({self.head_dim})"

        valid_start = self.valid_start[batch_idx]
        valid_length = seq_len - self.static_pattern_total - valid_start

        # sync for the previous layer and batch finish organize pages
        if layer_idx > 0:
            self.wave_buffer[layer_idx-1].construction_sync()
        elif batch_idx > 0: # layer_idx == 0
            self.wave_buffer[self.layer_num-1].construction_sync()
        
        # store in self to avoid deleting when async offload to cpu, shape: (group_num, seq_len, dim)
        self.temp_keys = key_states[0, valid_start+self.static_pattern_start:seq_len-self.static_pattern_end, :, :].transpose(0, 1).contiguous()
        self.temp_values = value_states[0, valid_start+self.static_pattern_start:seq_len-self.static_pattern_end, :, :].transpose(0, 1).contiguous()
        self.mainevents[self.layer_mapping[str(layer_idx)]].record()

        # async offload keys & values to cpu
        with torch.cuda.stream(self.copystream):
            self.mainevents[self.layer_mapping[str(layer_idx)]].wait()
            self.offload_keys[:, :valid_length, :].copy_(self.temp_keys, non_blocking=True)
            self.offload_values[:, :valid_length, :].copy_(self.temp_values, non_blocking=True)
            self.copyevents[self.layer_mapping[str(layer_idx)]].record()
        
        # copy steady zone to pre-allocated memory
        self.steady_zone_keys[layer_idx][batch_idx, :, :self.static_pattern_start, :] = \
            key_states[0, valid_start:valid_start+self.static_pattern_start, :, :].transpose(0, 1)
        self.steady_zone_keys[layer_idx][batch_idx, :, self.static_pattern_start:self.static_pattern_total, :] = \
            key_states[0, seq_len-self.static_pattern_end:seq_len, :, :].transpose(0, 1)
        self.steady_zone_values[layer_idx][batch_idx, :, :self.static_pattern_start, :] = \
            value_states[0, valid_start:valid_start+self.static_pattern_start, :, :].transpose(0, 1)
        self.steady_zone_values[layer_idx][batch_idx, :, self.static_pattern_start:self.static_pattern_total, :] = \
            value_states[0, seq_len-self.static_pattern_end:seq_len, :, :].transpose(0, 1)

        # compute key mean, shape (group_num, 1, head_dim)
        mean_key = torch.mean(self.temp_keys, dim=1, keepdim=True)

        # segmented k-means
        _centroids, _value_sum, _clusters, _cluster_size = segment_k_means(
            key=self.temp_keys-mean_key,    # centering to 0
            value=self.temp_values,
            num_centroids=self.n_centroids,
            num_segments=self.n_segment,
        )
        # assert _centroids.shape[-2] == _value_sum.shape[-2] == _cluster_size.shape[-1] == _clusters.shape[-2] == self.n_centroids

        # copy meta index
        self.centroids[layer_idx][batch_idx*self.kv_head:(batch_idx+1)*self.kv_head, :, :].copy_(_centroids + mean_key)         # (group_num, n_centroids, dim)
        self.value_sum[layer_idx][batch_idx*self.kv_head:(batch_idx+1)*self.kv_head, :, :].copy_(_value_sum)                    # (group_num, n_centroids, dim)
        self.centroids_mask[layer_idx][batch_idx*self.kv_head:(batch_idx+1)*self.kv_head, :].copy_(_cluster_size == 0)          # (group_num, n_centroids)
        self.cluster_size[layer_idx][batch_idx*self.kv_head:(batch_idx+1)*self.kv_head, :].copy_(_cluster_size.to(self.dtype))  # (group_num, n_centroids)

        # cache last-x query vectors (per layer) for later one-time topk selection
        if self.use_prefill_topk:
            # only use valid (non-padding) tokens: [valid_start, seq_len)
            # take the last x tokens from valid range
            valid_end = seq_len
            start_pos = max(int(valid_start), int(valid_end) - self.prefill_topk_query_window)
            window_len = max(int(valid_end) - int(start_pos), 0)
            window_len = min(window_len, self.prefill_topk_query_window)
            # right-align into fixed-size window buffer
            if window_len > 0:
                # query_states: [1, seq_len, num_heads, head_dim] on GPU
                # use start_pos to ensure we only cache valid tokens
                q_win = query_states[0, start_pos:start_pos+window_len, :, :].detach()
                # clear then fill (keep deterministic, avoid stale tokens for short prompts)
                self.prefill_query_cache[layer_idx][batch_idx].zero_()
                self.prefill_query_cache[layer_idx][batch_idx, self.prefill_topk_query_window-window_len:self.prefill_topk_query_window, :, :].copy_(
                    q_win, non_blocking=True
                )
                self.prefill_query_lens[batch_idx] = window_len
            else:
                self.prefill_query_cache[layer_idx][batch_idx].zero_()
                self.prefill_query_lens[batch_idx] = 0

        # these data will be used to organize the cpu kv
        self.cluster_size_cpu = _cluster_size.cpu().contiguous()    # (group_num, n_centroids)
        self.clusters_cpu = _clusters.cpu().contiguous()            # (group_num, n_centroids, max_cluster_size)

        # collect important token cluster ids for hit-rate analysis
        self._collect_important_cluster_ids(
            layer_idx=layer_idx,
            batch_idx=batch_idx,
            valid_start=valid_start,
            seq_len=seq_len,
            cluster_size_cpu=self.cluster_size_cpu,
            clusters_cpu=self.clusters_cpu
        )
        
        if (layer_idx == self.layer_num - 1) and (batch_idx + bsz == self.batch_size):
            self.context += seq_len
        
        return key_states[:, valid_start:, :, :], value_states[:, valid_start:, :, :]   # ignore mask tokens, shape: (bsz, seq_len, group_num, dim)

    def sync(
        self,
        layer_idx,
        batch_idx
    ):  
        """
        wait async offloading on copystream -> organize kv
        """
        # wait for offload finish
        self.copyevents[self.layer_mapping[str(layer_idx)]].synchronize()
        # async organize kv
        self.wave_buffer[layer_idx].async_construction(
            self.clusters_cpu,      # (group_num, n_centroids, max_cluster_size)
            self.cluster_size_cpu,  # (group_num, n_centroids)
            batch_idx
        )


    # update KV cache when generate tokens exceed THRESHOLD_LENGTH
    def _update_kv_cache(self):
        for ldx in range(self.layer_num):
            torch.cuda.set_device(self.layer_mapping[str(ldx)])
            update_keys = self.steady_zone_keys[ldx][:, :, self.static_pattern_start:self.static_pattern_total-self.static_pattern_end, :].clone().reshape(self.batch_size*self.kv_head, THRESHOLD_LENGTH, self.head_dim).contiguous()
            update_values = self.steady_zone_values[ldx][:, :, self.static_pattern_start:self.static_pattern_total-self.static_pattern_end, :].clone().reshape(self.batch_size*self.kv_head, THRESHOLD_LENGTH, self.head_dim).contiguous()
            self.mainevents[self.layer_mapping[str(ldx)]].record()

            # move local window
            self.steady_zone_keys[ldx][:, :, self.static_pattern_start:self.static_pattern_start+self.static_pattern_end, :] = \
                self.steady_zone_keys[ldx][:, :, self.static_pattern_total-self.static_pattern_end:self.static_pattern_total, :]
            self.steady_zone_values[ldx][:, :, self.static_pattern_start:self.static_pattern_start+self.static_pattern_end, :] = \
                self.steady_zone_values[ldx][:, :, self.static_pattern_total-self.static_pattern_end:self.static_pattern_total, :]

            # async offload
            with torch.cuda.stream(self.copystream):
                self.mainevents[self.layer_mapping[str(ldx)]].wait()
                self.offload_update_keys.copy_(update_keys, non_blocking=True)
                self.offload_update_values.copy_(update_values, non_blocking=True)
                self.copyevents[self.layer_mapping[str(ldx)]].record()
            
            # compute key mean, shape (batch_size*group_num, 1, head_dim)
            mean_key = torch.mean(update_keys, dim=1, keepdim=True)
            
            # segmented k-means
            _centroids, _value_sum, _clusters, _cluster_size = segment_k_means(
                key=update_keys-mean_key,   # centering to 0, (batch_size*group_num, THRESHOLD_LENGTH, dim)
                value=update_values,        # (batch_size*group_num, THRESHOLD_LENGTH, dim)
                num_centroids=self.n_centroids_per_update_segment,
                num_segments=1,
            )
            _centroids += mean_key
            assert _centroids.shape[-2] == _value_sum.shape[-2] == _cluster_size.shape[-1] == _clusters.shape[-2] == self.n_centroids_per_update_segment

            # append to meta index
            self.centroids[ldx] = torch.cat((self.centroids[ldx], _centroids), dim=1)  # (batch_szie*group_num, new_n_centroids, dim)
            self.value_sum[ldx] = torch.cat((self.value_sum[ldx], _value_sum), dim=1)  # (batch_szie*group_num, new_n_centroids, dim)
            self.centroids_mask[ldx] = torch.cat((self.centroids_mask[ldx], _cluster_size == 0), dim=1) # (batch_szie*group_num, new_n_centroids)
            self.cluster_size[ldx] = torch.cat((self.cluster_size[ldx], _cluster_size.to(self.dtype)), dim=1) # (batch_szie*group_num, new_n_centroids)
            assert self.centroids[ldx].shape[-2] == self.value_sum[ldx].shape[-2] == self.centroids_mask[ldx].shape[-1] == self.cluster_size[ldx].shape[-1] == self.n_centroids + self.n_centroids_per_update_segment

            # update wave buffer
            self.copyevents[self.layer_mapping[str(ldx)]].synchronize()
            self.wave_buffer[ldx].update_kv(
                self.offload_update_keys,           # (batch_size*group_num, THRESHOLD_LENGTH, dim)
                self.offload_update_values,         # (batch_size*group_num, THRESHOLD_LENGTH, dim)
                _clusters.cpu().contiguous(),       # (batch_size*group_num, n_centroids_per_update_segment, max_cluster_size)
                _cluster_size.cpu().contiguous()    # (batch_size*group_num, n_centroids_per_update_segment)
            )
        torch.cuda.set_device(self.layer_mapping[str(0)])
        
        # update n_centroids
        self.n_centroids += self.n_centroids_per_update_segment
        # re-allocate layer-share buffer for batch_gemm_softmax kernel
        self.gemm_o = torch.zeros((self.batch_size, self.kv_head, self.group_size, self.n_centroids), 
                                  device=self.layer_mapping[str(0)], dtype=self.dtype).contiguous()
        self.softmax_o = torch.zeros((self.batch_size*self.kv_head, self.group_size, self.n_centroids),
                                     device=self.layer_mapping[str(0)], dtype=self.dtype).contiguous()
        self.norm = torch.zeros((self.batch_size*self.kv_head, self.group_size, (self.n_centroids+256-1)//256),
                                 device=self.layer_mapping[str(0)], dtype=torch.float32).contiguous()
        self.sum = torch.zeros((self.batch_size*self.kv_head, self.group_size, (self.n_centroids+256-1)//256),
                                device=self.layer_mapping[str(0)], dtype=torch.float32).contiguous()
        # reset static pattern
        self.static_pattern_total = self.static_pattern_start + self.static_pattern_end


    def decode_update_kv_cache(self,
        key_states,         # (bs, length(=1), group_num, dim)
        value_states,       # (bs, length(=1), group_num, dim)
        layer_idx
    ):
        # index update
        if self.static_pattern_total == self.static_pattern_start + self.static_pattern_end + THRESHOLD_LENGTH:
            # print("Updating KV cache ...")
            self._update_kv_cache()
            # print("KV cache updated, continue decoding ...")

        # append newly generated token to the steady zone
        self.steady_zone_keys[layer_idx][:, :, self.static_pattern_total, :] = key_states[:, 0, :, :]
        self.steady_zone_values[layer_idx][:, :, self.static_pattern_total, :] = value_states[:, 0, :, :]

        if layer_idx == self.layer_num - 1:
            self.context += 1
            self.static_pattern_total += 1

        return None, None   # no use the return value
    

    def compute(self, queries, layer_idx):
        """
        queries: query vector, shape: (batch_size, 1, head_num, dim), gpu torch tensor
        """
        # assert queries.size(0) == self.batch_size
        # assert queries.size(1) == 1
        # assert queries.size(2) == self.kv_head * self.group_size == self.num_heads
        # assert queries.size(3) == self.head_dim

        static_len = self.static_pattern_total if layer_idx == self.layer_num - 1 else self.static_pattern_total + 1

        # search for TopK centroids (either reuse prefill selection, or fallback to per-token search)
        if self.use_prefill_topk and self._prefill_topk_ready[layer_idx]:
            # CPU pinned -> CPU pinned copy for wave_buffer consumption
            self.cluster_ids.copy_(self.prefill_cluster_ids[layer_idx])
            cI = self.prefill_cI[layer_idx]
        else:
            batch_gemm_softmax(queries, self.centroids[layer_idx], self.gemm_o, self.norm, self.sum, self.softmax_o,
                               self.batch_groups, self.group_size, self.n_centroids, self.head_dim,
                               self.RSQRT_DIM, 0)       # [batch_size*group_num, group_size, n_centroids]
            dist = torch.sum(self.softmax_o, dim=1)     # [batch_size*group_num, n_centroids]
            dist.masked_fill_(self.centroids_mask[layer_idx], self.DTYPE_MIN)
            cI = torch.topk(dist, self.max_compute_cluster_num, dim=-1, largest=True, sorted=True)[1] # [batch_size*group_num, max_consider_cluster]
            self.cluster_ids.copy_(cI[..., :self.nprobe])

        # estimation zone computation
        if self.es_cluster_num > 0:
            gather_copy_vectors(self.centroids[layer_idx], self.es_centroids, 
                                self.value_sum[layer_idx], self.es_value_sum, 
                                self.cluster_size[layer_idx], self.es_cluster_size,
                                cI, self.batch_groups, self.n_centroids, self.es_cluster_num, 
                                self.max_compute_cluster_num, self.nprobe, self.es_cluster_num)
            
            es_out, es_lse = weighted_flash_decoding(
                queries.view(self.batch_groups, 1, self.group_size, self.head_dim), 
                self.es_centroids,       # [batch_size*group_num, es_cluster, 1, dim]
                self.es_value_sum,       # [batch_size*group_num, es_cluster, 1, dim]
                self.es_cluster_size,    # [batch_size*group_num, 1, 1, es_cluster]
                previous_out=None, previous_lse=None,
                return_softmax_lse=True)
        else:
            es_out, es_lse = None, None
        
        # cache access and submit cache update tasks to thread pool
        self.wave_buffer[layer_idx].batch_access()

        # assemble the execution buffer
        gather_copy_and_concat(self.steady_zone_keys[layer_idx], self.list_keys[layer_idx], self.cache_keys[layer_idx], self.execution_buffer_keys, 
                               self.steady_zone_values[layer_idx], self.list_values[layer_idx], self.cache_values[layer_idx], self.execution_buffer_values,
                               self.miss_unit_idices[layer_idx], self.miss_unit_sizes[layer_idx], self.miss_unit_sizes_cumsum[layer_idx], self.miss_num_units[layer_idx],
                               self.hit_unit_idices[layer_idx], self.hit_unit_sizes[layer_idx], self.hit_unit_sizes_cumsum[layer_idx], self.hit_num_units[layer_idx],
                               self.valid_lengths, self.batch_groups, 
                               self.static_stride, self.list_stride, self.cache_stride,
                               self.execution_stride, self.buffer_size, static_len)

        if self.sparse_stats_enable:
            self._update_sparse_stats(
                queries=queries,
                layer_idx=layer_idx
            )

        # flash attention for retrieve zone and steady zone, merge the estimation zone results at the same time
        attn_out = weighted_flash_decoding(
            queries.view(self.batch_groups, 1, self.group_size, self.head_dim), 
            self.execution_buffer_keys,    # (batch_size*group_num, execution_stride, 1, dim)
            self.execution_buffer_values,  # (batch_size*group_num, execution_stride, 1, dim)
            previous_out=es_out,
            previous_lse=es_lse,
            cache_seqlens=self.valid_lengths,
            return_softmax_lse=False
        )

        # admiss pages from execution buffer to GPU cache
        self.wave_buffer[layer_idx].sync()  # wait for update LRU finish
        gather_copy_and_scatter(self.execution_buffer_keys, self.cache_keys[layer_idx], self.execution_buffer_values, self.cache_values[layer_idx],
                                self.update_buffer_indices[layer_idx], self.update_unit_sizes[layer_idx], self.update_cache_indices[layer_idx], 
                                self.update_num_units[layer_idx], self.batch_groups, self.execution_stride, self.cache_stride,
                                self.buffer_size, static_len)

        return attn_out.view(self.batch_size, 1, self.num_heads, self.head_dim)

    def _update_sparse_stats(self, queries, layer_idx):
        if self.sparse_sum is None or self.sparse_count is None:
            return
        ratio = float(self.sparse_topk_ratio)
        if ratio <= 0 or ratio > 1:
            return

        with torch.no_grad():
            q = queries.view(self.batch_groups, 1, self.group_size, self.head_dim).squeeze(1)
            k = self.execution_buffer_keys.squeeze(2)
            valid_lengths = self.valid_lengths
            device = q.device

            sum_per_group = torch.zeros((self.kv_head, self.group_size), device=device, dtype=torch.float32)
            count_per_group = torch.zeros((self.kv_head,), device=device, dtype=torch.int64)

            for bg in range(self.batch_groups):
                vlen = int(valid_lengths[bg].item())
                if vlen <= 0:
                    continue
                k_bg = k[bg, :vlen, :]
                q_bg = q[bg]
                scores = torch.matmul(q_bg, k_bg.transpose(0, 1)) * self.RSQRT_DIM
                attn = torch.softmax(scores, dim=-1)
                topk = max(1, int(math.ceil(vlen * ratio)))
                topk_vals = torch.topk(attn, k=topk, dim=-1).values
                sparse_error = 1.0 - topk_vals.sum(dim=-1)
                gdx = bg % self.kv_head
                sum_per_group[gdx] += sparse_error
                count_per_group[gdx] += 1

            if torch.sum(count_per_group).item() == 0:
                return

            sum_heads = sum_per_group.reshape(-1).double().cpu()
            count_heads = count_per_group.view(self.kv_head, 1).expand(self.kv_head, self.group_size).reshape(-1).cpu()
            self.sparse_sum[layer_idx] += sum_heads
            self.sparse_count[layer_idx] += count_heads

    def save_sparse_stats(self):
        if self.sparse_sum is None or self.sparse_count is None:
            return
        if torch.sum(self.sparse_count).item() == 0:
            return

        output_dir = self.sparse_output_dir or os.getcwd()
        os.makedirs(output_dir, exist_ok=True)

        sparse_sum = self.sparse_sum.numpy()
        sparse_count = np.maximum(self.sparse_count.numpy(), 1)
        layer_head = sparse_sum / sparse_count
        layer_avg = np.mean(layer_head, axis=1)

        np.savetxt(os.path.join(output_dir, "sparse_error_layer_head.csv"), layer_head, delimiter=",")
        np.savetxt(os.path.join(output_dir, "sparse_error_layer.csv"), layer_avg[None, :], delimiter=",")

        plt.figure(figsize=(max(6, self.num_heads * 0.35), max(4, self.layer_num * 0.25)))
        plt.imshow(layer_head, aspect="auto", cmap="viridis")
        plt.colorbar(label="Sparse Error")
        plt.xlabel("Head")
        plt.ylabel("Layer")
        plt.title("Sparse Error Heatmap (Layer x Head)")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "sparse_error_layer_head_heatmap.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(max(6, self.layer_num * 0.25), 2.5))
        plt.imshow(layer_avg[None, :], aspect="auto", cmap="viridis")
        plt.colorbar(label="Sparse Error")
        plt.xlabel("Layer")
        plt.yticks([])
        plt.title("Sparse Error Heatmap (Layer)")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "sparse_error_layer_heatmap.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(max(6, self.layer_num * 0.25), 3.0))
        plt.plot(np.arange(self.layer_num), layer_avg, marker="o", linewidth=1.5)
        plt.xlabel("Layer")
        plt.ylabel("Sparse Error")
        plt.title("Sparse Error by Layer")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "sparse_error_layer_line.png"), dpi=200)
        plt.close()

        report_path = os.path.join(output_dir, "sparse_error_report.txt")
        topk = max(self.sparse_report_topk, 1)
        sorted_idx = np.argsort(layer_avg)
        sparse_layers = sorted_idx[:topk].tolist()
        dense_layers = sorted_idx[::-1][:topk].tolist()
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("Sparse Error Report\n")
            f.write(f"Layers: {self.layer_num}, Heads: {self.num_heads}\n")
            f.write(f"Top-k ratio: {self.sparse_topk_ratio}\n")
            f.write(f"Mean: {layer_avg.mean():.6f}, Std: {layer_avg.std():.6f}\n\n")
            f.write(f"Most sparse layers (lowest error), top {topk}:\n")
            for ldx in sparse_layers:
                f.write(f"  Layer {ldx}: {layer_avg[ldx]:.6f}\n")
            f.write(f"\nMost dense layers (highest error), top {topk}:\n")
            for ldx in dense_layers:
                f.write(f"  Layer {ldx}: {layer_avg[ldx]:.6f}\n")

    def _prepare_prefill_topk(self):
        """
        Compute topk cluster ids once after prefill, using cached last-x query vectors and per-layer centroids.
        Stores:
          - self.prefill_cluster_ids[layer_idx] (CPU pinned): [batch_groups, nprobe]
          - self.prefill_cI[layer_idx] (GPU): [batch_groups, max_compute_cluster_num]
        """
        # Note: This runs before decoding starts. It's OK to temporarily move the shared gemm/softmax buffers
        # across devices; decoding will move them as needed.
        for ldx in range(self.layer_num):
            device = self.layer_mapping[str(ldx)]
            torch.cuda.set_device(device)

            # move shared buffers to this layer's device if needed
            if self.gemm_o.device != torch.device(device):
                self.gemm_o = self.gemm_o.to(device)
                self.softmax_o = self.softmax_o.to(device)
                self.norm = self.norm.to(device)
                self.sum = self.sum.to(device)
                self.es_centroids = self.es_centroids.to(device)
                self.es_value_sum = self.es_value_sum.to(device)
                self.es_cluster_size = self.es_cluster_size.to(device)

            # move cached query window to GPU
            q_cache_cpu = self.prefill_query_cache[ldx]  # [batch, x, heads, dim] on CPU pinned
            q_cache = q_cache_cpu.to(device, non_blocking=True).contiguous()

            # build token-active mask per batch (right-aligned)
            # shape: [batch, x] bool
            x = self.prefill_topk_query_window
            lens = self.prefill_query_lens.to(device, non_blocking=True)  # [batch]
            pos = torch.arange(x, device=device, dtype=torch.int32).view(1, x)  # [1, x]
            active_bt = pos >= (x - lens.view(self.batch_size, 1))  # right-aligned valid tokens
            # expand to batch_groups (batch_size * kv_head)
            active_bg = active_bt.repeat_interleave(self.kv_head, dim=0)  # [batch_groups, x]

            # accumulate dist over tokens (float32 for stability)
            dist_acc = torch.zeros((self.batch_groups, self.n_centroids), device=device, dtype=torch.float32)
            cnt = torch.zeros((self.batch_groups, 1), device=device, dtype=torch.float32)

            for t in range(x):
                if not torch.any(active_bg[:, t]):
                    continue
                # q_cache: [batch, x, num_heads, dim]
                # Use the same format as original code: (batch_size, 1, head_num, dim)
                q_t = q_cache[:, t:t+1, :, :].contiguous()  # [batch, 1, num_heads, dim]
                batch_gemm_softmax(
                    q_t, self.centroids[ldx], self.gemm_o, self.norm, self.sum, self.softmax_o,
                    self.batch_groups, self.group_size, self.n_centroids, self.head_dim,
                    self.RSQRT_DIM, 0
                )
                dist_t = torch.sum(self.softmax_o, dim=1).to(torch.float32)  # [batch_groups, n_centroids]
                mask_t = active_bg[:, t].to(torch.float32).view(self.batch_groups, 1)
                dist_acc += dist_t * mask_t
                cnt += mask_t

            # avoid div-by-zero (shouldn't happen for normal prompts, but keep safe)
            cnt = torch.clamp(cnt, min=1.0)
            dist_acc = dist_acc / cnt
            dist_acc.masked_fill_(self.centroids_mask[ldx], float(self.DTYPE_MIN))

            cI = torch.topk(dist_acc, self.max_compute_cluster_num, dim=-1, largest=True, sorted=True)[1].contiguous()
            self.prefill_cI[ldx] = cI
            # GPU -> CPU pinned copy for wave buffer
            self.prefill_cluster_ids[ldx].copy_(cI[..., :self.nprobe], non_blocking=True)
            self._prefill_topk_ready[ldx] = True

            # report hit-rate for important tokens
            self._report_important_hit_rate(ldx, cI)

    def _report_important_hit_rate(self, layer_idx, cI):
        if not self.debug_important_enable or not self.debug_important_positions:
            return
        if not self.debug_important_labels:
            return

        labels = self.debug_important_labels
        group_size = self.group_size
        kv_head = self.kv_head
        cI_cpu = cI.detach().cpu()

        for batch_idx in range(self.batch_size):
            for gdx in range(kv_head):
                bg = batch_idx * kv_head + gdx
                selected = set(cI_cpu[bg].tolist())

                label_stats = []
                total_hit = 0
                total_total = 0
                total_in_range = 0
                total_out = 0

                for label_idx, label in enumerate(labels):
                    total_positions = len(self.debug_important_positions[batch_idx][label_idx])
                    in_range = len(self.debug_important_mid_positions[layer_idx][batch_idx][label_idx])
                    out_range = self.debug_important_out_of_range[layer_idx][batch_idx][label_idx]
                    cluster_ids = self.debug_important_cluster_ids[layer_idx][batch_idx][label_idx][gdx]
                    hit = sum(1 for cid in cluster_ids if cid in selected)

                    total_hit += hit
                    total_total += total_positions
                    total_in_range += in_range
                    total_out += out_range

                    rate_total = (hit / total_positions) if total_positions > 0 else 0.0
                    label_stats.append(
                        f"{label} hit={hit}/{total_positions} (in={in_range},out={out_range},rate={rate_total:.4f})"
                    )

                total_rate = (total_hit / total_total) if total_total > 0 else 0.0
                total_in_rate = (total_hit / total_in_range) if total_in_range > 0 else 0.0
                summary = (
                    f"total hit={total_hit}/{total_total} (in={total_in_range},out={total_out},"
                    f"rate={total_rate:.4f},in_rate={total_in_rate:.4f})"
                )

                for hdx in range(gdx * group_size, (gdx + 1) * group_size):
                    print(
                        f"[Important HitRate] Layer {layer_idx} Batch {batch_idx} Head {hdx} (group {gdx}): "
                        + " | ".join(label_stats + [summary])
                    )
