import math
import threading
import os
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from retroinfer_kernels import ThreadPool, WaveBufferCPU
from retroinfer_kernels import gather_copy_and_concat, gather_copy_and_scatter, gather_copy_vectors, batch_gemm_softmax
# diagnostic helpers are imported lazily to avoid import-time failures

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
        # Enable defensive clamping for indices to avoid illegal memory access.
        # Can be disabled by setting RETROINFER_SAFE=0 in the environment.
        self.safe_mode = os.environ.get("RETROINFER_SAFE", "1") != "0"
        # Enable debug logs and sync points for error localization.
        self.debug_mode = os.environ.get("RETROINFER_DEBUG", "0") != "0"
        # Move index tensors to GPU before CUDA kernels to avoid host-pointer access.
        # Can be disabled by setting RETROINFER_INDEX_GPU=0 in the environment.
        self.index_on_gpu = os.environ.get("RETROINFER_INDEX_GPU", "1") != "0"
        # Verify host-memory access issue: copy list_kv to GPU before kernel.
        # Enable via RETROINFER_LIST_GPU=1. Keep off by default.
        self.list_on_gpu = os.environ.get("RETROINFER_LIST_GPU", "0") == "1"
        self._index_gpu_buffers = {}
        self._list_gpu_buffers = {}
        # diag watcher controls
        self._diag_watcher_started = False
        self._diag_watcher_stop = False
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

        # start background diag watcher if debug mode is enabled
        if self.debug_mode and not self._diag_watcher_started:
            self._diag_watcher_started = True
            t = threading.Thread(target=self._diag_watcher, daemon=True)
            t.start()


    def _debug_log(self, message: str):
        if self.debug_mode:
            print(f"[RetroInfer][debug] {message}", flush=True)

    def _diag_watcher(self):
        """
        Background thread that periodically polls the device diagnostic buffer
        and saves it to disk when entries are observed. Runs only in debug_mode.
        """
        try:
            while not self._diag_watcher_stop:
                try:
                    diag = self._get_device_diag()
                    if diag is not None and hasattr(diag, 'numel') and diag.numel() > 0:
                        try:
                            diag_fname = os.path.join(os.getcwd(), f"retroinfer_device_diag_pid{os.getpid()}_watch_{int(time.time())}.npz")
                            np.savez_compressed(diag_fname, diag=diag.numpy())
                            self._debug_log(f"diag_watcher wrote device diag to {diag_fname}")
                            # once we captured diagnostics, stop watching
                            break
                        except Exception:
                            self._debug_log("diag_watcher failed to persist device diag")
                except Exception:
                    pass
                time.sleep(0.5)
        except Exception:
            pass

    def _debug_tensor_stats(self, name: str, tensor: torch.Tensor):
        if not self.debug_mode:
            return
        try:
            shape = tuple(tensor.shape)
            dtype = tensor.dtype
            device = tensor.device
            if tensor.numel() == 0:
                self._debug_log(f"{name}: empty shape={shape} dtype={dtype} device={device}")
                return
            tmin = tensor.min().item()
            tmax = tensor.max().item()
            self._debug_log(f"{name}: shape={shape} dtype={dtype} device={device} min={tmin} max={tmax}")
        except Exception as exc:
            self._debug_log(f"{name}: stats failed: {exc}")

    def _clear_device_diag(self):
        try:
            from retroinfer_kernels import retro_clear_diag
            retro_clear_diag()
        except Exception:
            pass

    def _get_device_diag(self):
        try:
            from retroinfer_kernels import retro_get_diag
            return retro_get_diag()
        except Exception:
            return None

    def _get_index_gpu_buffers(self, layer_idx: int, device: str):
        if not self.index_on_gpu:
            return None
        buffers = self._index_gpu_buffers.get(layer_idx)
        if buffers is not None:
            return buffers
        buffers = {
            "miss_unit_idices": torch.empty_like(self.miss_unit_idices[layer_idx], device=device),
            "miss_unit_sizes": torch.empty_like(self.miss_unit_sizes[layer_idx], device=device),
            "miss_unit_sizes_cumsum": torch.empty_like(self.miss_unit_sizes_cumsum[layer_idx], device=device),
            "miss_num_units": torch.empty_like(self.miss_num_units[layer_idx], device=device),
            "hit_unit_idices": torch.empty_like(self.hit_unit_idices[layer_idx], device=device),
            "hit_unit_sizes": torch.empty_like(self.hit_unit_sizes[layer_idx], device=device),
            "hit_unit_sizes_cumsum": torch.empty_like(self.hit_unit_sizes_cumsum[layer_idx], device=device),
            "hit_num_units": torch.empty_like(self.hit_num_units[layer_idx], device=device),
            "update_buffer_indices": torch.empty_like(self.update_buffer_indices[layer_idx], device=device),
            "update_unit_sizes": torch.empty_like(self.update_unit_sizes[layer_idx], device=device),
            "update_cache_indices": torch.empty_like(self.update_cache_indices[layer_idx], device=device),
            "update_num_units": torch.empty_like(self.update_num_units[layer_idx], device=device),
        }
        self._index_gpu_buffers[layer_idx] = buffers
        return buffers

    # call device diag helpers before kernel launch to reset state
    def _prepare_device_diag(self):
        if self.debug_mode:
            self._debug_log("Clearing device diagnostic buffer")
        self._clear_device_diag()

    def _get_list_gpu_buffers(self, layer_idx: int, device: str):
        if not self.list_on_gpu:
            return None
        buffers = self._list_gpu_buffers.get(layer_idx)
        if buffers is not None:
            return buffers
        buffers = {
            "list_keys": torch.empty_like(self.list_keys[layer_idx], device=device),
            "list_values": torch.empty_like(self.list_values[layer_idx], device=device),
        }
        self._list_gpu_buffers[layer_idx] = buffers
        return buffers

    def _clamp_copy_indices(self, layer_idx: int):
        if not self.safe_mode:
            return
        # Clamp indices/sizes used by CUDA gather kernels to valid ranges.
        list_max = max(int(self.list_stride) - 1, 0)
        cache_max = max(int(self.cache_stride) - 1, 0)
        buf_max = max(int(self.buffer_size * self.page_size), 0)
        page_max = max(int(self.page_size), 0)
        units_max = max(int(self.buffer_size), 0)

        self.miss_unit_idices[layer_idx].clamp_(min=0, max=list_max)
        self.hit_unit_idices[layer_idx].clamp_(min=0, max=cache_max)
        self.miss_unit_sizes[layer_idx].clamp_(min=0, max=page_max)
        self.hit_unit_sizes[layer_idx].clamp_(min=0, max=page_max)
        # Ensure src2 (list) copy size does not exceed list bounds.
        miss_max_src = list_max - self.miss_unit_idices[layer_idx]
        miss_max_src.clamp_(min=0)
        torch.minimum(
            self.miss_unit_sizes[layer_idx],
            miss_max_src,
            out=self.miss_unit_sizes[layer_idx],
        )
        # Recompute cumsum to avoid inconsistent offsets.
        miss_sizes = self.miss_unit_sizes[layer_idx].to(torch.int64)
        hit_sizes = self.hit_unit_sizes[layer_idx].to(torch.int64)
        miss_cumsum = torch.cumsum(miss_sizes, dim=1) - miss_sizes
        hit_cumsum = torch.cumsum(hit_sizes, dim=1) - hit_sizes
        if buf_max >= 0:
            miss_max_allowed = (buf_max - miss_sizes).clamp(min=0)
            hit_max_allowed = (buf_max - hit_sizes).clamp(min=0)
            miss_cumsum = torch.minimum(miss_cumsum, miss_max_allowed)
            hit_cumsum = torch.minimum(hit_cumsum, hit_max_allowed)
        self.miss_unit_sizes_cumsum[layer_idx].copy_(miss_cumsum.to(torch.int32))
        self.hit_unit_sizes_cumsum[layer_idx].copy_(hit_cumsum.to(torch.int32))
        self.miss_num_units[layer_idx].clamp_(min=0, max=units_max)
        self.hit_num_units[layer_idx].clamp_(min=0, max=units_max)

    def _validate_gather_inputs(self, layer_idx: int, list_keys, list_values, miss_unit_idices, 
                                miss_unit_sizes, miss_unit_sizes_cumsum, miss_num_units,
                                hit_unit_idices, hit_unit_sizes, hit_unit_sizes_cumsum, 
                                hit_num_units, static_len):
        """
        Comprehensive pre-kernel validation of all gather_copy_and_concat input parameters.
        Checks for out-of-bounds indices and invalid configurations.
        """
        errors = []
        warnings = []
        
        try:
            # 1. Validate data buffer dimensions and devices
            self._debug_log("[VALIDATE] Checking data buffer dimensions...")
            
            # steady_zone check: (batch, kv_head, stride, dim)
            sz_shape = self.steady_zone_keys[layer_idx].shape
            if len(sz_shape) != 4:
                errors.append(f"steady_zone_keys wrong shape: {sz_shape}, expected (batch, kv_head, stride, dim)")
            if sz_shape[-1] != self.head_dim:
                errors.append(f"steady_zone_keys head_dim {sz_shape[-1]} != {self.head_dim}")
            if self.static_stride > 0 and static_len > sz_shape[2]:
                errors.append(f"static_len {static_len} > steady_zone_keys stride {sz_shape[2]}")
            self._debug_log(f"[VALIDATE] steady_zone_keys: shape={sz_shape}, static_len={static_len}")
            
            # list_keys check: (batch, kv_head, list_stride, dim) - NOT (batch*heads, stride, 1, dim)
            lk_shape = list_keys.shape
            if len(lk_shape) != 4:
                errors.append(f"list_keys wrong shape: {lk_shape}, expected (batch, kv_head, list_stride, dim)")
            if lk_shape[-1] != self.head_dim:
                errors.append(f"list_keys head_dim {lk_shape[-1]} != {self.head_dim}")
            if lk_shape[1] * lk_shape[2] != int(self.batch_size * self.kv_head * self.list_stride):
                # list_keys might be (batch, kv_head, list_stride, dim) or reshaped
                # Check that total elements match up to the stride dimension
                if lk_shape[0] == self.batch_size and lk_shape[1] == self.kv_head:
                    if lk_shape[2] != int(self.list_stride):
                        errors.append(f"list_keys stride {lk_shape[2]} != list_stride {int(self.list_stride)}")
            self._debug_log(f"[VALIDATE] list_keys: shape={lk_shape}, expected list_stride={int(self.list_stride)}")
            
            # cache_keys check: (batch, kv_head, cache_size, page_size, dim)
            ck_shape = self.cache_keys[layer_idx].shape
            if len(ck_shape) != 5:
                errors.append(f"cache_keys wrong shape: {ck_shape}, expected (batch, kv_head, cache_size, page_size, dim)")
            if ck_shape[-1] != self.head_dim:
                errors.append(f"cache_keys head_dim {ck_shape[-1]} != {self.head_dim}")
            # cache_stride should be cache_size * page_size (from initialization)
            # Verify consistency with actual shape
            if ck_shape[0] == self.batch_size and ck_shape[1] == self.kv_head:
                expected_cache_stride = ck_shape[2]  # cache_size, not cache_size * page_size
                if expected_cache_stride != int(self.cache_stride):
                    # Note: cache_stride is set to cache_size in prepare_cache()
                    self._debug_log(f"[VALIDATE] cache_keys shape={ck_shape} cache_stride={int(self.cache_stride)} (page_size={ck_shape[3]})")
            self._debug_log(f"[VALIDATE] cache_keys: shape={ck_shape}, cache_stride={int(self.cache_stride)}")
            
            # execution_buffer check: (batch*kv_head, stride, 1, dim)
            eb_shape = self.execution_buffer_keys.shape
            if len(eb_shape) != 4:
                errors.append(f"execution_buffer_keys wrong shape: {eb_shape}, expected (batch*kv_head, stride, 1, dim)")
            if eb_shape[-1] != self.head_dim:
                errors.append(f"execution_buffer_keys head_dim {eb_shape[-1]} != {self.head_dim}")
            if eb_shape[0] != int(self.batch_size * self.kv_head):
                errors.append(f"execution_buffer_keys batch*kv_head {eb_shape[0]} != {int(self.batch_size * self.kv_head)}")
            if eb_shape[1] != int(self.execution_stride):
                errors.append(f"execution_buffer_keys stride {eb_shape[1]} != execution_stride {int(self.execution_stride)}")
            self._debug_log(f"[VALIDATE] execution_buffer_keys: shape={eb_shape}, execution_stride={int(self.execution_stride)}")
            
            # 2. Validate index array dimensions
            self._debug_log("[VALIDATE] Checking index array dimensions...")
            batch_groups = int(self.batch_groups)
            
            for idx_name, idx_tensor in [
                ("miss_unit_idices", miss_unit_idices),
                ("hit_unit_idices", hit_unit_idices),
                ("miss_unit_sizes", miss_unit_sizes),
                ("hit_unit_sizes", hit_unit_sizes),
                ("miss_unit_sizes_cumsum", miss_unit_sizes_cumsum),
                ("hit_unit_sizes_cumsum", hit_unit_sizes_cumsum),
            ]:
                if idx_tensor.shape[0] != batch_groups:
                    errors.append(f"{idx_name} batch_groups {idx_tensor.shape[0]} != {batch_groups}")
                if len(idx_tensor.shape) != 2:
                    errors.append(f"{idx_name} wrong dimensions: {idx_tensor.shape}, expected (batch_groups, buffer_size)")
            
            for cnt_name, cnt_tensor in [
                ("miss_num_units", miss_num_units),
                ("hit_num_units", hit_num_units),
            ]:
                if cnt_tensor.shape[0] != batch_groups:
                    errors.append(f"{cnt_name} batch_groups {cnt_tensor.shape[0]} != {batch_groups}")
                if len(cnt_tensor.shape) != 1:
                    errors.append(f"{cnt_name} wrong dimensions: {cnt_tensor.shape}, expected (batch_groups,)")
            
            self._debug_log(f"[VALIDATE] Index arrays dimension check passed")
            
            # 3. Validate miss unit arrays (src2 = list)
            self._debug_log("[VALIDATE] Checking miss_unit arrays for list bounds...")
            list_max = int(self.list_stride)
            buf_max = int(self.buffer_size * self.page_size)
            
            miss_errors = []
            for g in range(batch_groups):
                num_units = int(miss_num_units[g].item())
                for j in range(num_units):
                    idx = int(miss_unit_idices[g, j].item())
                    size = int(miss_unit_sizes[g, j].item())
                    cumsum = int(miss_unit_sizes_cumsum[g, j].item())
                    
                    # Check source (list) bounds
                    if idx < 0:
                        miss_errors.append(f"miss_unit_idices[{g},{j}]={idx} < 0 (INVALID)")
                    if idx >= list_max:
                        miss_errors.append(f"miss_unit_idices[{g},{j}]={idx} >= list_max={list_max}")
                    if size < 0:
                        miss_errors.append(f"miss_unit_sizes[{g},{j}]={size} < 0 (INVALID)")
                    if size > 0 and idx + size > list_max:
                        miss_errors.append(f"miss_unit[{g},{j}]: idx={idx} + size={size} = {idx+size} > list_max={list_max}")
                    
                    # Check destination (execution buffer) bounds
                    if cumsum < 0:
                        miss_errors.append(f"miss_unit_sizes_cumsum[{g},{j}]={cumsum} < 0 (INVALID)")
                    if cumsum >= buf_max:
                        miss_errors.append(f"miss_unit_sizes_cumsum[{g},{j}]={cumsum} >= buf_max={buf_max}")
                    if size > 0 and cumsum + size > buf_max:
                        miss_errors.append(f"miss_unit[{g},{j}]: cumsum={cumsum} + size={size} = {cumsum+size} > buf_max={buf_max}")
            
            errors.extend(miss_errors)
            if not miss_errors:
                self._debug_log(f"[VALIDATE] miss_unit arrays passed all bounds checks")
            
            # 4. Validate hit unit arrays (src3 = cache)
            # Note: cache is actually flattened in the kernel to (batch*kv_head, cache_size*page_size, 1, dim)
            # So cache_max should be cache_size * page_size, not just cache_size
            self._debug_log("[VALIDATE] Checking hit_unit arrays for cache bounds...")
            # cache_stride is set to cache_size, but the actual flattened size is cache_size * page_size
            ck_shape = self.cache_keys[layer_idx].shape
            actual_cache_max = int(ck_shape[2] * ck_shape[3]) if len(ck_shape) >= 4 else int(self.cache_stride)
            
            hit_errors = []
            for g in range(batch_groups):
                num_units = int(hit_num_units[g].item())
                for j in range(num_units):
                    idx = int(hit_unit_idices[g, j].item())
                    size = int(hit_unit_sizes[g, j].item())
                    cumsum = int(hit_unit_sizes_cumsum[g, j].item())
                    
                    # Skip all-zero entries (unused in cache)
                    if idx == 0 and size == 0 and cumsum == 0:
                        continue
                    
                    # Check source (cache) bounds
                    if idx < 0:
                        hit_errors.append(f"hit_unit_idices[{g},{j}]={idx} < 0 (INVALID)")
                    if idx >= actual_cache_max:
                        hit_errors.append(f"hit_unit_idices[{g},{j}]={idx} >= cache_max={actual_cache_max}")
                    if size < 0:
                        hit_errors.append(f"hit_unit_sizes[{g},{j}]={size} < 0 (INVALID)")
                    if size > 0 and idx + size > actual_cache_max:
                        hit_errors.append(f"hit_unit[{g},{j}]: idx={idx} + size={size} = {idx+size} > cache_max={actual_cache_max}")
                    
                    # Check destination (execution buffer) bounds
                    if cumsum < 0:
                        hit_errors.append(f"hit_unit_sizes_cumsum[{g},{j}]={cumsum} < 0 (INVALID)")
                    if cumsum >= buf_max:
                        hit_errors.append(f"hit_unit_sizes_cumsum[{g},{j}]={cumsum} >= buf_max={buf_max}")
                    if size > 0 and cumsum + size > buf_max:
                        hit_errors.append(f"hit_unit[{g},{j}]: cumsum={cumsum} + size={size} = {cumsum+size} > buf_max={buf_max}")
            
            errors.extend(hit_errors)
            if not hit_errors:
                self._debug_log(f"[VALIDATE] hit_unit arrays passed all bounds checks")
            
            # 5. Validate num_units counts
            self._debug_log("[VALIDATE] Checking num_units counts...")
            buffer_size = int(self.buffer_size)
            for g in range(batch_groups):
                miss_cnt = int(miss_num_units[g].item())
                hit_cnt = int(hit_num_units[g].item())
                if miss_cnt < 0 or miss_cnt > buffer_size:
                    errors.append(f"miss_num_units[{g}]={miss_cnt} out of range [0, {buffer_size}]")
                if hit_cnt < 0 or hit_cnt > buffer_size:
                    errors.append(f"hit_num_units[{g}]={hit_cnt} out of range [0, {buffer_size}]")
            
            self._debug_log(f"[VALIDATE] num_units counts validation passed")
            
            # 6. Validate valid_lengths
            self._debug_log("[VALIDATE] Checking valid_lengths...")
            for g in range(batch_groups):
                vlen = int(self.valid_lengths[g].item())
                if vlen < 0:
                    errors.append(f"valid_lengths[{g}]={vlen} < 0 (INVALID)")
                if vlen > int(self.execution_stride):
                    warnings.append(f"valid_lengths[{g}]={vlen} > execution_stride={int(self.execution_stride)}")
            
            self._debug_log(f"[VALIDATE] valid_lengths validation passed")
            
        except Exception as exc:
            errors.append(f"Validation logic failed: {exc}")
        
        # Report results
        if warnings:
            for warn in warnings:
                self._debug_log(f"[VALIDATE WARNING] {warn}")
        
        if errors:
            error_msg = "\n".join([f"  - {e}" for e in errors[:20]])
            if len(errors) > 20:
                error_msg += f"\n  ... and {len(errors)-20} more errors"
            self._debug_log(f"[VALIDATE FAILED] Found {len(errors)} errors in gather_copy_and_concat inputs:\n{error_msg}")
            raise RuntimeError(f"gather_copy_and_concat input validation failed: {len(errors)} errors found")
        else:
            self._debug_log(f"[VALIDATE SUCCESS] All gather_copy_and_concat inputs validated successfully")

    def _print_gather_tensor_contents(self, layer_idx, 
                                      miss_unit_idices, miss_unit_sizes, miss_unit_sizes_cumsum, miss_num_units,
                                      hit_unit_idices, hit_unit_sizes, hit_unit_sizes_cumsum, hit_num_units):
        """
        Print the complete contents of all gather tensors for detailed inspection.
        """
        self._debug_log("="*80)
        self._debug_log(f"[TENSOR_CONTENTS] Layer {layer_idx} - Complete gather tensor contents")
        self._debug_log("="*80)
        
        try:
            # Convert all tensors to CPU numpy for inspection
            mu_idx = miss_unit_idices.to('cpu').numpy() if miss_unit_idices is not None else None
            mu_sz = miss_unit_sizes.to('cpu').numpy() if miss_unit_sizes is not None else None
            mu_csum = miss_unit_sizes_cumsum.to('cpu').numpy() if miss_unit_sizes_cumsum is not None else None
            mu_chunks = miss_num_units.to('cpu').numpy() if miss_num_units is not None else None
            
            hu_idx = hit_unit_idices.to('cpu').numpy() if hit_unit_idices is not None else None
            hu_sz = hit_unit_sizes.to('cpu').numpy() if hit_unit_sizes is not None else None
            hu_csum = hit_unit_sizes_cumsum.to('cpu').numpy() if hit_unit_sizes_cumsum is not None else None
            hu_chunks = hit_num_units.to('cpu').numpy() if hit_num_units is not None else None
            
            # Print MISS (SRC2/List) tensors
            self._debug_log("\n[MISS - SRC2/List]")
            self._debug_log(f"miss_unit_idices shape={mu_idx.shape if mu_idx is not None else None}, dtype={mu_idx.dtype if mu_idx is not None else None}")
            if mu_idx is not None:
                for g in range(min(mu_idx.shape[0], 8)):  # Print first 8 groups
                    num_units = int(mu_chunks[g]) if mu_chunks is not None else mu_idx.shape[1]
                    indices = mu_idx[g, :num_units].tolist()
                    self._debug_log(f"  Group {g}: {indices}")
            
            self._debug_log(f"miss_unit_sizes shape={mu_sz.shape if mu_sz is not None else None}, dtype={mu_sz.dtype if mu_sz is not None else None}")
            if mu_sz is not None:
                for g in range(min(mu_sz.shape[0], 8)):
                    num_units = int(mu_chunks[g]) if mu_chunks is not None else mu_sz.shape[1]
                    sizes = mu_sz[g, :num_units].tolist()
                    self._debug_log(f"  Group {g}: {sizes}")
            
            self._debug_log(f"miss_unit_sizes_cumsum shape={mu_csum.shape if mu_csum is not None else None}, dtype={mu_csum.dtype if mu_csum is not None else None}")
            if mu_csum is not None:
                for g in range(min(mu_csum.shape[0], 8)):
                    num_units = int(mu_chunks[g]) if mu_chunks is not None else mu_csum.shape[1]
                    cumsums = mu_csum[g, :num_units].tolist()
                    self._debug_log(f"  Group {g}: {cumsums}")
            
            self._debug_log(f"miss_num_units shape={mu_chunks.shape if mu_chunks is not None else None}, dtype={mu_chunks.dtype if mu_chunks is not None else None}")
            if mu_chunks is not None:
                chunks_list = mu_chunks.tolist()
                self._debug_log(f"  All groups: {chunks_list}")
            
            # Print HIT (SRC3/Cache) tensors
            self._debug_log("\n[HIT - SRC3/Cache]")
            self._debug_log(f"hit_unit_idices shape={hu_idx.shape if hu_idx is not None else None}, dtype={hu_idx.dtype if hu_idx is not None else None}")
            if hu_idx is not None:
                for g in range(min(hu_idx.shape[0], 8)):
                    num_units = int(hu_chunks[g]) if hu_chunks is not None else hu_idx.shape[1]
                    indices = hu_idx[g, :num_units].tolist()
                    self._debug_log(f"  Group {g}: {indices}")
            
            self._debug_log(f"hit_unit_sizes shape={hu_sz.shape if hu_sz is not None else None}, dtype={hu_sz.dtype if hu_sz is not None else None}")
            if hu_sz is not None:
                for g in range(min(hu_sz.shape[0], 8)):
                    num_units = int(hu_chunks[g]) if hu_chunks is not None else hu_sz.shape[1]
                    sizes = hu_sz[g, :num_units].tolist()
                    self._debug_log(f"  Group {g}: {sizes}")
            
            self._debug_log(f"hit_unit_sizes_cumsum shape={hu_csum.shape if hu_csum is not None else None}, dtype={hu_csum.dtype if hu_csum is not None else None}")
            if hu_csum is not None:
                for g in range(min(hu_csum.shape[0], 8)):
                    num_units = int(hu_chunks[g]) if hu_chunks is not None else hu_csum.shape[1]
                    cumsums = hu_csum[g, :num_units].tolist()
                    self._debug_log(f"  Group {g}: {cumsums}")
            
            self._debug_log(f"hit_num_units shape={hu_chunks.shape if hu_chunks is not None else None}, dtype={hu_chunks.dtype if hu_chunks is not None else None}")
            if hu_chunks is not None:
                chunks_list = hu_chunks.tolist()
                self._debug_log(f"  All groups: {chunks_list}")
            
            self._debug_log("="*80)
        except Exception as exc:
            self._debug_log(f"[TENSOR_CONTENTS] Error printing tensors: {exc}")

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
        self._debug_log(
            f"compute layer={layer_idx} static_len={static_len} "
            f"n_centroids={self.n_centroids} nprobe={self.nprobe} "
            f"max_compute={self.max_compute_cluster_num} es_cluster_num={self.es_cluster_num} "
            f"buffer_size={self.buffer_size} page_size={self.page_size} "
            f"list_stride={self.list_stride} cache_stride={self.cache_stride} "
            f"execution_stride={self.execution_stride} prefill_topk={self.use_prefill_topk}"
        )
        
        # Debug static_len calculation
        if self.debug_mode:
            self._debug_log(f"[static_len_debug] layer_idx={layer_idx} layer_num={self.layer_num} "
                          f"static_pattern_total={self.static_pattern_total} "
                          f"static_pattern_start={self.static_pattern_start} "
                          f"static_pattern_end={self.static_pattern_end} "
                          f"calculation: {static_len} {'(last_layer)' if layer_idx == self.layer_num - 1 else '(not_last_layer)'}")
        self._debug_tensor_stats("queries", queries)

        # search for TopK centroids (either reuse prefill selection, or fallback to per-token search)
        if self.use_prefill_topk and self._prefill_topk_ready[layer_idx]:
            # CPU pinned -> CPU pinned copy for wave_buffer consumption
            self.cluster_ids.copy_(self.prefill_cluster_ids[layer_idx])
            cI = self.prefill_cI[layer_idx]
            self._debug_tensor_stats("prefill_cluster_ids", self.cluster_ids)
        else:
            batch_gemm_softmax(queries, self.centroids[layer_idx], self.gemm_o, self.norm, self.sum, self.softmax_o,
                               self.batch_groups, self.group_size, self.n_centroids, self.head_dim,
                               self.RSQRT_DIM, 0)       # [batch_size*group_num, group_size, n_centroids]
            if self.debug_mode:
                torch.cuda.synchronize()
            dist = torch.sum(self.softmax_o, dim=1)     # [batch_size*group_num, n_centroids]
            dist.masked_fill_(self.centroids_mask[layer_idx], self.DTYPE_MIN)
            cI = torch.topk(dist, self.max_compute_cluster_num, dim=-1, largest=True, sorted=True)[1] # [batch_size*group_num, max_consider_cluster]
            self.cluster_ids.copy_(cI[..., :self.nprobe])
            self._debug_tensor_stats("cluster_ids", self.cluster_ids)

        # estimation zone computation
        if self.es_cluster_num > 0:
            gather_copy_vectors(self.centroids[layer_idx], self.es_centroids, 
                                self.value_sum[layer_idx], self.es_value_sum, 
                                self.cluster_size[layer_idx], self.es_cluster_size,
                                cI, self.batch_groups, self.n_centroids, self.es_cluster_num, 
                                self.max_compute_cluster_num, self.nprobe, self.es_cluster_num)
            if self.debug_mode:
                torch.cuda.synchronize()
            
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
        self._clamp_copy_indices(layer_idx)
        if self.index_on_gpu:
            buffers = self._get_index_gpu_buffers(layer_idx, self.execution_buffer_keys.device)
            buffers["miss_unit_idices"].copy_(self.miss_unit_idices[layer_idx], non_blocking=True)
            buffers["miss_unit_sizes"].copy_(self.miss_unit_sizes[layer_idx], non_blocking=True)
            buffers["miss_unit_sizes_cumsum"].copy_(self.miss_unit_sizes_cumsum[layer_idx], non_blocking=True)
            buffers["miss_num_units"].copy_(self.miss_num_units[layer_idx], non_blocking=True)
            buffers["hit_unit_idices"].copy_(self.hit_unit_idices[layer_idx], non_blocking=True)
            buffers["hit_unit_sizes"].copy_(self.hit_unit_sizes[layer_idx], non_blocking=True)
            buffers["hit_unit_sizes_cumsum"].copy_(self.hit_unit_sizes_cumsum[layer_idx], non_blocking=True)
            buffers["hit_num_units"].copy_(self.hit_num_units[layer_idx], non_blocking=True)
            miss_unit_idices = buffers["miss_unit_idices"]
            miss_unit_sizes = buffers["miss_unit_sizes"]
            miss_unit_sizes_cumsum = buffers["miss_unit_sizes_cumsum"]
            miss_num_units = buffers["miss_num_units"]
            hit_unit_idices = buffers["hit_unit_idices"]
            hit_unit_sizes = buffers["hit_unit_sizes"]
            hit_unit_sizes_cumsum = buffers["hit_unit_sizes_cumsum"]
            hit_num_units = buffers["hit_num_units"]
        else:
            miss_unit_idices = self.miss_unit_idices[layer_idx]
            miss_unit_sizes = self.miss_unit_sizes[layer_idx]
            miss_unit_sizes_cumsum = self.miss_unit_sizes_cumsum[layer_idx]
            miss_num_units = self.miss_num_units[layer_idx]
            hit_unit_idices = self.hit_unit_idices[layer_idx]
            hit_unit_sizes = self.hit_unit_sizes[layer_idx]
            hit_unit_sizes_cumsum = self.hit_unit_sizes_cumsum[layer_idx]
            hit_num_units = self.hit_num_units[layer_idx]

        self._debug_tensor_stats("miss_unit_idices", miss_unit_idices)
        self._debug_tensor_stats("hit_unit_idices", hit_unit_idices)
        self._debug_tensor_stats("miss_num_units", miss_num_units)
        self._debug_tensor_stats("hit_num_units", hit_num_units)
        if self.debug_mode:
            self._debug_tensor_stats("miss_unit_sizes", miss_unit_sizes)
            self._debug_tensor_stats("hit_unit_sizes", hit_unit_sizes)
            self._debug_tensor_stats("miss_unit_sizes_cumsum", miss_unit_sizes_cumsum)
            self._debug_tensor_stats("hit_unit_sizes_cumsum", hit_unit_sizes_cumsum)
            # Check index bounds for src (list) and dst (execution buffer).
            try:
                src_end = miss_unit_idices + miss_unit_sizes - 1
                dst_end = miss_unit_sizes_cumsum + miss_unit_sizes
                max_src_end = int(src_end.max().item()) if src_end.numel() else -1
                max_dst_end = int(dst_end.max().item()) if dst_end.numel() else -1
                self._debug_log(
                    f"src_end_max={max_src_end} list_max={int(self.list_stride) - 1} "
                    f"dst_end_max={max_dst_end} buf_max={int(self.buffer_size * self.page_size)}"
                )
            except Exception as exc:
                self._debug_log(f"bound check failed: {exc}")
        list_keys = self.list_keys[layer_idx]
        list_values = self.list_values[layer_idx]
        if self.list_on_gpu:
            list_buffers = self._get_list_gpu_buffers(layer_idx, self.execution_buffer_keys.device)
            list_buffers["list_keys"].copy_(list_keys, non_blocking=True)
            list_buffers["list_values"].copy_(list_values, non_blocking=True)
            list_keys = list_buffers["list_keys"]
            list_values = list_buffers["list_values"]
            if not (list_keys.is_cuda and list_values.is_cuda):
                raise RuntimeError(
                    f"RETROINFER_LIST_GPU=1 but list buffers are not CUDA: "
                    f"keys={list_keys.device}, values={list_values.device}"
                )
        if self.debug_mode:
            self._debug_log(
                f"list_on_gpu={self.list_on_gpu} list_keys_device={list_keys.device} list_values_device={list_values.device}"
            )
            # Extra detailed debugging to help locate CUDA illegal memory accesses.
            try:
                # shapes and device info
                sz_stride = self.steady_zone_keys[layer_idx].shape[2]
                self._debug_log(f"steady_zone_keys.shape={self.steady_zone_keys[layer_idx].shape} device={self.steady_zone_keys[layer_idx].device} stride={sz_stride}")
                if static_len > sz_stride:
                    self._debug_log(f"[WARNING] static_len={static_len} > steady_zone_keys stride={sz_stride}! Will access out-of-bounds")
                self._debug_log(f"list_keys.shape={list_keys.shape} device={list_keys.device}")
                self._debug_log(f"cache_keys.shape={self.cache_keys[layer_idx].shape} device={self.cache_keys[layer_idx].device}")
                self._debug_log(f"execution_buffer_keys.shape={self.execution_buffer_keys.shape} device={self.execution_buffer_keys.device}")

                # numeric parameters used by the kernel
                self._debug_log(f"batch_groups={self.batch_groups} static_stride={self.static_stride} list_stride={self.list_stride} cache_stride={self.cache_stride} execution_stride={self.execution_stride} buffer_size={self.buffer_size} static_len={static_len}")
                
                # Verify batch_groups consistency
                expected_batch_groups = self.batch_size * self.kv_head
                if self.batch_groups != expected_batch_groups:
                    self._debug_log(f"[ERROR] batch_groups mismatch: {self.batch_groups} != batch_size({self.batch_size}) * kv_head({self.kv_head}) = {expected_batch_groups}")
                
                # Verify execution_buffer first dimension
                if self.execution_buffer_keys.shape[0] != self.batch_groups:
                    self._debug_log(f"[ERROR] execution_buffer_keys batch_groups mismatch: shape[0]={self.execution_buffer_keys.shape[0]} != batch_groups={self.batch_groups}")

                # index tensors summary
                def _safe_stats(tensor, name):
                    try:
                        dev = tensor.device if hasattr(tensor, 'device') else 'cpu'
                        mx = int(tensor.max().item()) if tensor.numel() else None
                        mn = int(tensor.min().item()) if tensor.numel() else None
                        self._debug_log(f"{name}: shape={tuple(tensor.shape)} device={dev} min={mn} max={mx}")
                    except Exception as _:
                        self._debug_log(f"{name}: stats failed")

                _safe_stats(miss_unit_idices, 'miss_unit_idices')
                _safe_stats(miss_unit_sizes, 'miss_unit_sizes')
                _safe_stats(miss_unit_sizes_cumsum, 'miss_unit_sizes_cumsum')
                _safe_stats(miss_num_units, 'miss_num_units')
                _safe_stats(hit_unit_idices, 'hit_unit_idices')
                _safe_stats(hit_unit_sizes, 'hit_unit_sizes')
                _safe_stats(hit_unit_sizes_cumsum, 'hit_unit_sizes_cumsum')
                _safe_stats(hit_num_units, 'hit_num_units')
                _safe_stats(self.valid_lengths, 'valid_lengths')
            except Exception as exc:
                self._debug_log(f"extra debug failed: {exc}")
        if self.debug_mode:
            try:
                self._debug_log(f"gather args: batch_groups={self.batch_groups} data_length1(static_stride)={self.static_stride} data_length2(list_stride)={self.list_stride} data_length3(cache_stride)={self.cache_stride} buffer_length(execution_stride)={self.execution_stride} offset_length(buffer_size)={self.buffer_size} copy_vectors1(static_len)={static_len}")
                # sample first group's indices and sizes to detect out-of-range values
                try:
                    miss0 = miss_unit_idices[0, :min(16, miss_unit_idices.shape[1])].to('cpu').numpy().tolist()
                    miss_sz0 = miss_unit_sizes[0, :min(16, miss_unit_sizes.shape[1])].to('cpu').numpy().tolist()
                    miss_csum0 = miss_unit_sizes_cumsum[0, :min(16, miss_unit_sizes_cumsum.shape[1])].to('cpu').numpy().tolist()
                    self._debug_log(f"miss_unit_idices[0][:16]={miss0}")
                    self._debug_log(f"miss_unit_sizes[0][:16]={miss_sz0}")
                    self._debug_log(f"miss_unit_sizes_cumsum[0][:16]={miss_csum0}")
                except Exception:
                    self._debug_log("failed to sample miss arrays")
                # Persist a small sample of index arrays to disk before kernel launch so
                # we can inspect them after a device-side illegal-access crash.
                try:
                    N_sample = min(64, miss_unit_idices.shape[1]) if hasattr(miss_unit_idices, 'shape') else 16
                    G_sample = min(4, miss_unit_idices.shape[0]) if hasattr(miss_unit_idices, 'shape') else 1
                    mu_idx = miss_unit_idices[:G_sample, :N_sample].to('cpu').numpy()
                    mu_sz = miss_unit_sizes[:G_sample, :N_sample].to('cpu').numpy()
                    mu_csum = miss_unit_sizes_cumsum[:G_sample, :N_sample].to('cpu').numpy()
                    mu_chunks = miss_num_units[:G_sample].to('cpu').numpy()
                    try:
                        hu_idx = hit_unit_idices[:G_sample, :N_sample].to('cpu').numpy()
                        hu_sz = hit_unit_sizes[:G_sample, :N_sample].to('cpu').numpy()
                        hu_chunks = hit_num_units[:G_sample].to('cpu').numpy()
                    except Exception:
                        hu_idx = hu_sz = hu_chunks = None
                    sample_fname = os.path.join(os.getcwd(), f"retroinfer_debug_samples_pid{os.getpid()}_layer{layer_idx}_{int(time.time())}.npz")
                    # compress and save a small sample
                    np.savez_compressed(sample_fname,
                                        miss_unit_idices=mu_idx,
                                        miss_unit_sizes=mu_sz,
                                        miss_unit_sizes_cumsum=mu_csum,
                                        miss_num_units=mu_chunks,
                                        hit_unit_idices=hu_idx,
                                        hit_unit_sizes=hu_sz,
                                        hit_num_units=hu_chunks)
                    self._debug_log(f"wrote debug sample to {sample_fname}")
                    # Also attempt to persist full arrays (for more thorough post-mortem), if possible
                    try:
                        full_fname = os.path.join(os.getcwd(), f"retroinfer_debug_full_pid{os.getpid()}_layer{layer_idx}_{int(time.time())}.npz")
                        mu_idx_full = miss_unit_idices.to('cpu').numpy()
                        mu_sz_full = miss_unit_sizes.to('cpu').numpy()
                        mu_csum_full = miss_unit_sizes_cumsum.to('cpu').numpy()
                        mu_chunks_full = miss_num_units.to('cpu').numpy()
                        np.savez_compressed(full_fname,
                                            miss_unit_idices=mu_idx_full,
                                            miss_unit_sizes=mu_sz_full,
                                            miss_unit_sizes_cumsum=mu_csum_full,
                                            miss_num_units=mu_chunks_full)
                        self._debug_log(f"wrote full debug sample to {full_fname}")
                    except Exception:
                        self._debug_log("failed to persist full debug samples to disk")
                    self._debug_log(f"wrote debug sample to {sample_fname}")
                except Exception as _:
                    self._debug_log("failed to persist debug samples to disk")
                try:
                    hit0 = hit_unit_idices[0, :min(16, hit_unit_idices.shape[1])].to('cpu').numpy().tolist()
                    self._debug_log(f"hit_unit_idices[0][:16]={hit0}")
                except Exception:
                    self._debug_log("failed to sample hit arrays")
            except Exception as exc:
                self._debug_log(f"gather debug prepare failed: {exc}")

        try:
            # prepare device-side diagnostic buffer when in debug mode
            if self.debug_mode:
                self._prepare_device_diag()
            
            # Validate all input parameters before calling the CUDA kernel
            self._validate_gather_inputs(
                layer_idx, list_keys, list_values,
                miss_unit_idices, miss_unit_sizes, miss_unit_sizes_cumsum, miss_num_units,
                hit_unit_idices, hit_unit_sizes, hit_unit_sizes_cumsum, hit_num_units,
                static_len
            )

            # Print complete tensor contents for inspection
            self._print_gather_tensor_contents(
                layer_idx,
                miss_unit_idices, miss_unit_sizes, miss_unit_sizes_cumsum, miss_num_units,
                hit_unit_idices, hit_unit_sizes, hit_unit_sizes_cumsum, hit_num_units
            )

            torch.cuda.synchronize()
            gather_copy_and_concat(self.steady_zone_keys[layer_idx], list_keys, self.cache_keys[layer_idx], self.execution_buffer_keys, 
                                   self.steady_zone_values[layer_idx], list_values, self.cache_values[layer_idx], self.execution_buffer_values,
                                   miss_unit_idices, miss_unit_sizes, miss_unit_sizes_cumsum, miss_num_units,
                                   hit_unit_idices, hit_unit_sizes, hit_unit_sizes_cumsum, hit_num_units,
                                   self.valid_lengths, self.batch_groups, 
                                   self.static_stride, self.list_stride, self.cache_stride,
                                   self.execution_stride, self.buffer_size, static_len)
            if self.debug_mode:
                torch.cuda.synchronize()
        except RuntimeError as e:
            # Post-mortem CPU-side validation to locate out-of-range indices without blind kernel edits
            try:
                self._debug_log(f"gather_copy_and_concat raised: {e}")
                # move small slices to CPU and check bounds
                try:
                    mu_idx = miss_unit_idices.to('cpu').numpy()
                    mu_sz = miss_unit_sizes.to('cpu').numpy()
                    mu_csum = miss_unit_sizes_cumsum.to('cpu').numpy()
                    mu_chunks = miss_num_units.to('cpu').numpy()
                except Exception:
                    self._debug_log("failed to copy miss_unit arrays to CPU for post-mortem")
                    raise

                # check miss (src2 / list) ranges
                bad = []
                for g in range(mu_idx.shape[0]):
                    for j in range(mu_chunks[g]):
                        s = int(mu_idx[g, j])
                        c = int(mu_sz[g, j])
                        if c < 0:
                            bad.append((g, j, 'neg_copy_size', s, c))
                        if s < 0 or s + c > int(self.list_stride):
                            bad.append((g, j, 'out_of_range_list', s, c, int(self.list_stride)))

                # fetch device diagnostic buffer for post-mortem
                try:
                    diag = self._get_device_diag()
                    if diag is not None and diag.numel() > 0:
                        diag_fname = os.path.join(os.getcwd(), f"retroinfer_device_diag_pid{os.getpid()}_layer{layer_idx}_{int(time.time())}.npz")
                        np.savez_compressed(diag_fname, diag=diag.numpy())
                        self._debug_log(f"wrote device diag to {diag_fname}")
                except Exception:
                    self._debug_log("failed to fetch device diagnostic buffer")

                if bad:
                    self._debug_log(f"Found out-of-range entries in miss_unit arrays (list): {bad[:10]}")
                else:
                    self._debug_log("No out-of-range entries found in miss_unit (list) arrays")

                # check hit (src3 / cache) ranges if present
                try:
                    hu_idx = hit_unit_idices.to('cpu').numpy()
                    hu_sz = hit_unit_sizes.to('cpu').numpy()
                    hu_chunks = hit_num_units.to('cpu').numpy()
                    bad2 = []
                    for g in range(hu_idx.shape[0]):
                        for j in range(hu_chunks[g]):
                            s = int(hu_idx[g, j])
                            c = int(hu_sz[g, j])
                            if c < 0:
                                bad2.append((g, j, 'neg_copy_size', s, c))
                            if s < 0 or s + c > int(self.cache_stride):
                                bad2.append((g, j, 'out_of_range_cache', s, c, int(self.cache_stride)))
                    if bad2:
                        self._debug_log(f"Found out-of-range entries in hit_unit arrays (cache): {bad2[:10]}")
                    else:
                        self._debug_log("No out-of-range entries found in hit_unit (cache) arrays")
                except Exception:
                    self._debug_log("failed to copy/validate hit_unit arrays to CPU for post-mortem")

            except Exception as exc:
                self._debug_log(f"post-mortem validation failed: {exc}")
            raise

        # Guard against invalid lengths that can crash the CUDA kernel.
        # Clamp in-place to keep cache_seqlens within valid bounds.
        if self.valid_lengths.dtype != torch.int32:
            self.valid_lengths = self.valid_lengths.to(torch.int32)
        self.valid_lengths.clamp_(min=1, max=int(self.execution_stride))
        self._debug_tensor_stats("valid_lengths", self.valid_lengths)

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
        if self.debug_mode:
            torch.cuda.synchronize()

        # admiss pages from execution buffer to GPU cache
        self.wave_buffer[layer_idx].sync()  # wait for update LRU finish
        if self.index_on_gpu:
            buffers = self._get_index_gpu_buffers(layer_idx, self.execution_buffer_keys.device)
            buffers["update_buffer_indices"].copy_(self.update_buffer_indices[layer_idx], non_blocking=True)
            buffers["update_unit_sizes"].copy_(self.update_unit_sizes[layer_idx], non_blocking=True)
            buffers["update_cache_indices"].copy_(self.update_cache_indices[layer_idx], non_blocking=True)
            buffers["update_num_units"].copy_(self.update_num_units[layer_idx], non_blocking=True)
            update_buffer_indices = buffers["update_buffer_indices"]
            update_unit_sizes = buffers["update_unit_sizes"]
            update_cache_indices = buffers["update_cache_indices"]
            update_num_units = buffers["update_num_units"]
        else:
            update_buffer_indices = self.update_buffer_indices[layer_idx]
            update_unit_sizes = self.update_unit_sizes[layer_idx]
            update_cache_indices = self.update_cache_indices[layer_idx]
            update_num_units = self.update_num_units[layer_idx]
        gather_copy_and_scatter(self.execution_buffer_keys, self.cache_keys[layer_idx], self.execution_buffer_values, self.cache_values[layer_idx],
                                update_buffer_indices, update_unit_sizes, update_cache_indices, 
                                update_num_units, self.batch_groups, self.execution_stride, self.cache_stride,
                                self.buffer_size, static_len)
        if self.debug_mode:
            torch.cuda.synchronize()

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
            # GPU -> CPU pinned copy for wave buffer (must be synced before CPU read)
            self.prefill_cluster_ids[ldx].copy_(cI[..., :self.nprobe], non_blocking=False)
            torch.cuda.synchronize(device)
            self._prefill_topk_ready[ldx] = True

            # report hit-rate for important tokens (disabled for quiet runs)
            self._report_important_hit_rate(ldx, cI)

    def _report_important_hit_rate(self, layer_idx, cI):
        return
