import time
import os
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
from termcolor import colored


class LLM:
    """
    A class representing the LLM (currently support Llama and Qwen).
    """

    def __init__(
        self, 
        model_name: str,
        max_length: int,
        dtype: torch.dtype,
        device_map: str
    ) -> None:
        """ Initializes the LLM.
        Args:
            model_name (str): The name of the model.
            max_length (int): The maximum length (prefill+decode) of sequences.
            dtype (torch.dtype): The data type for model computations.
            device_map (str): The device for model, suppor 'cuda:x' or 'auto (automatically use all visible GPUs)'.
        """

        self.model_name = model_name
        self.max_length = max_length
        self.dtype = dtype
        self.device_map = device_map
        self.attn_vis_enable = False
        self.attn_vis_done = False
        self.attn_vis_layer = 0
        self.attn_vis_head = 0
        self.attn_vis_max_tokens = 256
        self.attn_vis_output_dir = None


    def layer_prefill(self, layer_idx, start_bdx, hidden_states):
        # print(f'Layer = {layer_idx}, start_bdx = {start_bdx}')

        bsz, seq_len, dim = hidden_states.shape
        layer = self.layers[layer_idx]
        
        # original hidden_states used as residual, clone a new one to process
        temp_hidden_states = hidden_states.clone()

        # chunk for lower memory comsumption
        for start_idx in range(0, seq_len, 8192//bsz):
            end_idx = min(seq_len, start_idx + 8192//bsz)
            temp_hidden_states[:, start_idx:end_idx, :] = self.layernorm(temp_hidden_states[:, start_idx:end_idx, :], 
                                                                         layer.input_layernorm_variance_epsilon, 
                                                                         layer.input_layernorm_weight)
        
        query_states, key_states, value_states = self.wqkv(temp_hidden_states, layer)
        del temp_hidden_states
        torch.cuda.empty_cache()
        query_states, key_states = self.position_embedd(query_states, key_states)

        query_states = query_states.view(bsz, seq_len, self.num_heads, self.head_dim)       # reshape [bs, seq_len, dim] => [bs, seq_len, head, head_dim]
        key_states = key_states.view(bsz, seq_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, seq_len, self.num_key_value_heads, self.head_dim)

        self._maybe_save_attention_matrix(query_states, key_states, layer_idx, start_bdx)

        key_states, value_states = self.kv_cache.prefill_update_kv_cache(query_states, key_states, value_states, layer_idx, start_bdx)
        torch.cuda.empty_cache()

        temp_attn_out = self.prefill_attention(query_states, key_states, value_states)

        self.kv_cache.sync(layer_idx, start_bdx)

        del query_states, key_states, value_states
        torch.cuda.empty_cache()

        hidden_states += self.wo(temp_attn_out, layer, temp_attn_out.shape[0], seq_len, dim)
        del temp_attn_out
        torch.cuda.empty_cache()

        # post attention
        residual = hidden_states.clone()

        # chunk for lower memory comsumption
        for start_idx in range(0, seq_len, 8192//bsz):
            end_idx = min(seq_len, start_idx + 8192//bsz)
            hidden_states[:, start_idx:end_idx, :] = self.layernorm(hidden_states[:, start_idx:end_idx, :], 
                                                                    layer.post_attention_layernorm_variance_epsilon, 
                                                                    layer.post_attention_layernorm_weight)
            hidden_states[:, start_idx:end_idx, :] = self.mlp(hidden_states[:, start_idx:end_idx, :], layer)   
        
        hidden_states += residual

        del residual
        torch.cuda.empty_cache()
                                                                                                   
        return hidden_states


    def layer_decode(self, layer_idx, hidden_states):
        # print(f'Layer = {layer_idx}')

        residual = hidden_states
        bsz, seq_len, dim = hidden_states.shape
        layer = self.layers[layer_idx]

        hidden_states = self.layernorm(hidden_states, layer.input_layernorm_variance_epsilon, layer.input_layernorm_weight)
        
        query_states, key_states, value_states = self.wqkv(hidden_states, layer)
        query_states, key_states = self.position_embedd(query_states, key_states)

        query_states = query_states.view(bsz, -1, self.num_heads, self.head_dim)
        key_states = key_states.view(bsz, -1, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, -1, self.num_key_value_heads, self.head_dim)

        key_states, value_states = self.kv_cache.decode_update_kv_cache(key_states, value_states, layer_idx)
        attn_out = self.decode_attention(query_states, key_states, value_states, layer_idx)
        hidden_states = self.wo(attn_out, layer, bsz, seq_len, dim)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.layernorm(hidden_states, layer.post_attention_layernorm_variance_epsilon, layer.post_attention_layernorm_weight)
        hidden_states = self.mlp(hidden_states, layer)
        hidden_states = residual + hidden_states

        return hidden_states


    def prefill_forward(self, inputs_ids):
        bsz, seq_len = inputs_ids.shape
        device = inputs_ids.device

        last_hidden_states = torch.empty((bsz, 1, self.hidden_size), dtype=self.dtype, device=device)
        for start_bdx in range(0, bsz, 1):
            end_bdx = min(bsz, start_bdx + 1)
            hidden_states = self.word_embedding(inputs_ids[start_bdx:end_bdx])  # [1, seq_len, hidden_size]

            if self.num_gpus > 1:
                for ldx in range(self.num_layers):
                    hidden_states = self.layer_prefill(ldx, start_bdx, hidden_states)
                    hidden_states = self.parameter_move(hidden_states, ldx)
                    torch.cuda.empty_cache()
                last_hidden_states[start_bdx:end_bdx] = hidden_states[:, -1:, :].to(self.layers[0].device)
            else:
                for ldx in range(self.num_layers):
                    hidden_states = self.layer_prefill(ldx, start_bdx, hidden_states)
                    torch.cuda.empty_cache()
                last_hidden_states[start_bdx:end_bdx] = hidden_states[:, -1:, :]
        
        last_hidden_states = self.layernorm(last_hidden_states.contiguous(), self.norm_variance_epsilon, self.norm_weight)
        logits = self.lm(last_hidden_states)
        
        return logits
        

    def decode_forward(self, inputs_ids):
        hidden_states = self.word_embedding(inputs_ids)

        if self.num_gpus > 1:
            for ldx in range(self.num_layers):
                hidden_states = self.layer_decode(ldx, hidden_states)
                hidden_states = self.parameter_move(hidden_states, ldx)
            hidden_states = hidden_states.to(self.layers[0].device)
        else:
            for ldx in range(self.num_layers):
                hidden_states = self.layer_decode(ldx, hidden_states)
        
        hidden_states = self.layernorm(hidden_states[:, -1:, :], self.norm_variance_epsilon, self.norm_weight)
        logits = self.lm(hidden_states)
        
        return logits


    def inference(self, inputs_ids):
        outputs_ids = []    # multi iteration, multi request
        output_ids = []     # single iteration, multi request
        
        print("Start prefilling ...")
        torch.cuda.synchronize()
        prefill_start = time.time()

        logits = self.prefill_forward(inputs_ids=inputs_ids)
        output_ids = logits.argmax(dim=-1)
        outputs_ids.append(output_ids)
        self.move()

        torch.cuda.synchronize()
        prefill_end = time.time()
        print(colored(f"Prefilling latency: {round((prefill_end - prefill_start), 4)} s\n", 'green'))

        print("Start decoding ...")
        decode_start = time.time()

        for _ in range(self.max_new_length-1):
            logits = self.decode_forward(inputs_ids=output_ids)
            output_ids = logits.argmax(dim=-1)
            outputs_ids.append(output_ids)

        decode_end = time.time()
        print(colored(
            f"Decoding latency: {round((decode_end - decode_start) * 1000 / (self.max_new_length - 1), 2)} ms/step, "
            f"Throughput: {round(self.batch_size * (self.max_new_length - 1) / (decode_end - decode_start), 2)} tokens/s\n",
            'green'
        ))
        
        outputs_ids = torch.cat(outputs_ids, dim=-1).tolist()
        
        return outputs_ids

    def _find_subsequence_positions(self, seq, pattern):
        if not pattern or len(pattern) > len(seq):
            return None
        pat_len = len(pattern)
        for i in range(0, len(seq) - pat_len + 1):
            if seq[i:i + pat_len] == pattern:
                return list(range(i, i + pat_len))
        return None

    def _find_best_alignment_positions(self, seq, pattern, max_window=None):
        if not pattern:
            return [], 0, None
        window_end = len(seq)
        if max_window is not None:
            window_end = min(window_end, int(max_window))
        pat_len = len(pattern)
        if window_end < pat_len:
            return [-1] * pat_len, 0, None
        best_offset = None
        best_match = -1
        for offset in range(0, window_end - pat_len + 1):
            match = 0
            for i in range(pat_len):
                if seq[offset + i] == pattern[i]:
                    match += 1
            if match > best_match:
                best_match = match
                best_offset = offset
                if best_match == pat_len:
                    break
        if best_offset is None:
            return [-1] * pat_len, 0, None
        positions = [
            (best_offset + i) if seq[best_offset + i] == pattern[i] else -1
            for i in range(pat_len)
        ]
        return positions, best_match, best_offset

    def _compute_important_positions(self, inputs_ids):
        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is None:
            return None

        important_specs = [
            (
                "prefix",
                "Some special magic numbers are hidden within the following text. "
                "Make sure to memorize it. I will quiz you about the numbers afterwards."
            ),
            (
                "suffix",
                "What are all the special magic numbers for apple mentioned in the provided text? "
                "The special magic numbers for apple mentioned in the provided text are"
            ),
            ("number", "1234567")
        ]
        labels = [name for name, _ in important_specs]

        inputs_cpu = inputs_ids.detach().cpu().tolist()
        positions_by_batch = []

        for bdx, seq in enumerate(inputs_cpu):
            batch_positions = []
            for name, text in important_specs:
                if name == "prefix":
                    variants = [text]
                else:
                    variants = [text]
                    if not text.startswith(" "):
                        variants.append(" " + text)
                    if not text.startswith("\n"):
                        variants.append("\n" + text)
                    if not text.startswith("\n\n"):
                        variants.append("\n\n" + text)

                found_positions = None
                matched_count = 0
                used_fuzzy = False
                best_offset = None
                for variant in variants:
                    pattern_ids = tokenizer.encode(variant, add_special_tokens=False)
                    if not pattern_ids:
                        continue
                    found_positions = self._find_subsequence_positions(seq, pattern_ids)
                    if found_positions:
                        matched_count = len(found_positions)
                        break

                if not found_positions and name == "prefix":
                    pattern_ids = tokenizer.encode(text, add_special_tokens=False)
                    if pattern_ids:
                        max_window = min(len(seq), max(len(pattern_ids) * 2, len(pattern_ids) + 128))
                        found_positions, matched_count, best_offset = self._find_best_alignment_positions(
                            seq, pattern_ids, max_window=max_window
                        )
                        used_fuzzy = True

                if not found_positions:
                    found_positions = []
                    print(f"[Important Tokens] Batch {bdx}: label '{name}' not found in input_ids.")
                else:
                    total_tokens = len(found_positions)
                    if used_fuzzy:
                        print(
                            f"[Important Tokens] Batch {bdx}: label '{name}' partial matched "
                            f"{matched_count}/{total_tokens} tokens (best_offset={best_offset})."
                        )
                    else:
                        print(
                            f"[Important Tokens] Batch {bdx}: label '{name}' matched "
                            f"{len(found_positions)} tokens."
                        )
                batch_positions.append(found_positions)
            positions_by_batch.append(batch_positions)

        return labels, positions_by_batch


    def generate(self, attention_type, inputs_ids, attention_masks, max_new_length, attn_config=None):
        """ LLM Inference.
        Args:
            attention_type: str,
            input_ids (torch.tensor): The input of LLM.
            attention_masks (torch.tensor): The attention masks of LLM.
            max_new_length (int): The maximum length of generated sequences.
        """

        bs, input_length = inputs_ids.shape
        assert input_length + max_new_length <= self.max_length, \
        f"Error: input_length({input_length}) + max_new_length({max_new_length}) exceeds max_length({self.max_length})"

        self.batch_size = bs
        self.input_length = input_length
        self.max_new_length = max_new_length
        self.attention_type = attention_type
        if attention_type == "RetroInfer" and attn_config is not None:
            retroinfer_config = attn_config.get(attention_type, {})
            self.attn_vis_enable = bool(retroinfer_config.get("attention_matrix_enable", False))
            self.attn_vis_layer = int(retroinfer_config.get("attention_matrix_layer", 0))
            self.attn_vis_head = int(retroinfer_config.get("attention_matrix_head", 0))
            self.attn_vis_max_tokens = int(retroinfer_config.get("attention_matrix_max_tokens", 256))
            self.attn_vis_output_dir = retroinfer_config.get("attention_matrix_output_dir", None)
            self.attn_vis_done = False

        valid_start = attention_masks.shape[1] - torch.sum(attention_masks, dim=-1).detach().cpu().numpy()
        del attention_masks
        torch.cuda.empty_cache()

        important_info = None
        if attention_type == "RetroInfer":
            important_info = self._compute_important_positions(inputs_ids)

        print("Allocate GPU buffers and CPU pin memory ...\n")
        self.init_kv_cache(input_length, valid_start, attn_config)
        if attention_type == "RetroInfer" and important_info and hasattr(self.kv_cache, "set_debug_important"):
            labels, positions_by_batch = important_info
            self.kv_cache.set_debug_important(positions_by_batch, labels)

        outputs = self.inference(inputs_ids)
        if attention_type == "RetroInfer" and hasattr(self.kv_cache, "save_sparse_stats"):
            self.kv_cache.save_sparse_stats()

        return outputs

    def _maybe_save_attention_matrix(self, query_states, key_states, layer_idx, batch_idx):
        if not self.attn_vis_enable or self.attn_vis_done:
            return
        if batch_idx != 0:
            return
        if layer_idx != int(self.attn_vis_layer):
            return

        head = int(self.attn_vis_head)
        if head < 0 or head >= self.num_heads:
            return

        group_size = self.num_heads // self.num_key_value_heads
        kv_head = head // group_size
        seq_len = query_states.shape[1]
        max_tokens = min(int(self.attn_vis_max_tokens), int(seq_len))
        if max_tokens <= 0:
            return

        with torch.no_grad():
            q = query_states[0, :max_tokens, head, :]
            k = key_states[0, :max_tokens, kv_head, :]
            scores = torch.matmul(q, k.transpose(0, 1)) * (1.0 / math.sqrt(self.head_dim))
            mask = torch.triu(torch.ones((max_tokens, max_tokens), device=scores.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
            attn = torch.softmax(scores, dim=-1).float().cpu().numpy()

        output_dir = self.attn_vis_output_dir or os.getcwd()
        os.makedirs(output_dir, exist_ok=True)
        base = f"attention_matrix_layer{layer_idx}_head{head}_n{max_tokens}"
        np.savetxt(os.path.join(output_dir, f"{base}.csv"), attn, delimiter=",")

        plt.figure(figsize=(6, 5))
        plt.imshow(attn, aspect="auto", cmap="viridis")
        plt.colorbar(label="Attention Weight")
        plt.xlabel("Key Token Index")
        plt.ylabel("Query Token Index")
        plt.title(f"Attention Matrix (Layer {layer_idx}, Head {head})")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{base}.png"), dpi=200)
        plt.close()

        self.attn_vis_done = True
