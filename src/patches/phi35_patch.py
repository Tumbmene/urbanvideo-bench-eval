"""Các bản vá giúp microsoft/Phi-3.5-vision-instruct chạy ổn định trên transformers mới và GPU T4 x2."""

import sys
import types
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache


def apply_dynamic_cache_patches() -> None:
    """Bổ sung các thuộc tính/phương thức cũ của DynamicCache cho mã nguồn remote của Phi-3.5-vision."""
    if not hasattr(DynamicCache, "seen_tokens"):
        DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())
    if not hasattr(DynamicCache, "get_max_length"):
        DynamicCache.get_max_length = lambda self: None
    if not hasattr(DynamicCache, "get_usable_length"):
        DynamicCache.get_usable_length = lambda self, new_seq_length, layer_idx=0: self.get_seq_length(layer_idx)
    if not hasattr(DynamicCache, "from_legacy_cache"):
        @classmethod
        def _from_legacy_cache(cls, past_key_values=None):
            cache = cls()
            if past_key_values is not None:
                for layer_idx, (k, v) in enumerate(past_key_values):
                    cache.update(k, v, layer_idx)
            return cache

        DynamicCache.from_legacy_cache = _from_legacy_cache
    if not hasattr(DynamicCache, "to_legacy_cache"):
        def _to_legacy_cache(self):
            return tuple(
                (self.layers[i].keys, self.layers[i].values)
                for i in range(len(self.layers))
            )

        DynamicCache.to_legacy_cache = _to_legacy_cache


def patch_phi35_model(vllm_model, vis_chunk: int = 8) -> None:
    """
    Áp dụng 3 bản vá trực tiếp trên instance mô hình Phi-3.5-vision:
      1. Tách bạch pha prefill và decode trong prepare_inputs_for_generation.
      2. Chia nhỏ lô crop qua CLIP Vision Encoder để tránh tràn đỉnh VRAM.
      3. Thay cơ chế Attention mặc định bằng F.scaled_dot_product_attention (SDPA).
    """
    apply_dynamic_cache_patches()

    vllm_model.config.sliding_window = None
    if hasattr(vllm_model.config, "layer_types") and vllm_model.config.layer_types is not None:
        vllm_model.config.layer_types = ["full_attention"] * vllm_model.config.num_hidden_layers

    # 1. Vá prepare_inputs_for_generation
    if not getattr(vllm_model, "_prep_patched", False):
        def fixed_prepare_inputs(
            self,
            input_ids,
            past_key_values=None,
            attention_mask=None,
            inputs_embeds=None,
            pixel_values=None,
            image_sizes=None,
            **kwargs,
        ):
            past_len = 0
            if past_key_values is not None and hasattr(past_key_values, "get_seq_length"):
                past_len = past_key_values.get_seq_length()

            if past_len > 0:
                bsz = input_ids.shape[0]
                dev = input_ids.device
                return {
                    "input_ids": input_ids[:, -1:],
                    "past_key_values": past_key_values,
                    "use_cache": kwargs.get("use_cache", True),
                    "position_ids": torch.full((bsz, 1), past_len, dtype=torch.long, device=dev),
                    "attention_mask": torch.ones((bsz, past_len + 1), dtype=torch.long, device=dev),
                    "pixel_values": None,
                    "image_sizes": None,
                }

            return {
                "input_ids": input_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache", True),
                "position_ids": None,
                "attention_mask": attention_mask,
                "pixel_values": pixel_values,
                "image_sizes": image_sizes,
            }

        vllm_model.prepare_inputs_for_generation = types.MethodType(fixed_prepare_inputs, vllm_model)
        vllm_model._prep_patched = True

    # 2. Chia nhỏ lô crop ảnh qua CLIP Vision Encoder
    ve = getattr(vllm_model.model, "vision_embed_tokens", None)
    if ve is not None and not getattr(ve, "_chunked", False):
        orig_get_img = ve.get_img_features

        def get_img_features_chunked(self, img_embeds):
            if img_embeds.shape[0] > vis_chunk:
                return torch.cat(
                    [orig_get_img(img_embeds[i : i + vis_chunk]) for i in range(0, img_embeds.shape[0], vis_chunk)],
                    dim=0,
                )
            return orig_get_img(img_embeds)

        ve.get_img_features = types.MethodType(get_img_features_chunked, ve)
        ve._chunked = True

    # 3. Thay Attention bằng SDPA tiết kiệm VRAM
    for layer in vllm_model.model.layers:
        attn = layer.self_attn
        if getattr(attn, "_sdpa_patched", False):
            continue
        mod = sys.modules[attn.__module__]
        apply_rotary = mod.apply_rotary_pos_emb
        rep_kv = mod.repeat_kv

        def sdpa_forward(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            **kwargs,
        ):
            bsz, q_len, _ = hidden_states.size()
            qkv = self.qkv_proj(hidden_states)
            query_pos = self.num_heads * self.head_dim
            query_states = qkv[..., :query_pos]
            key_states = qkv[..., query_pos : query_pos + self.num_key_value_heads * self.head_dim]
            value_states = qkv[..., query_pos + self.num_key_value_heads * self.head_dim :]

            query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

            kv_seq_len = key_states.shape[-2]
            if past_key_value is not None:
                kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)

            cos, sin = self.rotary_emb(value_states, position_ids, seq_len=kv_seq_len)
            query_states, key_states = apply_rotary(query_states, key_states, cos, sin, position_ids)

            if past_key_value is not None:
                cache_kwargs = {"sin": sin, "cos": cos}
                key_states, value_states = past_key_value.update(
                    key_states, value_states, self.layer_idx, cache_kwargs
                )

            key_states = rep_kv(key_states, self.num_key_value_groups)
            value_states = rep_kv(value_states, self.num_key_value_groups)

            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=(q_len > 1),
            )

            attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.hidden_size)
            attn_output = self.o_proj(attn_output)
            return attn_output, None, past_key_value

        attn.forward = types.MethodType(sdpa_forward, attn)
        attn._sdpa_patched = True