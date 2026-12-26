#!/usr/bin/env python3
"""Convert TensorFold's NemoChonk Nano DFlash2 safetensors using the target GGUF tokenizer."""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402


def tensor_names():
    names = {
        "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
        "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
        "candidate_selector.successor_codebook": "selector_successor.weight",
        "fc.weight": "fc.weight",
        "hidden_norm.weight": "enc.output_norm.weight",
        "norm.weight": "output_norm.weight",
    }
    for i in range(5):
        for src, dst in {
            "input_layernorm": "attn_norm",
            "post_attention_layernorm": "ffn_norm",
            "self_attn.q_norm": "attn_q_norm",
            "self_attn.k_norm": "attn_k_norm",
            "self_attn.q_proj": "attn_q",
            "self_attn.k_proj": "attn_k",
            "self_attn.v_proj": "attn_v",
            "self_attn.o_proj": "attn_output",
            "mlp.up_proj": "ffn_up",
            "mlp.gate_proj": "ffn_gate",
            "mlp.down_proj": "ffn_down",
            "attention_conv.kernel_projection": "attn_conv_proj",
            "mlp_conv.kernel_projection": "ffn_conv_proj",
        }.items():
            names[f"layers.{i}.{src}.weight"] = f"blk.{i}.{dst}.weight"
        for src, dst in (("attention", "attn"), ("mlp", "ffn")):
            names[f"layers.{i}.{src}_conv.base_kernel"] = f"blk.{i}.{dst}_conv_base"
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "weights", "target", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--q8", action="store_true", help="Quantize the draft matrices to Q8_0")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    cfg = json.loads(args.config.read_text())
    draft = cfg["dflash_config"]
    expected = {
        "architectures": ["DFlash2DraftModel"],
        "layer_types": ["sliding_attention"] * 4 + ["full_attention"],
        "no_rope_layers": [4],
        "is_causal": False,
        "hidden_size": 3072,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_hidden_layers": 5,
        "num_target_layers": 40,
        "vocab_size": 262144,
        "draft_vocab_size": 262144,
    }
    if (any(cfg.get(k) != v for k, v in expected.items())
            or draft["tap_mode"] != "block_readout" or draft["target_layer_ids"] != [0, 10, 19, 29, 39]
            or not 0 <= draft["mask_token_id"] < cfg["vocab_size"]):
        parser.error("Expected TensorFold NemoChonk Nano DFlash2")
    with args.weights.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if size > 100_000_000:
            parser.error("Invalid safetensors header size")
        tensors = json.loads(f.read(size))
    tensors.pop("__metadata__", None)
    names = tensor_names()
    if tensors.keys() != names.keys():
        parser.error("Unexpected checkpoint tensor names")
    target = gguf.GGUFReader(args.target)
    if (target.fields["general.architecture"].contents() != "nemochonk"
            or target.fields["nemochonk.block_count"].contents() != cfg["num_target_layers"]
            or target.fields["nemochonk.embedding_length"].contents() != cfg["hidden_size"]
            or len(target.fields["tokenizer.ggml.tokens"].data) != cfg["vocab_size"]):
        parser.error("Expected a NemoChonk target with matching vocabulary")
    writer = gguf.GGUFWriter(args.out, "dflash")
    writer.add_name("TensorFold NemoChonk Nano DFlash2")
    for key, field in target.fields.items():
        if key.startswith("tokenizer.ggml.") and key != "tokenizer.ggml.mask_token_id":
            subtype = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(key, field.contents(), field.types[0], sub_type=subtype)
    writer.add_uint32("tokenizer.ggml.mask_token_id", draft["mask_token_id"])
    for key, val in {
        "context_length": cfg["max_position_embeddings"],
        "block_count": cfg["num_hidden_layers"],
        "embedding_length": cfg["hidden_size"],
        "feed_forward_length": cfg["intermediate_size"],
        "attention.head_count": cfg["num_attention_heads"],
        "attention.head_count_kv": cfg["num_key_value_heads"],
        "attention.sliding_window": cfg["sliding_window"],
        "rope.dimension_count": 0,
        "rope.dimension_count_swa": cfg["head_dim"],
    }.items():
        writer.add_uint32("dflash." + key, val)
    for key in ("selector_rank", "selector_top_k", "block_size", "conv_group_size", "conv_kernel_size"):
        writer.add_uint32("dflash." + key, draft[key])
    writer.add_string("dflash.tap_mode", draft["tap_mode"])
    writer.add_array("dflash.target_layers", draft["target_layer_ids"])
    writer.add_array("dflash.attention.sliding_window_pattern", [1, 1, 1, 1, 0])
    writer.add_float32("dflash.attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])
    writer.add_float32("dflash.rope.freq_base", cfg["rope_theta"])
    writer.add_bool("dflash.attention.causal", False)
    for key, name in names.items():
        info = tensors[key]
        start, end = info["data_offsets"]
        if (info["dtype"] != "BF16" or start < 0 or end + size + 8 > args.weights.stat().st_size
                or end - start != 2 * np.prod(info["shape"])):
            parser.error(f"Unexpected tensor format for {key}")
        data = np.memmap(args.weights, dtype="<u2", mode="r", offset=8 + size + start, shape=tuple(info["shape"]))
        if data.ndim == 2 and args.q8:
            qtype = gguf.GGMLQuantizationType.Q8_0
            values = (data.astype(np.uint32) << 16).view(np.float32)
            writer.add_tensor(name, gguf.quantize(values, qtype), raw_dtype=qtype)
        elif data.ndim == 2:
            writer.add_tensor(name, data, raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            writer.add_tensor(name, (data.astype(np.uint32) << 16).view(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
