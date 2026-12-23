#!/usr/bin/env python3
"""Convert a Looped-Qwen3.8 safetensors checkpoint (v3.1.x) into an FP32 GGUF loop adapter."""
import argparse
import json
import os
import re
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf-py"))
import gguf  # noqa: E402


PROJ_MAP = {
    "linear_attn.in_proj_qkv": "attn_qkv",
    "linear_attn.in_proj_a":   "ssm_alpha",
    "linear_attn.in_proj_b":   "ssm_beta",
    "linear_attn.out_proj":    "ssm_out",
    "self_attn.q_proj":        "attn_q",
    "self_attn.k_proj":        "attn_k",
    "self_attn.v_proj":        "attn_v",
    "self_attn.o_proj":        "attn_o",
    "mlp.up_proj":             "ffn_up",
    "mlp.down_proj":           "ffn_down",
}

PARAM_MAP = {
    "lora_a":     "a",
    "lora_b":     "b",
    "pass_delta": "pd",
    "rem_delta":  "rd",
}


def map_tensor_name(key: str) -> str:
    if key.startswith("workspace_entry."):
        sub = key[len("workspace_entry."):]
        if sub == "norm_s.weight":
            return "loop.entry.norm_s"
        if sub == "norm_a.weight":
            return "loop.entry.norm_a"
        return f"loop.entry.{sub}"

    m = re.match(r"^core_steps\.(\d+)\.mixer\.(.+)$", key)
    if m:
        idx, sub = m.group(1), m.group(2)
        if sub == "norm.weight":
            sub = "norm"
        return f"loop.core.{idx}.mix.{sub}"

    m = re.match(r"^core_steps\.(\d+)\.layer\.(.+)\.(lora_a|lora_b|pass_delta|rem_delta)$", key)
    if m:
        idx, proj, param = m.group(1), m.group(2), m.group(3)
        if proj not in PROJ_MAP:
            raise ValueError(f"Unknown core projection: {proj} (key={key})")
        return f"loop.core.{idx}.{PROJ_MAP[proj]}.{PARAM_MAP[param]}"

    m = re.match(r"^coda\.(\d+)\.(.+)\.(lora_a|lora_b)$", key)
    if m:
        idx, proj, param = m.group(1), m.group(2), m.group(3)
        if proj not in PROJ_MAP:
            raise ValueError(f"Unknown coda projection: {proj} (key={key})")
        return f"loop.coda.{idx}.{PROJ_MAP[proj]}.{PARAM_MAP[param]}"

    raise ValueError(f"Unrecognized checkpoint tensor key: {key}")


def read_safetensors(path: str):
    dtype_map = {
        "F32": np.float32,
        "F16": np.float16,
        "BF16": np.uint16,
    }
    tensors = {}
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_start = 8 + header_len
        for key, info in header.items():
            if key == "__metadata__":
                continue
            dt = info["dtype"]
            shape = tuple(info["shape"])
            off0, off1 = info["data_offsets"]
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
            if dt == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dt in dtype_map:
                arr = np.frombuffer(raw, dtype=dtype_map[dt]).reshape(shape).astype(np.float32, copy=True)
            else:
                raise ValueError(f"Unsupported safetensors dtype {dt} for {key}")
            tensors[key] = arr
    return tensors


def main():
    ap = argparse.ArgumentParser(description="Convert Looped-Qwen3.8 checkpoint to GGUF loop adapter.")
    ap.add_argument("--safetensors", required=True, help="Path to ckpt_*.safetensors")
    ap.add_argument("--config", required=True, help="Path to ckpt_*.json")
    ap.add_argument("--outfile", required=True, help="Output .gguf path")
    ap.add_argument("--default-passes", type=int, default=3, help="Default inference pass count T (default: 3)")
    ap.add_argument("--default-cd-omega", type=float, default=0.15, help="Default LoopCD-Hidden omega for T>=3 (default: 0.15)")
    ap.add_argument("--default-cd-ref", choices=["prev", "first"], default="prev", help="Default LoopCD reference pass")
    ap.add_argument("--zero-gates", action="store_true", help="Zero all gates and lora_b weights for identity verification")
    args = ap.parse_args()

    meta = json.load(open(args.config))
    lcfg = meta.get("loop_config", meta)
    t_max = int(meta.get("T_max", lcfg.get("num_passes", 4)))

    tensors = read_safetensors(args.safetensors)
    print(f"Loaded {len(tensors)} tensors from {args.safetensors}")

    writer = gguf.GGUFWriter(args.outfile, arch="qwen35")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string("adapter.type", "loop")
    writer.add_string("loop.arch", "qwen35")
    writer.add_string("loop.mode", str(lcfg.get("mode", "gated_workspace")))
    writer.add_uint32("loop.core_start", int(lcfg["core_start"]))
    writer.add_uint32("loop.core_end", int(lcfg["core_end"]))
    writer.add_uint32("loop.coda_lora_layers", int(lcfg.get("coda_lora_layers", 0)))
    writer.add_uint32("loop.entry_rank", int(lcfg.get("entry_rank", 128)))
    writer.add_uint32("loop.mixer_rank", int(lcfg.get("mixer_rank", 128)))
    writer.add_uint32("loop.lora_rank", int(lcfg.get("lora_rank", 16)))
    writer.add_float32("loop.lora_alpha", float(lcfg.get("lora_alpha", 32.0)))
    writer.add_uint32("loop.coda_lora_rank", int(lcfg.get("coda_lora_rank", lcfg.get("lora_rank", 16))))
    writer.add_uint32("loop.max_passes", int(lcfg.get("max_passes", 8)))
    writer.add_uint32("loop.t_max", t_max)
    writer.add_uint32("loop.default_passes", int(args.default_passes))
    writer.add_float32("loop.default_cd_omega", float(args.default_cd_omega))
    writer.add_string("loop.default_cd_ref", args.default_cd_ref)

    max_name_len = 0
    for key in sorted(tensors.keys()):
        gname = map_tensor_name(key)
        max_name_len = max(max_name_len, len(gname))
        assert len(gname) < 64, f"GGUF tensor name too long: {gname}"
        arr = np.ascontiguousarray(tensors[key], dtype=np.float32)
        if args.zero_gates:
            if (
                gname.endswith(".b")
                or ".g_state_" in gname
                or ".g_mix_" in gname
                or ".mix.gamma" in gname
                or ".mix.delta_kappa" in gname
                or ".mix.dkappa_" in gname
            ):
                arr = np.zeros_like(arr)
            elif gname.endswith(".norm") or gname.endswith(".norm_s") or gname.endswith(".norm_a"):
                arr = np.ones_like(arr)
        writer.add_tensor(gname, arr, raw_dtype=gguf.GGMLQuantizationType.F32)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    sz = os.path.getsize(args.outfile)
    print(f"Wrote {args.outfile} ({sz / (1024 * 1024):.2f} MiB, {len(tensors)} F32 tensors, max name len={max_name_len})")


if __name__ == "__main__":
    main()
