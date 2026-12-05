# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import math
import os
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy
import torch
from onnx import TensorProto, helper

from onnxruntime import (
    InferenceSession,
    SessionOptions,
    get_available_providers,
    get_ep_devices,
    register_execution_provider_library,
)

_cuda_plugin_path = os.environ.get("ORT_CUDA_PLUGIN_PATH")
if _cuda_plugin_path and os.path.isfile(_cuda_plugin_path):
    try:
        register_execution_provider_library("CUDAExecutionProvider", _cuda_plugin_path)
    except Exception as exc:
        if "already registered" not in str(exc):
            raise


def _has_sm80_cuda() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        return False
    ep_names = {d.ep_name for d in get_ep_devices()} | set(get_available_providers())
    return "CUDAExecutionProvider" in ep_names


@unittest.skipIf(
    not _has_sm80_cuda(),
    reason="Relative-bias FP16-KV PagedAttention requires SM80+ CUDA.",
)
class TestPagedAttentionRelBiasFp16Kv(unittest.TestCase):
    """Covers BFloat16 activations with Float16 KV cache on the relative-bias PagedAttention CUDA path."""

    @staticmethod
    def _create_session(model_bytes: bytes) -> InferenceSession:
        options = SessionOptions()
        ep_devices = [d for d in get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
        if ep_devices:
            options.add_provider_for_devices(ep_devices, {})
            return InferenceSession(model_bytes, sess_options=options)
        return InferenceSession(model_bytes, sess_options=options, providers=["CUDAExecutionProvider"])

    @staticmethod
    def _build_rel_model(
        kv_type: int, local_window: int, log_alpha: float = 0.0, clip_kv: bool = True, block_size: int = 256
    ) -> bytes:
        inputs = [
            helper.make_tensor_value_info("q", TensorProto.BFLOAT16, ["T", 3072]),
            helper.make_tensor_value_info("kv", TensorProto.BFLOAT16, ["T", 2048]),
            helper.make_tensor_value_info("kc", kv_type, ["B", block_size, 8, 128]),
            helper.make_tensor_value_info("vc", kv_type, ["B", block_size, 8, 128]),
            helper.make_tensor_value_info("cu", TensorProto.INT32, ["bs1"]),
            helper.make_tensor_value_info("past", TensorProto.INT32, ["bs"]),
            helper.make_tensor_value_info("bt", TensorProto.INT32, ["bs", "mb"]),
            helper.make_tensor_value_info("sink", TensorProto.BFLOAT16, ["T", 24]),
            helper.make_tensor_value_info("meta", TensorProto.INT32, [3]),
            helper.make_tensor_value_info("r", TensorProto.BFLOAT16, ["T", 384]),
            helper.make_tensor_value_info("rb", TensorProto.FLOAT, [16, 1024]),
            helper.make_tensor_value_info("gate", TensorProto.BFLOAT16, ["T", 3072]),
            helper.make_tensor_value_info("qcs", TensorProto.FLOAT, [24, 128]),
            helper.make_tensor_value_info("rcs", TensorProto.FLOAT, [24, 16]),
        ]
        node_in = [
            "q",
            "kv",
            "",
            "kc",
            "vc",
            "cu",
            "past",
            "bt",
            "",
            "",
            "",
            "sink",
            "",
            "",
            "",
            "",
            "meta",
            "r",
            "rb",
            "gate",
            "qcs",
            "rcs",
        ]
        if log_alpha > 0.0:
            inputs.append(helper.make_tensor_value_info("pos", TensorProto.INT64, ["T"]))
            node_in.append("pos")
        outputs = [
            helper.make_tensor_value_info("out", TensorProto.BFLOAT16, ["T", 3072]),
            helper.make_tensor_value_info("kc_out", kv_type, ["B", block_size, 8, 128]),
            helper.make_tensor_value_info("vc_out", kv_type, ["B", block_size, 8, 128]),
        ]
        node = helper.make_node(
            "PagedAttention",
            node_in,
            ["out", "kc_out", "vc_out"],
            domain="com.microsoft",
            num_heads=24,
            kv_num_heads=8,
            local_window_size=local_window,
            is_causal=1,
            do_rotary=0,
            qk_norm_epsilon=1e-6,
            k_quant_type="NONE",
            v_quant_type="NONE",
            qk_clip=22.6274 if clip_kv else 0.0,
            rel_clip=8.0,
            v_rms_norm=1 if clip_kv else 0,
            log_scale_floor=8192.0 if log_alpha > 0 else 0.0,
            log_scale_alpha=log_alpha,
        )
        graph = helper.make_graph([node], "rel_pa_fp16kv", inputs, outputs)
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        return model.SerializeToString()

    def _run_sequence(
        self,
        kv_type: int,
        torch_kv_dtype,
        local_window: int,
        log_alpha: float,
        chunks: list[int],
        clip_kv: bool = True,
        kv_magnitude: float = 0.5,
        block_size: int = 256,
        pos_offset: int = 0,
    ):
        sess = self._create_session(
            self._build_rel_model(kv_type, local_window, log_alpha, clip_kv=clip_kv, block_size=block_size)
        )
        torch.manual_seed(42)
        total_tokens = sum(chunks)
        num_blocks = max(8, (total_tokens + block_size - 1) // block_size + 1)
        q = torch.randn(total_tokens, 3072, device="cuda", dtype=torch.bfloat16) * 0.5
        kv = torch.randn(total_tokens, 2048, device="cuda", dtype=torch.bfloat16) * kv_magnitude
        r = torch.randn(total_tokens, 384, device="cuda", dtype=torch.bfloat16) * 0.5
        sink = torch.randn(total_tokens, 24, device="cuda", dtype=torch.bfloat16) * 0.2
        gate = torch.randn(total_tokens, 3072, device="cuda", dtype=torch.bfloat16) * 0.5
        rb = torch.randn(16, 1024, device="cuda", dtype=torch.float32) * 0.1
        qcs = torch.ones(24, 128, device="cuda", dtype=torch.float32)
        rcs = torch.ones(24, 16, device="cuda", dtype=torch.float32)
        kc = torch.zeros(num_blocks, block_size, 8, 128, device="cuda", dtype=torch_kv_dtype)
        vc = torch.zeros(num_blocks, block_size, 8, 128, device="cuda", dtype=torch_kv_dtype)
        bt_arr = numpy.arange(num_blocks, dtype=numpy.int32).reshape(1, num_blocks)

        outs = []
        past = 0
        for qlen in chunks:
            io = sess.io_binding()
            qc = q[past : past + qlen].contiguous()
            kvc = kv[past : past + qlen].contiguous()
            rc = r[past : past + qlen].contiguous()
            sc = sink[past : past + qlen].contiguous()
            gc = gate[past : past + qlen].contiguous()
            io.bind_input("q", "cuda", 0, TensorProto.BFLOAT16, tuple(qc.shape), qc.data_ptr())
            io.bind_input("kv", "cuda", 0, TensorProto.BFLOAT16, tuple(kvc.shape), kvc.data_ptr())
            io.bind_input("kc", "cuda", 0, kv_type, tuple(kc.shape), kc.data_ptr())
            io.bind_input("vc", "cuda", 0, kv_type, tuple(vc.shape), vc.data_ptr())
            io.bind_cpu_input("cu", numpy.array([0, qlen], dtype=numpy.int32))
            io.bind_cpu_input("past", numpy.array([past], dtype=numpy.int32))
            io.bind_cpu_input("bt", bt_arr)
            io.bind_input("sink", "cuda", 0, TensorProto.BFLOAT16, tuple(sc.shape), sc.data_ptr())
            io.bind_cpu_input("meta", numpy.array([qlen, past + qlen, 1], dtype=numpy.int32))
            io.bind_input("r", "cuda", 0, TensorProto.BFLOAT16, tuple(rc.shape), rc.data_ptr())
            io.bind_input("rb", "cuda", 0, TensorProto.FLOAT, tuple(rb.shape), rb.data_ptr())
            io.bind_input("gate", "cuda", 0, TensorProto.BFLOAT16, tuple(gc.shape), gc.data_ptr())
            io.bind_input("qcs", "cuda", 0, TensorProto.FLOAT, tuple(qcs.shape), qcs.data_ptr())
            io.bind_input("rcs", "cuda", 0, TensorProto.FLOAT, tuple(rcs.shape), rcs.data_ptr())
            if log_alpha > 0.0:
                io.bind_cpu_input("pos", numpy.arange(pos_offset + past, pos_offset + past + qlen, dtype=numpy.int64))
            out = torch.empty(qlen, 3072, device="cuda", dtype=torch.bfloat16)
            io.bind_output("out", "cuda", 0, TensorProto.BFLOAT16, tuple(out.shape), out.data_ptr())
            io.bind_output("kc_out", "cuda", 0, kv_type, tuple(kc.shape), kc.data_ptr())
            io.bind_output("vc_out", "cuda", 0, kv_type, tuple(vc.shape), vc.data_ptr())
            torch.cuda.synchronize()
            sess.run_with_iobinding(io)
            torch.cuda.synchronize()
            outs.append(out.float())
            past += qlen
        return torch.cat(outs, dim=0)

    def test_rel_bias_fp16_kv_matches_bf16_kv(self):
        cases = [
            ("prefill64_verify8_decode1_full", -1, 0.1, [80, 8, 1, 1], 16384),
            ("prefill32_verify8_decode1_swa", 1024, 0.0, [40, 8, 1, 1], 0),
            ("splitkv_decode_full", -1, 0.1, [600, 8, 1], 24576),
        ]
        for label, local_window, log_alpha, chunks, pos_offset in cases:
            with self.subTest(case=label):
                out_bf16 = self._run_sequence(
                    TensorProto.BFLOAT16, torch.bfloat16, local_window, log_alpha, chunks, pos_offset=pos_offset
                )
                out_fp16 = self._run_sequence(
                    TensorProto.FLOAT16, torch.float16, local_window, log_alpha, chunks, pos_offset=pos_offset
                )
                self.assertTrue(torch.isfinite(out_fp16).all().item())
                rel_l2 = float(((out_fp16 - out_bf16).norm() / out_bf16.norm()).item())
                self.assertLess(rel_l2, 5e-3)

    def test_rel_bias_log_scale_above_floor_matches_reference(self):
        """Positions above log_scale_floor=8192 apply a non-unit tau multiplier matching independent reference."""
        chunks = [32, 8, 1]
        pos_offset = 32768
        log_alpha = 0.25
        out_scaled = self._run_sequence(
            TensorProto.BFLOAT16, torch.bfloat16, -1, log_alpha, chunks, pos_offset=pos_offset
        )
        out_unscaled = self._run_sequence(TensorProto.BFLOAT16, torch.bfloat16, -1, 0.0, chunks, pos_offset=0)
        # Non-unit tau (1 + 0.25 * ln(~4) ≈ 1.346) must produce measurably different outputs from tau=1.
        self.assertGreater(float((out_scaled - out_unscaled).abs().max().item()), 1e-3)

        # Independent PyTorch reference with explicit non-unit tau above floor=8192.
        torch.manual_seed(42)
        total_tokens = sum(chunks)
        q = (torch.randn(total_tokens, 3072, device="cuda", dtype=torch.bfloat16) * 0.5).float()
        kv = (torch.randn(total_tokens, 2048, device="cuda", dtype=torch.bfloat16) * 0.5).float()
        r = (torch.randn(total_tokens, 384, device="cuda", dtype=torch.bfloat16) * 0.5).float()
        sink = (torch.randn(total_tokens, 24, device="cuda", dtype=torch.bfloat16) * 0.2).float()
        gate = (torch.randn(total_tokens, 3072, device="cuda", dtype=torch.bfloat16) * 0.5).float()
        rb = torch.randn(16, 1024, device="cuda", dtype=torch.float32) * 0.1

        q = q.view(total_tokens, 24, 128)
        k = kv[:, :1024].view(total_tokens, 8, 128)
        v = kv[:, 1024:].view(total_tokens, 8, 128)
        r = r.view(total_tokens, 24, 16)
        gate = gate.view(total_tokens, 24, 128)

        pos = torch.arange(pos_offset, pos_offset + total_tokens, device="cuda", dtype=torch.float32)
        tau = (1.0 + log_alpha * torch.log(torch.clamp((pos + 1.0) / 8192.0, min=1.0))).view(total_tokens, 1, 1)

        q_fac = torch.clamp(22.6274 / (q.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
        q_prep = ((q * q_fac).to(torch.bfloat16).float() * tau).to(torch.bfloat16).float()
        r_fac = torch.clamp(8.0 / (r.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
        r_prep = ((r * r_fac).to(torch.bfloat16).float() * tau).to(torch.bfloat16).float()
        k_fac = torch.clamp(22.6274 / (k.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
        k_prep = (k * k_fac).to(torch.bfloat16).float()
        v_rstd = torch.rsqrt((v * v).mean(dim=-1, keepdim=True) + 1e-6)
        v_prep = (v * v_rstd).to(torch.bfloat16).float()

        scale = 1.0 / math.sqrt(128.0)
        ref_rows = []
        for t in range(total_tokens):
            k_vis = k_prep[: t + 1].repeat_interleave(3, dim=1)  # [t+1, 24, 128]
            v_vis = v_prep[: t + 1].repeat_interleave(3, dim=1)
            dists = torch.arange(t, -1, -1, device="cuda", dtype=torch.long)
            rb_vis = rb[:, dists].transpose(0, 1)  # [t+1, 16]
            scores = torch.einsum("hd,khd->hk", q_prep[t] * scale, k_vis) + torch.einsum("hr,kr->hk", r_prep[t], rb_vis)
            lse = torch.logsumexp(scores, dim=-1, keepdim=True)  # [24, 1]
            probs = torch.softmax(scores, dim=-1)
            attn = torch.einsum("hk,khd->hd", probs, v_vis)
            sink_sig = torch.sigmoid(lse - sink[t].unsqueeze(-1))
            out_t = (attn * sink_sig * torch.sigmoid(gate[t])).to(torch.bfloat16).float()
            ref_rows.append(out_t.reshape(3072))
        ref = torch.stack(ref_rows, dim=0)
        rel_err = float(((out_scaled - ref).norm() / ref.norm()).item())
        self.assertLess(rel_err, 5e-3)

    def test_rel_bias_fp16_kv_saturates_out_of_range_kv(self):
        # Without qk_clip / v_rms_norm, BF16 K/V beyond the FP16 range must saturate instead of writing inf.
        for label, chunks in [("prefill_decode", [40, 1]), ("verify", [40, 8])]:
            with self.subTest(case=label):
                out = self._run_sequence(
                    TensorProto.FLOAT16, torch.float16, -1, 0.0, chunks, clip_kv=False, kv_magnitude=1.0e5
                )
                self.assertTrue(torch.isfinite(out).all().item())

    def test_rel_bias_cp_async_block256_matches_sync_block16_exact(self):
        """Verify cp.async double-buffered KV staging (block_size=256) matches synchronous block_size=16 bit-for-bit."""
        for kv_type, td in ((TensorProto.FLOAT16, torch.float16), (TensorProto.BFLOAT16, torch.bfloat16)):
            for chunks in ([96, 8, 1], [600, 8, 1]):
                with self.subTest(kv_type=kv_type, chunks=chunks):
                    out_async = self._run_sequence(kv_type, td, -1, 0.1, chunks, block_size=256)
                    out_sync = self._run_sequence(kv_type, td, -1, 0.1, chunks, block_size=16)
                    self.assertTrue(torch.equal(out_async, out_sync))

    def test_reject_bf16_activation_fp16_kv_without_rel_query(self):
        inputs = [
            helper.make_tensor_value_info("q", TensorProto.BFLOAT16, [1, 3072]),
            helper.make_tensor_value_info("k", TensorProto.BFLOAT16, [1, 1024]),
            helper.make_tensor_value_info("v", TensorProto.BFLOAT16, [1, 1024]),
            helper.make_tensor_value_info("kc", TensorProto.FLOAT16, [2, 256, 8, 128]),
            helper.make_tensor_value_info("vc", TensorProto.FLOAT16, [2, 256, 8, 128]),
            helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
            helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("bt", TensorProto.INT32, [1, 2]),
        ]
        outputs = [
            helper.make_tensor_value_info("out", TensorProto.BFLOAT16, [1, 3072]),
            helper.make_tensor_value_info("kc_out", TensorProto.FLOAT16, [2, 256, 8, 128]),
            helper.make_tensor_value_info("vc_out", TensorProto.FLOAT16, [2, 256, 8, 128]),
        ]
        node = helper.make_node(
            "PagedAttention",
            ["q", "k", "v", "kc", "vc", "cu", "past", "bt"],
            ["out", "kc_out", "vc_out"],
            domain="com.microsoft",
            num_heads=24,
            kv_num_heads=8,
            is_causal=1,
            do_rotary=0,
        )
        model = helper.make_model(
            helper.make_graph([node], "nonrel_bf16_fp16kv", inputs, outputs),
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        )
        sess = self._create_session(model.SerializeToString())
        q = torch.zeros(1, 3072, device="cuda", dtype=torch.bfloat16)
        k = torch.zeros(1, 1024, device="cuda", dtype=torch.bfloat16)
        v = torch.zeros(1, 1024, device="cuda", dtype=torch.bfloat16)
        kc = torch.zeros(2, 256, 8, 128, device="cuda", dtype=torch.float16)
        vc = torch.zeros(2, 256, 8, 128, device="cuda", dtype=torch.float16)
        out = torch.empty(1, 3072, device="cuda", dtype=torch.bfloat16)
        io = sess.io_binding()
        io.bind_input("q", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
        io.bind_input("k", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
        io.bind_input("v", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
        io.bind_input("kc", "cuda", 0, TensorProto.FLOAT16, tuple(kc.shape), kc.data_ptr())
        io.bind_input("vc", "cuda", 0, TensorProto.FLOAT16, tuple(vc.shape), vc.data_ptr())
        io.bind_cpu_input("cu", numpy.array([0, 1], dtype=numpy.int32))
        io.bind_cpu_input("past", numpy.array([0], dtype=numpy.int32))
        io.bind_cpu_input("bt", numpy.array([[0, 1]], dtype=numpy.int32))
        io.bind_output("out", "cuda", 0, TensorProto.BFLOAT16, tuple(out.shape), out.data_ptr())
        io.bind_output("kc_out", "cuda", 0, TensorProto.FLOAT16, tuple(kc.shape), kc.data_ptr())
        io.bind_output("vc_out", "cuda", 0, TensorProto.FLOAT16, tuple(vc.shape), vc.data_ptr())
        torch.cuda.synchronize()
        with self.assertRaisesRegex(Exception, "requires rel_query"):
            sess.run_with_iobinding(io)

    def test_inkling_loop_control_concurrent_decode(self):
        """Concurrent M=1, D=2304, rank=64 runs must not share a CTA completion counter across invocations."""
        hidden = 2304
        rank = 64
        eps = 1e-6
        inputs = [
            helper.make_tensor_value_info("cur", TensorProto.BFLOAT16, [1, hidden]),
            helper.make_tensor_value_info("msg", TensorProto.BFLOAT16, [1, hidden]),
            helper.make_tensor_value_info("w_down", TensorProto.BFLOAT16, [2 * hidden, rank]),
            helper.make_tensor_value_info("w_gf", TensorProto.BFLOAT16, [rank, 2 * hidden]),
            helper.make_tensor_value_info("out_norm", TensorProto.FLOAT, [hidden]),
        ]
        outputs = [helper.make_tensor_value_info("out", TensorProto.BFLOAT16, [1, hidden])]
        node = helper.make_node(
            "InklingLoopControl",
            ["cur", "msg", "w_down", "w_gf", "out_norm"],
            ["out"],
            domain="com.microsoft",
            eps=eps,
        )
        model = helper.make_model(
            helper.make_graph([node], "inkling_loop_concurrent", inputs, outputs),
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        )
        sess = self._create_session(model.SerializeToString())

        torch.manual_seed(7)
        w_down = (torch.randn(2 * hidden, rank, device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
        w_gf = (torch.randn(rank, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
        out_norm = (torch.ones(hidden, device="cuda", dtype=torch.float32) * 1.1).contiguous()

        num_workers = 6
        curs = [
            (torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16) * (0.5 + 0.2 * i)).contiguous()
            for i in range(num_workers)
        ]
        msgs = [
            (torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16) * (0.4 + 0.15 * i)).contiguous()
            for i in range(num_workers)
        ]
        torch.cuda.synchronize()

        def run_once(idx: int) -> torch.Tensor:
            out = torch.empty(1, hidden, device="cuda", dtype=torch.bfloat16)
            io = sess.io_binding()
            io.bind_input("cur", "cuda", 0, TensorProto.BFLOAT16, (1, hidden), curs[idx].data_ptr())
            io.bind_input("msg", "cuda", 0, TensorProto.BFLOAT16, (1, hidden), msgs[idx].data_ptr())
            io.bind_input("w_down", "cuda", 0, TensorProto.BFLOAT16, (2 * hidden, rank), w_down.data_ptr())
            io.bind_input("w_gf", "cuda", 0, TensorProto.BFLOAT16, (rank, 2 * hidden), w_gf.data_ptr())
            io.bind_input("out_norm", "cuda", 0, TensorProto.FLOAT, (hidden,), out_norm.data_ptr())
            io.bind_output("out", "cuda", 0, TensorProto.BFLOAT16, (1, hidden), out.data_ptr())
            sess.run_with_iobinding(io)
            return out

        refs = []
        for i in range(num_workers):
            r = run_once(i)
            torch.cuda.synchronize()
            refs.append(r.clone())

        def worker(idx: int):
            for _ in range(16):
                got = run_once(idx)
                torch.cuda.synchronize()
                if not torch.equal(got, refs[idx]):
                    raise AssertionError(f"Concurrent InklingLoopControl mismatch on worker {idx}")

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futs = [pool.submit(worker, i) for i in range(num_workers)]
            for f in futs:
                f.result()


if __name__ == "__main__":
    unittest.main(verbosity=2)
