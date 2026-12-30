#!/usr/bin/env python3
"""
CrimsonNet v2 Multi-Head GPU Trainer (PyTorch MPS on Apple M5 / CUDA on RunPod).
Matches Blood's pure i16x8.madd wide value path + main-search auxiliary L2 heads (CRMN0002).
Uses Factorized Feature Transformer + weighted multi-generation replay + unseen-game val split.
"""

import argparse
import ctypes
import glob
import os
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FT_BUCKETS = 8
FT_SHARED = 768
FT_IN = 6144
FT_OUT = 512
HALF = 256
L1_IN = 768
L1_DEEP = 256
L2 = 16
V5_L1_IN = 512
V5_L1 = 32
V5_L2 = 32
TENSION_IN = 96
OUT_BUCKETS = 8
REC_SIZE = 52
EVAL_SCALE = 400.0

# Mapping from each of 32 exact mirrored king squares (rank*4 + min(file, 7-file)) to 8 macro king zones
ZONE8_OF_BKT32 = [
    0, 0, 1, 2,  # rank 1: a1/h1, b1/g1, c1/f1, d1/e1
    3, 3, 4, 4,  # rank 2
    5, 5, 6, 6,  # rank 3
    5, 5, 6, 6,  # rank 4
    7, 7, 7, 7,  # rank 5
    7, 7, 7, 7,  # rank 6
    7, 7, 7, 7,  # rank 7
    7, 7, 7, 7,  # rank 8
]


def load_c_decoder():
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libloader.so")
    lib = ctypes.CDLL(so_path)
    lib.decode_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    if hasattr(lib, "decode_batch_ex"):
        lib.decode_batch_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
        ]
    return lib


class CrimsonNetV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.ft_shared = nn.EmbeddingBag(FT_SHARED + 1, FT_OUT, mode="sum", padding_idx=FT_SHARED)
        self.ft_delta = nn.EmbeddingBag(FT_IN + 1, FT_OUT, mode="sum", padding_idx=FT_IN)
        nn.init.normal_(self.ft_shared.weight, mean=0.0, std=0.035)
        nn.init.zeros_(self.ft_delta.weight)
        with torch.no_grad():
            self.ft_shared.weight[FT_SHARED].zero_()
            self.ft_delta.weight[FT_IN].zero_()
        self.ft_b = nn.Parameter(torch.zeros(FT_OUT))

        # Wide direct Value Path (768 -> 8 buckets, factorized shared + delta)
        self.out_shared = nn.Parameter(torch.randn(L1_IN) * 0.03)
        self.out_delta = nn.Parameter(torch.zeros(OUT_BUCKETS, L1_IN))
        self.out_b = nn.Parameter(torch.zeros(OUT_BUCKETS))

        # Insight #1: Direct Tactical Tension Value Path (96 -> 8 buckets, factorized shared + delta)
        self.ten_val_shared = nn.Parameter(torch.randn(TENSION_IN) * 0.03)
        self.ten_val_delta = nn.Parameter(torch.zeros(OUT_BUCKETS, TENSION_IN))

        # Main-search Auxiliary L2 (256 cross-bilinear + 96 tension -> 16)
        self.l1_w = nn.Parameter(torch.randn(L2, L1_DEEP) * 0.04)
        self.l1_b = nn.Parameter(torch.zeros(L2))
        self.tension_l2_w = nn.Parameter(torch.randn(TENSION_IN, L2) * 0.04)

        # Asymmetric Dual-Depth Main-Search Nonlinear Residual (16 -> 8 buckets, factorized shared + delta)
        # Fuses spatial stm[0..256] + 96 Tactical Tension bits through L2 into main-search value at ~2ns cost!
        self.deep_val_shared = nn.Parameter(torch.randn(L2) * 0.04)
        self.deep_val_delta = nn.Parameter(torch.zeros(OUT_BUCKETS, L2))

        # Insight #2: Epistemic Volatility Head (16 -> 1)
        self.vol_w = nn.Parameter(torch.randn(L2) * 0.04)
        self.vol_b = nn.Parameter(torch.tensor(0.60))

        # Insight #4: Factorized Bilinear Policy Head (16 -> 64 from, 64 to + optional Rank-4 joint U/V!)
        self.pol_from_w = nn.Parameter(torch.randn(L2, 64) * 0.08)
        self.pol_from_b = nn.Parameter(torch.zeros(64))
        self.pol_to_w = nn.Parameter(torch.randn(L2, 64) * 0.08)
        self.pol_to_b = nn.Parameter(torch.zeros(64))
        if self.pol_r4:
            self.pol_u_w = nn.Parameter(torch.randn(L2, 256) * 0.06)
            self.pol_u_b = nn.Parameter(torch.zeros(256))
            self.pol_v_w = nn.Parameter(torch.randn(L2, 256) * 0.06)
            self.pol_v_b = nn.Parameter(torch.zeros(256))
        else:
            self.pol_u_w = self.pol_u_b = self.pol_v_w = self.pol_v_b = None

    def _embed_sum(self, idx):
        is_pad = (idx == FT_IN)
        shared_idx = torch.where(is_pad, torch.full_like(idx, FT_SHARED), idx % FT_SHARED)
        return self.ft_shared(shared_idx) + self.ft_delta(idx) + self.ft_b

    def forward(self, stm_idx, ntm_idx, tension, bucket):
        acc_stm = self._embed_sum(stm_idx)
        acc_ntm = self._embed_sum(ntm_idx)

        c_stm = torch.clamp(acc_stm, 0.0, 1.0)
        c_ntm = torch.clamp(acc_ntm, 0.0, 1.0)

        # Self-SCReLU (0..256) + Insight #5 Cross-Perspective Bilinear Gating (256..512)
        s_stm = c_stm[:, :HALF] * c_stm[:, :HALF]
        s_ntm = c_ntm[:, :HALF] * c_ntm[:, :HALF]
        x_cross = c_stm[:, HALF:] * c_ntm[:, HALF:]
        act1 = torch.cat([s_stm, s_ntm, x_cross], dim=1)

        # Wide direct Value + Direct Tactical Tension Value (exact match to i16x8.madd path!)
        eff_out_w = self.out_shared.unsqueeze(0) + self.out_delta
        eff_tv_w = self.ten_val_shared.unsqueeze(0) + self.ten_val_delta
        val_raw = (act1 * eff_out_w[bucket]).sum(dim=1) + self.out_b[bucket] + (tension * eff_tv_w[bucket]).sum(dim=1)

        # Main-search Auxiliary L2 (un-detached spatial c_stm[0..256] + Tension -> Dual-Depth Value, Volatility & Policy!)
        z2_pre = F.linear(c_stm[:, :HALF], self.l1_w, self.l1_b) + (tension @ self.tension_l2_w)
        z2 = torch.clamp(z2_pre, 0.0, 1.0)

        eff_deep_w = self.deep_val_shared.unsqueeze(0) + self.deep_val_delta
        val_main = val_raw + (z2 * eff_deep_w[bucket]).sum(dim=1)
        vol_pred = F.linear(z2, self.vol_w.unsqueeze(0), self.vol_b.unsqueeze(0)).squeeze(-1)
        pol_from = z2 @ self.pol_from_w + self.pol_from_b
        pol_to = z2 @ self.pol_to_w + self.pol_to_b
        if self.pol_r4:
            u4 = (z2 @ self.pol_u_w + self.pol_u_b).view(-1, 4, 64)
            v4 = (z2 @ self.pol_v_w + self.pol_v_b).view(-1, 4, 64)
            return val_raw, val_main, vol_pred, (pol_from, pol_to, u4, v4), pol_to

        return val_raw, val_main, vol_pred, pol_from, pol_to

    @torch.no_grad()
    def clamp_weights_(self):
        self.ft_shared.weight.clamp_(-1.60, 1.60)
        self.ft_delta.weight.clamp_(-0.38, 0.38)
        self.ft_shared.weight[FT_SHARED].zero_()
        self.ft_delta.weight[FT_IN].zero_()
        self.ft_b.clamp_(-1.98, 1.98)
        # out_w folded must stay in [-1.98, +1.98] so QB=64 -> [-127, +127] (zero i16x8 overflow!)
        self.out_shared.clamp_(-1.55, 1.55)
        self.out_delta.clamp_(-0.43, 0.43)
        self.ten_val_shared.clamp_(-4.0, 4.0)
        self.ten_val_delta.clamp_(-1.5, 1.5)
        self.l1_w.clamp_(-1.98, 1.98)
        self.tension_l2_w.clamp_(-8.0, 8.0)
        self.deep_val_shared.clamp_(-3.0, 3.0)
        self.deep_val_delta.clamp_(-1.0, 1.0)
        self.vol_w.clamp_(-8.0, 8.0)
        self.pol_from_w.clamp_(-7.9, 7.9)
        self.pol_to_w.clamp_(-7.9, 7.9)
        if self.pol_r4:
            self.pol_u_w.clamp_(-7.9, 7.9)
            self.pol_v_w.clamp_(-7.9, 7.9)
            self.pol_u_b.clamp_(-16.0, 16.0)
            self.pol_v_b.clamp_(-16.0, 16.0)

    @torch.no_grad()
    def export_cnn(self, path):
        def q_i16(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -32767, 32767).astype("<i2")

        def q_i16_clamp127(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -127, 127).astype("<i2")

        def q_i8(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -127, 127).astype("i1")

        def q_i32(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -2147483647, 2147483647).astype("<i4")

        ft_folded = self.ft_shared.weight[:FT_SHARED].repeat(FT_BUCKETS, 1) + self.ft_delta.weight[:FT_IN]
        out_folded = self.out_shared.unsqueeze(0) + self.out_delta
        tv_folded = self.ten_val_shared.unsqueeze(0) + self.ten_val_delta
        dv_folded = self.deep_val_shared.unsqueeze(0) + self.deep_val_delta

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        header = struct.pack(
            "<8s6I", b"CRMN0004", 4, FT_IN, FT_OUT, L2, TENSION_IN, OUT_BUCKETS,
        )
        with open(path, "wb") as f:
            f.write(header)
            f.write(q_i16(ft_folded, 255.0).tobytes())
            f.write(q_i16(self.ft_b, 255.0).tobytes())
            f.write(q_i16_clamp127(out_folded, 64.0).tobytes())
            f.write(q_i32(self.out_b, 16320.0).tobytes())
            f.write(q_i16(tv_folded, 255.0).tobytes())
            f.write(q_i8(self.l1_w, 64.0).tobytes())
            f.write(q_i32(self.l1_b, 16320.0).tobytes())
            f.write(q_i16(self.tension_l2_w, 255.0).tobytes())
            f.write(q_i16(dv_folded, 256.0).tobytes())
            f.write(q_i16(self.vol_w, 256.0).tobytes())
            f.write(q_i32(self.vol_b.view(1), 32640.0).tobytes())
            f.write(q_i8(self.pol_from_w, 16.0).tobytes())
            f.write(q_i16(self.pol_from_b, 16.0).tobytes())
            f.write(q_i8(self.pol_to_w, 16.0).tobytes())
            f.write(q_i16(self.pol_to_b, 16.0).tobytes())
        sz = os.path.getsize(path)
        print(f"Exported {path} ({sz:,} bytes)")


class CrimsonNetV5(nn.Module):
    """
    CrimsonNet v5 (CRMN0005): Asymmetric Dual-Depth + Dual-Perspective 2-Layer SCReLU Residual NNUE.
      - QSearch (75% of nodes): Fast 1-layer wide SCReLU + Cross-Bilinear + Direct Tactical Tension.
      - Main Search (25% of nodes): True Dual-Perspective 2-Layer Deep Residual Trunk:
          [stm(256) | ntm(256)] + tension(96) -> L1(32, SCReLU) -> L2(32, CReLU)
          -> Skip-connected Phase-Bucketed Deep Value (64 -> 8 buckets)
          -> Epistemic Volatility (32 -> 1)
          -> Perspective-Split Online Fast Weights (2x32)
          -> Factorized Bilinear Policy Head (32 -> 64 from + 64 to)
    """
    def __init__(self):
        super().__init__()
        self.ft_shared = nn.EmbeddingBag(FT_SHARED + 1, FT_OUT, mode="sum", padding_idx=FT_SHARED)
        self.ft_delta = nn.EmbeddingBag(FT_IN + 1, FT_OUT, mode="sum", padding_idx=FT_IN)
        nn.init.normal_(self.ft_shared.weight, mean=0.0, std=0.035)
        nn.init.zeros_(self.ft_delta.weight)
        with torch.no_grad():
            self.ft_shared.weight[FT_SHARED].zero_()
            self.ft_delta.weight[FT_IN].zero_()
        self.ft_b = nn.Parameter(torch.zeros(FT_OUT))

        # Wide direct Value Path (768 -> 8 buckets, factorized shared + delta)
        self.out_shared = nn.Parameter(torch.randn(L1_IN) * 0.03)
        self.out_delta = nn.Parameter(torch.zeros(OUT_BUCKETS, L1_IN))
        self.out_b = nn.Parameter(torch.zeros(OUT_BUCKETS))

        # Insight #1: Direct Tactical Tension Value Path (96 -> 8 buckets)
        self.ten_val_shared = nn.Parameter(torch.randn(TENSION_IN) * 0.03)
        self.ten_val_delta = nn.Parameter(torch.zeros(OUT_BUCKETS, TENSION_IN))

        # Deep Layer 1: [stm(256), ntm(256)] + tension(96) -> 32 (SCReLU)
        self.l1_w = nn.Parameter(torch.randn(V5_L1, V5_L1_IN) * 0.03)
        self.l1_b = nn.Parameter(torch.zeros(V5_L1))
        self.tension_l1_w = nn.Parameter(torch.randn(TENSION_IN, V5_L1) * 0.04)

        # Deep Layer 2: 32 -> 32 (CReLU)
        self.l2_w = nn.Parameter(torch.randn(V5_L2, V5_L1) * 0.12)
        self.l2_b = nn.Parameter(torch.zeros(V5_L2))

        # Skip-Connected Phase-Bucketed Deep Value: [z1_sq(32), z2(32)] -> 8 buckets
        self.deep_val_shared = nn.Parameter(torch.randn(V5_L1 + V5_L2) * 0.03)
        self.deep_val_delta = nn.Parameter(torch.zeros(OUT_BUCKETS, V5_L1 + V5_L2))

        # Insight #2: Epistemic Volatility Head (32 -> 1)
        self.vol_w = nn.Parameter(torch.randn(V5_L2) * 0.04)
        self.vol_b = nn.Parameter(torch.tensor(0.60))

        # Insight #4: Factorized Bilinear Policy Head (32 -> 64 from, 64 to)
        self.pol_from_w = nn.Parameter(torch.randn(V5_L2, 64) * 0.06)
        self.pol_from_b = nn.Parameter(torch.zeros(64))
        self.pol_to_w = nn.Parameter(torch.randn(V5_L2, 64) * 0.06)
        self.pol_to_b = nn.Parameter(torch.zeros(64))

    def _embed_sum(self, idx):
        is_pad = (idx == FT_IN)
        shared_idx = torch.where(is_pad, torch.full_like(idx, FT_SHARED), idx % FT_SHARED)
        return self.ft_shared(shared_idx) + self.ft_delta(idx) + self.ft_b

    def forward(self, stm_idx, ntm_idx, tension, bucket):
        acc_stm = self._embed_sum(stm_idx)
        acc_ntm = self._embed_sum(ntm_idx)

        c_stm = torch.clamp(acc_stm, 0.0, 1.0)
        c_ntm = torch.clamp(acc_ntm, 0.0, 1.0)

        # Wide QSearch Path: Self-SCReLU + Insight #5 Cross-Perspective Bilinear Gating + Direct Tension
        s_stm = c_stm[:, :HALF] * c_stm[:, :HALF]
        s_ntm = c_ntm[:, :HALF] * c_ntm[:, :HALF]
        x_cross = c_stm[:, HALF:] * c_ntm[:, HALF:]
        act1 = torch.cat([s_stm, s_ntm, x_cross], dim=1)

        eff_out_w = self.out_shared.unsqueeze(0) + self.out_delta
        eff_tv_w = self.ten_val_shared.unsqueeze(0) + self.ten_val_delta
        val_raw = (act1 * eff_out_w[bucket]).sum(dim=1) + self.out_b[bucket] + (tension * eff_tv_w[bucket]).sum(dim=1)

        # Deep Main-Search Path: Dual-Perspective [stm(256), ntm(256)] + Tension -> L1(32 SCReLU) -> L2(32 CReLU)
        act_both = torch.cat([c_stm[:, :HALF], c_ntm[:, :HALF]], dim=1)
        z1_pre = F.linear(act_both, self.l1_w, self.l1_b) + (tension @ self.tension_l1_w)
        z1_c = torch.clamp(z1_pre, 0.0, 1.0)
        z1 = z1_c * z1_c
        z2_pre = F.linear(z1, self.l2_w, self.l2_b)
        z2 = torch.clamp(z2_pre, 0.0, 1.0)

        z_cat = torch.cat([z1, z2], dim=1)
        eff_deep_w = self.deep_val_shared.unsqueeze(0) + self.deep_val_delta
        val_main = val_raw + (z_cat * eff_deep_w[bucket]).sum(dim=1)
        vol_pred = F.linear(z2, self.vol_w.unsqueeze(0), self.vol_b.unsqueeze(0)).squeeze(-1)
        pol_from = z2 @ self.pol_from_w + self.pol_from_b
        pol_to = z2 @ self.pol_to_w + self.pol_to_b
        if self.pol_r4:
            u4 = (z2 @ self.pol_u_w + self.pol_u_b).view(-1, 4, 64)
            v4 = (z2 @ self.pol_v_w + self.pol_v_b).view(-1, 4, 64)
            return val_raw, val_main, vol_pred, (pol_from, pol_to, u4, v4), pol_to

        return val_raw, val_main, vol_pred, pol_from, pol_to

    @torch.no_grad()
    def clamp_weights_(self):
        self.ft_shared.weight.clamp_(-1.60, 1.60)
        self.ft_delta.weight.clamp_(-0.55, 0.55)
        self.ft_shared.weight[FT_SHARED].zero_()
        self.ft_delta.weight[FT_IN].zero_()
        self.ft_b.clamp_(-1.98, 1.98)
        self.out_shared.clamp_(-1.55, 1.55)
        self.out_delta.clamp_(-0.43, 0.43)
        self.ten_val_shared.clamp_(-4.0, 4.0)
        self.ten_val_delta.clamp_(-1.5, 1.5)
        self.l1_w.clamp_(-1.98, 1.98)
        self.tension_l1_w.clamp_(-4.0, 4.0)
        self.l2_w.clamp_(-1.98, 1.98)
        self.deep_val_shared.clamp_(-3.0, 3.0)
        self.deep_val_delta.clamp_(-1.0, 1.0)
        self.vol_w.clamp_(-8.0, 8.0)
        self.pol_from_w.clamp_(-7.9, 7.9)
        self.pol_to_w.clamp_(-7.9, 7.9)
        if self.pol_r4:
            self.pol_u_w.clamp_(-7.9, 7.9)
            self.pol_v_w.clamp_(-7.9, 7.9)
            self.pol_u_b.clamp_(-16.0, 16.0)
            self.pol_v_b.clamp_(-16.0, 16.0)

    @torch.no_grad()
    def export_cnn(self, path):
        def q_i16(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -32767, 32767).astype("<i2")

        def q_i16_clamp127(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -127, 127).astype("<i2")

        def q_i8(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -127, 127).astype("i1")

        def q_i32(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -2147483647, 2147483647).astype("<i4")

        ft_folded = self.ft_shared.weight[:FT_SHARED].repeat(FT_BUCKETS, 1) + self.ft_delta.weight[:FT_IN]
        out_folded = self.out_shared.unsqueeze(0) + self.out_delta
        tv_folded = self.ten_val_shared.unsqueeze(0) + self.ten_val_delta
        dv_folded = self.deep_val_shared.unsqueeze(0) + self.deep_val_delta

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        header = struct.pack(
            "<8s6I", b"CRMN0005", 5, FT_IN, FT_OUT, V5_L1, TENSION_IN, OUT_BUCKETS,
        )
        with open(path, "wb") as f:
            f.write(header)
            f.write(q_i16(ft_folded, 255.0).tobytes())
            f.write(q_i16(self.ft_b, 255.0).tobytes())
            f.write(q_i16_clamp127(out_folded, 64.0).tobytes())
            f.write(q_i32(self.out_b, 16320.0).tobytes())
            f.write(q_i16(tv_folded, 255.0).tobytes())
            f.write(q_i8(self.l1_w, 64.0).tobytes())
            f.write(q_i32(self.l1_b, 16320.0).tobytes())
            f.write(q_i16(self.tension_l1_w, 255.0).tobytes())
            f.write(q_i8(self.l2_w, 64.0).tobytes())
            f.write(q_i32(self.l2_b, 8128.0).tobytes())
            f.write(q_i16(dv_folded, 256.0).tobytes())
            f.write(q_i16(self.vol_w, 256.0).tobytes())
            f.write(q_i32(self.vol_b.view(1), 32512.0).tobytes())
            f.write(q_i8(self.pol_from_w, 16.0).tobytes())
            f.write(q_i16(self.pol_from_b, 16.0).tobytes())
            f.write(q_i8(self.pol_to_w, 16.0).tobytes())
            f.write(q_i16(self.pol_to_b, 16.0).tobytes())
        sz = os.path.getsize(path)
        print(f"Exported {path} (CRMN0005, {sz:,} bytes)")


class CrimsonNetV6(nn.Module):
    """
    CrimsonNet v6 (CRMN0006): Scalable 16-King-Bucket Wide Asymmetric Dual-Depth NNUE!
      - Configurable ft_buckets (8 or 16 fine-grained king buckets) with Factorized FT (ZERO inference cost!)
      - Configurable ft_out (512 or 768 -> half = 256 or 384 self-SCReLU + cross-bilinear)
      - Keeps ultra-fast L2 = 16 hardware i8x32.sdot main-search deep residual head (zero NPS cliff!)
      - Full 5-insight architecture: Tension, Volatility, Perspective-Split Online Adapt, Policy, Cross-Bilinear!
    """
    def __init__(self, ft_buckets=16, ft_out=512, pol_r4=False, trigate_v9=False):
        super().__init__()
        assert ft_buckets in (8, 16, 32)
        assert ft_out in (512, 768)
        if trigate_v9:
            assert ft_out == 512, "CRMN0009 Tri-Gate currently expects ft_out=512"
        self.ft_buckets = ft_buckets
        self.ft_in = ft_buckets * FT_SHARED
        self.ft_out = ft_out
        self.half = ft_out // 2
        self.trigate_v9 = trigate_v9
        self.l1_in = (self.half * 4) if trigate_v9 else (self.half * 3)
        self.l1_deep = (self.half * 2) if trigate_v9 else self.half
        self.use_zone = (ft_buckets == 32)
        self.pol_r4 = pol_r4 or trigate_v9

        self.ft_shared = nn.EmbeddingBag(FT_SHARED + 1, ft_out, mode="sum", padding_idx=FT_SHARED)
        self.ft_zone = nn.EmbeddingBag(8 * FT_SHARED + 1, ft_out, mode="sum", padding_idx=8 * FT_SHARED) if self.use_zone else None
        self.ft_delta = nn.EmbeddingBag(self.ft_in + 1, ft_out, mode="sum", padding_idx=self.ft_in)
        if self.use_zone:
            self.register_buffer("zone_lut", torch.tensor(ZONE8_OF_BKT32, dtype=torch.long))
        nn.init.normal_(self.ft_shared.weight, mean=0.0, std=0.032)
        nn.init.zeros_(self.ft_delta.weight)
        with torch.no_grad():
            self.ft_shared.weight[FT_SHARED].zero_()
            self.ft_delta.weight[self.ft_in].zero_()
            if self.ft_zone is not None:
                self.ft_zone.weight.zero_()
        self.ft_b = nn.Parameter(torch.zeros(ft_out))

        # Wide direct Value Path (l1_in -> 8 buckets, factorized shared + delta)
        self.out_shared = nn.Parameter(torch.randn(self.l1_in) * 0.025)
        self.out_delta = nn.Parameter(torch.zeros(OUT_BUCKETS, self.l1_in))
        self.out_b = nn.Parameter(torch.zeros(OUT_BUCKETS))

        # Insight #1: Direct Tactical Tension Value Path (96 -> 8 buckets)
        self.ten_val_shared = nn.Parameter(torch.randn(TENSION_IN) * 0.03)
        self.ten_val_delta = nn.Parameter(torch.zeros(OUT_BUCKETS, TENSION_IN))

        # Main-search Auxiliary L2 (half spatial stm + 96 tension -> 16)
        self.l1_w = nn.Parameter(torch.randn(L2, self.l1_deep) * 0.035)
        self.l1_b = nn.Parameter(torch.zeros(L2))
        self.tension_l2_w = nn.Parameter(torch.randn(TENSION_IN, L2) * 0.04)

        # Asymmetric Dual-Depth Main-Search Nonlinear Residual (16 -> 8 buckets)
        self.deep_val_shared = nn.Parameter(torch.randn(L2) * 0.04)
        self.deep_val_delta = nn.Parameter(torch.zeros(OUT_BUCKETS, L2))

        # Insight #2: Epistemic Volatility Head (16 -> 1)
        self.vol_w = nn.Parameter(torch.randn(L2) * 0.04)
        self.vol_b = nn.Parameter(torch.tensor(0.60))

        # Insight #4: Factorized Bilinear Policy Head (16 -> 64 from, 64 to + optional Rank-4 joint U/V!)
        self.pol_from_w = nn.Parameter(torch.randn(L2, 64) * 0.08)
        self.pol_from_b = nn.Parameter(torch.zeros(64))
        self.pol_to_w = nn.Parameter(torch.randn(L2, 64) * 0.08)
        self.pol_to_b = nn.Parameter(torch.zeros(64))
        if self.pol_r4:
            self.pol_u_w = nn.Parameter(torch.randn(L2, 256) * 0.06)
            self.pol_u_b = nn.Parameter(torch.zeros(256))
            self.pol_v_w = nn.Parameter(torch.randn(L2, 256) * 0.06)
            self.pol_v_b = nn.Parameter(torch.zeros(256))
        else:
            self.pol_u_w = self.pol_u_b = self.pol_v_w = self.pol_v_b = None

    def _embed_sum(self, idx):
        is_pad = (idx == self.ft_in)
        rem = idx % FT_SHARED
        shared_idx = torch.where(is_pad, torch.full_like(idx, FT_SHARED), rem)
        out = self.ft_shared(shared_idx) + self.ft_delta(idx) + self.ft_b
        if getattr(self, "ft_zone", None) is not None:
            bkt = torch.clamp(idx // FT_SHARED, 0, 31)
            z_bkt = self.zone_lut[bkt]
            zone_idx = torch.where(is_pad, torch.full_like(idx, 8 * FT_SHARED), z_bkt * FT_SHARED + rem)
            out = out + self.ft_zone(zone_idx)
        return out

    def forward(self, stm_idx, ntm_idx, tension, bucket):
        acc_stm = self._embed_sum(stm_idx)
        acc_ntm = self._embed_sum(ntm_idx)

        c_stm = torch.clamp(acc_stm, 0.0, 1.0)
        c_ntm = torch.clamp(acc_ntm, 0.0, 1.0)

        h = self.half
        s_stm = c_stm[:, :h] * c_stm[:, :h]
        s_ntm = c_ntm[:, :h] * c_ntm[:, :h]
        if self.trigate_v9:
            q = h // 2
            p_stm = c_stm[:, h : h + q] * c_stm[:, h + q :]
            p_ntm = c_ntm[:, h : h + q] * c_ntm[:, h + q :]
            x_cross = c_stm[:, h:] * c_ntm[:, h:]
            act1 = torch.cat([s_stm, s_ntm, p_stm, p_ntm, x_cross], dim=1)
            l2_in = torch.cat([c_stm[:, :h], c_ntm[:, :h]], dim=1)
        else:
            x_cross = c_stm[:, h:] * c_ntm[:, h:]
            act1 = torch.cat([s_stm, s_ntm, x_cross], dim=1)
            l2_in = c_stm[:, :h]

        eff_out_w = self.out_shared.unsqueeze(0) + self.out_delta
        eff_tv_w = self.ten_val_shared.unsqueeze(0) + self.ten_val_delta
        val_raw = (act1 * eff_out_w[bucket]).sum(dim=1) + self.out_b[bucket] + (tension * eff_tv_w[bucket]).sum(dim=1)

        z2_pre = F.linear(l2_in, self.l1_w, self.l1_b) + (tension @ self.tension_l2_w)
        z2 = torch.clamp(z2_pre, 0.0, 1.0)

        eff_deep_w = self.deep_val_shared.unsqueeze(0) + self.deep_val_delta
        val_main = val_raw + (z2 * eff_deep_w[bucket]).sum(dim=1)
        vol_pred = F.linear(z2, self.vol_w.unsqueeze(0), self.vol_b.unsqueeze(0)).squeeze(-1)
        pol_from = z2 @ self.pol_from_w + self.pol_from_b
        pol_to = z2 @ self.pol_to_w + self.pol_to_b
        if self.pol_r4:
            u4 = (z2 @ self.pol_u_w + self.pol_u_b).view(-1, 4, 64)
            v4 = (z2 @ self.pol_v_w + self.pol_v_b).view(-1, 4, 64)
            return val_raw, val_main, vol_pred, (pol_from, pol_to, u4, v4), pol_to

        return val_raw, val_main, vol_pred, pol_from, pol_to

    @torch.no_grad()
    def clamp_weights_(self):
        self.ft_shared.weight.clamp_(-1.55, 1.55)
        if self.ft_zone is not None:
            self.ft_zone.weight.clamp_(-0.35, 0.35)
            self.ft_zone.weight[8 * FT_SHARED].zero_()
            self.ft_delta.weight.clamp_(-0.35, 0.35)
        else:
            self.ft_delta.weight.clamp_(-0.55, 0.55)
        self.ft_shared.weight[FT_SHARED].zero_()
        self.ft_delta.weight[self.ft_in].zero_()
        self.ft_b.clamp_(-1.98, 1.98)
        self.out_shared.clamp_(-1.55, 1.55)
        self.out_delta.clamp_(-0.43, 0.43)
        self.ten_val_shared.clamp_(-4.0, 4.0)
        self.ten_val_delta.clamp_(-1.5, 1.5)
        self.l1_w.clamp_(-1.98, 1.98)
        self.tension_l2_w.clamp_(-8.0, 8.0)
        self.deep_val_shared.clamp_(-3.0, 3.0)
        self.deep_val_delta.clamp_(-1.0, 1.0)
        self.vol_w.clamp_(-8.0, 8.0)
        self.pol_from_w.clamp_(-7.9, 7.9)
        self.pol_to_w.clamp_(-7.9, 7.9)
        if self.pol_r4:
            self.pol_u_w.clamp_(-7.9, 7.9)
            self.pol_v_w.clamp_(-7.9, 7.9)
            self.pol_u_b.clamp_(-16.0, 16.0)
            self.pol_v_b.clamp_(-16.0, 16.0)

    @torch.no_grad()
    def export_cnn(self, path):
        def q_i16(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -32767, 32767).astype("<i2")

        def q_i16_clamp127(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -127, 127).astype("<i2")

        def q_i8(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -127, 127).astype("i1")

        def q_i32(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -2147483647, 2147483647).astype("<i4")

        ft_folded = self.ft_shared.weight[:FT_SHARED].repeat(self.ft_buckets, 1) + self.ft_delta.weight[:self.ft_in]
        if self.ft_zone is not None:
            zw = self.ft_zone.weight[: 8 * FT_SHARED].view(8, FT_SHARED, self.ft_out)
            z_expanded = zw[self.zone_lut].reshape(self.ft_in, self.ft_out)
            ft_folded = ft_folded + z_expanded
        out_folded = self.out_shared.unsqueeze(0) + self.out_delta
        tv_folded = self.ten_val_shared.unsqueeze(0) + self.ten_val_delta
        dv_folded = self.deep_val_shared.unsqueeze(0) + self.deep_val_delta

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if self.trigate_v9:
            magic, ver = b"CRMN0009", 9
        elif self.pol_r4:
            magic, ver = b"CRMN0008", 8
        else:
            magic, ver = b"CRMN0006", 6
        header = struct.pack(
            "<8s6I", magic, ver, self.ft_buckets, self.ft_out, L2, TENSION_IN, OUT_BUCKETS,
        )
        with open(path, "wb") as f:
            f.write(header)
            f.write(q_i16(ft_folded, 255.0).tobytes())
            f.write(q_i16(self.ft_b, 255.0).tobytes())
            f.write(q_i16_clamp127(out_folded, 64.0).tobytes())
            f.write(q_i32(self.out_b, 16320.0).tobytes())
            f.write(q_i16(tv_folded, 255.0).tobytes())
            f.write(q_i8(self.l1_w, 64.0).tobytes())
            f.write(q_i32(self.l1_b, 16320.0).tobytes())
            f.write(q_i16(self.tension_l2_w, 255.0).tobytes())
            f.write(q_i16(dv_folded, 256.0).tobytes())
            f.write(q_i16(self.vol_w, 256.0).tobytes())
            f.write(q_i32(self.vol_b.view(1), 32640.0).tobytes())
            f.write(q_i8(self.pol_from_w, 16.0).tobytes())
            f.write(q_i16(self.pol_from_b, 16.0).tobytes())
            f.write(q_i8(self.pol_to_w, 16.0).tobytes())
            f.write(q_i16(self.pol_to_b, 16.0).tobytes())
            if self.pol_r4:
                f.write(q_i8(self.pol_u_w, 16.0).tobytes())
                f.write(q_i16(self.pol_u_b, 16.0).tobytes())
                f.write(q_i8(self.pol_v_w, 16.0).tobytes())
                f.write(q_i16(self.pol_v_b, 16.0).tobytes())
        sz = os.path.getsize(path)
        tag = "CRMN0009 TriGate+DualL2+R4Pol" if self.trigate_v9 else ("CRMN0008 R4-BilinPol" if self.pol_r4 else "CRMN0006")
        print(f"Exported {path} ({tag} {self.ft_buckets}B x {self.ft_out}FT, {sz:,} bytes)")


class CrimsonNetV7(nn.Module):
    """
    CrimsonNet v7 (CRMN0007): Tri-Bilinear Feature Transformer NNUE!
      - 16 Fine-Grained King Buckets (Factorized FT, zero inference cost)
      - FT_OUT = 768 = [A(256) | B(256) | C(256)] -> Tri-Bilinear Wide Layer (768 dims, SAME wide MACs as 512-SCReLU!):
          * Within-STM Pairwise AND-gates:  clamp(A_stm) * clamp(B_stm)  (256 dims)
          * Within-NTM Pairwise AND-gates:  clamp(A_ntm) * clamp(B_ntm)  (256 dims)
          * Cross-Perspective Bilinear:     clamp(C_stm) * clamp(C_ntm)  (256 dims, Insight #5)
      - Ultra-fast L2 = 16 hardware i8x32.sdot main-search deep residual + Volatility + Online Adapt + Policy!
    """
    def __init__(self, ft_buckets=16):
        super().__init__()
        assert ft_buckets in (8, 16)
        self.ft_buckets = ft_buckets
        self.ft_in = ft_buckets * FT_SHARED
        self.ft_out = 768
        self.block = 256
        self.l1_in = 768
        self.l1_deep = 256

        self.ft_shared = nn.EmbeddingBag(FT_SHARED + 1, self.ft_out, mode="sum", padding_idx=FT_SHARED)
        self.ft_delta = nn.EmbeddingBag(self.ft_in + 1, self.ft_out, mode="sum", padding_idx=self.ft_in)
        nn.init.normal_(self.ft_shared.weight, mean=0.0, std=0.032)
        with torch.no_grad():
            # Warm-correlate B with A slightly for smooth step-1 gradient flow while allowing distinct AND-gates
            self.ft_shared.weight[:, 256:512].mul_(0.85).add_(self.ft_shared.weight[:, 0:256], alpha=0.5)
            self.ft_shared.weight[FT_SHARED].zero_()
            self.ft_delta.weight.zero_()
        self.ft_b = nn.Parameter(torch.zeros(self.ft_out))

        self.out_shared = nn.Parameter(torch.randn(self.l1_in) * 0.03)
        self.out_delta = nn.Parameter(torch.zeros(OUT_BUCKETS, self.l1_in))
        self.out_b = nn.Parameter(torch.zeros(OUT_BUCKETS))

        self.ten_val_shared = nn.Parameter(torch.randn(TENSION_IN) * 0.03)
        self.ten_val_delta = nn.Parameter(torch.zeros(OUT_BUCKETS, TENSION_IN))

        self.l1_w = nn.Parameter(torch.randn(L2, self.l1_deep) * 0.04)
        self.l1_b = nn.Parameter(torch.zeros(L2))
        self.tension_l2_w = nn.Parameter(torch.randn(TENSION_IN, L2) * 0.04)

        self.deep_val_shared = nn.Parameter(torch.randn(L2) * 0.04)
        self.deep_val_delta = nn.Parameter(torch.zeros(OUT_BUCKETS, L2))

        self.vol_w = nn.Parameter(torch.randn(L2) * 0.04)
        self.vol_b = nn.Parameter(torch.tensor(0.60))

        self.pol_from_w = nn.Parameter(torch.randn(L2, 64) * 0.08)
        self.pol_from_b = nn.Parameter(torch.zeros(64))
        self.pol_to_w = nn.Parameter(torch.randn(L2, 64) * 0.08)
        self.pol_to_b = nn.Parameter(torch.zeros(64))

    def _embed_sum(self, idx):
        is_pad = (idx == self.ft_in)
        rem = idx % FT_SHARED
        shared_idx = torch.where(is_pad, torch.full_like(idx, FT_SHARED), rem)
        out = self.ft_shared(shared_idx) + self.ft_delta(idx) + self.ft_b
        if getattr(self, "ft_zone", None) is not None:
            bkt = torch.clamp(idx // FT_SHARED, 0, 31)
            z_bkt = self.zone_lut[bkt]
            zone_idx = torch.where(is_pad, torch.full_like(idx, 8 * FT_SHARED), z_bkt * FT_SHARED + rem)
            out = out + self.ft_zone(zone_idx)
        return out

    def forward(self, stm_idx, ntm_idx, tension, bucket):
        acc_stm = self._embed_sum(stm_idx)
        acc_ntm = self._embed_sum(ntm_idx)

        c_stm = torch.clamp(acc_stm, 0.0, 1.0)
        c_ntm = torch.clamp(acc_ntm, 0.0, 1.0)

        # Tri-Bilinear: STM Pairwise (A*B) + NTM Pairwise (A*B) + Cross-Perspective (C_stm * C_ntm)!
        g_stm = c_stm[:, 0:256] * c_stm[:, 256:512]
        g_ntm = c_ntm[:, 0:256] * c_ntm[:, 256:512]
        g_cross = c_stm[:, 512:768] * c_ntm[:, 512:768]
        act1 = torch.cat([g_stm, g_ntm, g_cross], dim=1)

        eff_out_w = self.out_shared.unsqueeze(0) + self.out_delta
        eff_tv_w = self.ten_val_shared.unsqueeze(0) + self.ten_val_delta
        val_raw = (act1 * eff_out_w[bucket]).sum(dim=1) + self.out_b[bucket] + (tension * eff_tv_w[bucket]).sum(dim=1)

        z2_pre = F.linear(c_stm[:, 0:256], self.l1_w, self.l1_b) + (tension @ self.tension_l2_w)
        z2 = torch.clamp(z2_pre, 0.0, 1.0)

        eff_deep_w = self.deep_val_shared.unsqueeze(0) + self.deep_val_delta
        val_main = val_raw + (z2 * eff_deep_w[bucket]).sum(dim=1)
        vol_pred = F.linear(z2, self.vol_w.unsqueeze(0), self.vol_b.unsqueeze(0)).squeeze(-1)
        pol_from = z2 @ self.pol_from_w + self.pol_from_b
        pol_to = z2 @ self.pol_to_w + self.pol_to_b
        if self.pol_r4:
            u4 = (z2 @ self.pol_u_w + self.pol_u_b).view(-1, 4, 64)
            v4 = (z2 @ self.pol_v_w + self.pol_v_b).view(-1, 4, 64)
            return val_raw, val_main, vol_pred, (pol_from, pol_to, u4, v4), pol_to

        return val_raw, val_main, vol_pred, pol_from, pol_to

    @torch.no_grad()
    def clamp_weights_(self):
        self.ft_shared.weight.clamp_(-1.55, 1.55)
        if self.ft_zone is not None:
            self.ft_zone.weight.clamp_(-0.35, 0.35)
            self.ft_zone.weight[8 * FT_SHARED].zero_()
            self.ft_delta.weight.clamp_(-0.35, 0.35)
        else:
            self.ft_delta.weight.clamp_(-0.55, 0.55)
        self.ft_shared.weight[FT_SHARED].zero_()
        self.ft_delta.weight[self.ft_in].zero_()
        self.ft_b.clamp_(-1.98, 1.98)
        self.out_shared.clamp_(-1.55, 1.55)
        self.out_delta.clamp_(-0.43, 0.43)
        self.ten_val_shared.clamp_(-4.0, 4.0)
        self.ten_val_delta.clamp_(-1.5, 1.5)
        self.l1_w.clamp_(-1.98, 1.98)
        self.tension_l2_w.clamp_(-8.0, 8.0)
        self.deep_val_shared.clamp_(-3.0, 3.0)
        self.deep_val_delta.clamp_(-1.0, 1.0)
        self.vol_w.clamp_(-8.0, 8.0)
        self.pol_from_w.clamp_(-7.9, 7.9)
        self.pol_to_w.clamp_(-7.9, 7.9)
        if self.pol_r4:
            self.pol_u_w.clamp_(-7.9, 7.9)
            self.pol_v_w.clamp_(-7.9, 7.9)
            self.pol_u_b.clamp_(-16.0, 16.0)
            self.pol_v_b.clamp_(-16.0, 16.0)

    @torch.no_grad()
    def export_cnn(self, path):
        def q_i16(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -32767, 32767).astype("<i2")

        def q_i16_clamp127(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -127, 127).astype("<i2")

        def q_i8(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -127, 127).astype("i1")

        def q_i32(t, scale):
            return np.clip(np.round(t.detach().cpu().numpy() * scale), -2147483647, 2147483647).astype("<i4")

        ft_folded = self.ft_shared.weight[:FT_SHARED].repeat(self.ft_buckets, 1) + self.ft_delta.weight[:self.ft_in]
        if self.ft_zone is not None:
            zw = self.ft_zone.weight[: 8 * FT_SHARED].view(8, FT_SHARED, self.ft_out)
            z_expanded = zw[self.zone_lut].reshape(self.ft_in, self.ft_out)
            ft_folded = ft_folded + z_expanded
        out_folded = self.out_shared.unsqueeze(0) + self.out_delta
        tv_folded = self.ten_val_shared.unsqueeze(0) + self.ten_val_delta
        dv_folded = self.deep_val_shared.unsqueeze(0) + self.deep_val_delta

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        header = struct.pack(
            "<8s6I", b"CRMN0007", 7, self.ft_buckets, self.ft_out, L2, TENSION_IN, OUT_BUCKETS,
        )
        with open(path, "wb") as f:
            f.write(header)
            f.write(q_i16(ft_folded, 255.0).tobytes())
            f.write(q_i16(self.ft_b, 255.0).tobytes())
            f.write(q_i16_clamp127(out_folded, 64.0).tobytes())
            f.write(q_i32(self.out_b, 16320.0).tobytes())
            f.write(q_i16(tv_folded, 255.0).tobytes())
            f.write(q_i8(self.l1_w, 64.0).tobytes())
            f.write(q_i32(self.l1_b, 16320.0).tobytes())
            f.write(q_i16(self.tension_l2_w, 255.0).tobytes())
            f.write(q_i16(dv_folded, 256.0).tobytes())
            f.write(q_i16(self.vol_w, 256.0).tobytes())
            f.write(q_i32(self.vol_b.view(1), 32640.0).tobytes())
            f.write(q_i8(self.pol_from_w, 16.0).tobytes())
            f.write(q_i16(self.pol_from_b, 16.0).tobytes())
            f.write(q_i8(self.pol_to_w, 16.0).tobytes())
            f.write(q_i16(self.pol_to_b, 16.0).tobytes())
        sz = os.path.getsize(path)
        print(f"Exported {path} (CRMN0007 Tri-Bilinear {self.ft_buckets}B x 768FT, {sz:,} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", choices=["v4", "v5", "v6", "v7", "v8", "v9"], default="v9")
    ap.add_argument("--ft-buckets", type=int, choices=[8, 16, 32], default=16)
    ap.add_argument("--ft-out", type=int, choices=[512, 768], default=512)
    ap.add_argument("--phase-wdl", action="store_true", help="Use phase-adaptive WDL blend (higher game outcome weight in endgame)")
    ap.add_argument("--phase-wdl-shift", type=float, default=0.0, help="Additive shift to phase WDL search-trust lambdas (e.g. +0.08 for Stage-2 high-depth polish)")
    ap.add_argument("--ema-start-frac", type=float, default=0.45, help="Fraction of steps before EMA averaging starts")
    ap.add_argument("--ckpt-out", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--wdl-lambda", type=float, default=0.55)
    ap.add_argument("--wdl-scale", type=float, default=200.0)
    ap.add_argument("--score-scales", default="", help="Optional comma-separated per-file score scale multipliers")
    ap.add_argument("--base-wd", type=float, default=0.01)
    ap.add_argument("--delta-wd", type=float, default=0.50)
    ap.add_argument("--delta-lr-mult", type=float, default=0.20)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Training CrimsonNet ({args.arch}) on device={device}")

    chunks = []
    file_spans = []
    offset_rec = 0
    per_file_scales = [float(x) for x in args.score_scales.split(",") if x.strip()] if args.score_scales else []
    file_idx = 0
    for spec in args.data:
        if ":" in spec and not os.path.exists(spec):
            pat, w_str = spec.rsplit(":", 1)
            weight = int(w_str)
        else:
            pat, weight = spec, 1
        matched = sorted(glob.glob(pat))
        for fn in matched:
            arr = np.fromfile(fn, dtype=np.uint8)
            n_rec = len(arr) // REC_SIZE
            if n_rec > 0:
                arr = arr[: n_rec * REC_SIZE].copy()
                sc_mult = per_file_scales[file_idx] if file_idx < len(per_file_scales) else 1.0
                if sc_mult != 1.0:
                    view_2d = arr.reshape(n_rec, REC_SIZE)
                    sc_i16 = view_2d[:, 28:30].view("<i2")
                    sc_i16[:] = np.clip(np.round(sc_i16.astype(np.float32) * sc_mult), -30000, 30000).astype("<i2")
                chunks.append(arr)
                file_spans.append((offset_rec, offset_rec + n_rec, weight, fn))
                offset_rec += n_rec
                print(f"  loaded {fn}: {n_rec:,} samples (weight={weight}x, score_mult={sc_mult:.2f})")
                file_idx += 1
    if not chunks:
        raise SystemExit("No data files matched!")
    raw = np.concatenate(chunks, axis=0)
    total_n = offset_rec
    print(f"Total raw corpus: {total_n:,} positions ({len(raw)/1e6:.1f} MB)")

    last_s, last_e, _, last_fn = file_spans[-1]
    last_len = last_e - last_s
    val_n = min(max(last_len // 20, 4096), 80000)
    val_start = last_e - val_n
    val_idx = np.arange(val_start, last_e, dtype=np.int64)

    train_parts = []
    for s_rec, e_rec, w, _ in file_spans:
        eff_e = min(e_rec, val_start) if e_rec == last_e else e_rec
        if eff_e > s_rec:
            part = np.arange(s_rec, eff_e, dtype=np.int64)
            for _ in range(max(w, 1)):
                train_parts.append(part)
    train_idx = np.concatenate(train_parts, axis=0)
    train_n = len(train_idx)
    print(f"Train samples: {train_n:,} | Val unseen ({last_fn}): {val_n:,}")

    lib = load_c_decoder()
    B = args.batch_size

    stm_np = np.empty((B, 32), dtype=np.int32)
    ntm_np = np.empty((B, 32), dtype=np.int32)
    ten_np = np.empty((B, TENSION_IN), dtype=np.float32)
    bkt_np = np.empty((B,), dtype=np.int64)
    scp_np = np.empty((B,), dtype=np.float32)
    wdl_np = np.empty((B,), dtype=np.float32)
    vol_np = np.empty((B,), dtype=np.float32)
    pf_np = np.empty((B,), dtype=np.int64)
    pt_np = np.empty((B,), dtype=np.int64)
    qt_np = np.empty((B,), dtype=np.float32)

    ft_buckets_eff = args.ft_buckets if args.arch in ("v6", "v7", "v8", "v9") else 8
    def decode_to_device(idx_slice):
        b = len(idx_slice)
        idx_c = np.ascontiguousarray(idx_slice, dtype=np.int64)
        if ft_buckets_eff != 8:
            lib.decode_batch_ex(
                raw.ctypes.data, idx_c.ctypes.data, ctypes.c_int64(b), ctypes.c_int32(ft_buckets_eff),
                stm_np.ctypes.data, ntm_np.ctypes.data, ten_np.ctypes.data,
                bkt_np.ctypes.data, scp_np.ctypes.data, wdl_np.ctypes.data,
                vol_np.ctypes.data, pf_np.ctypes.data, pt_np.ctypes.data, qt_np.ctypes.data,
            )
        else:
            lib.decode_batch(
                raw.ctypes.data, idx_c.ctypes.data, ctypes.c_int64(b),
                stm_np.ctypes.data, ntm_np.ctypes.data, ten_np.ctypes.data,
                bkt_np.ctypes.data, scp_np.ctypes.data, wdl_np.ctypes.data,
                vol_np.ctypes.data, pf_np.ctypes.data, pt_np.ctypes.data, qt_np.ctypes.data,
            )
        return (
            torch.from_numpy(stm_np[:b]).to(device, dtype=torch.long),
            torch.from_numpy(ntm_np[:b]).to(device, dtype=torch.long),
            torch.from_numpy(ten_np[:b]).to(device),
            torch.from_numpy(bkt_np[:b]).to(device),
            torch.from_numpy(scp_np[:b]).to(device),
            torch.from_numpy(wdl_np[:b]).to(device),
            torch.from_numpy(vol_np[:b]).to(device),
            torch.from_numpy(pf_np[:b]).to(device),
            torch.from_numpy(pt_np[:b]).to(device),
            torch.from_numpy(qt_np[:b]).to(device),
        )

    if args.arch == "v9":
        model = CrimsonNetV6(ft_buckets=args.ft_buckets, ft_out=args.ft_out, pol_r4=True, trigate_v9=True).to(device)
    elif args.arch == "v8":
        model = CrimsonNetV6(ft_buckets=args.ft_buckets, ft_out=args.ft_out, pol_r4=True).to(device)
    elif args.arch == "v7":
        model = CrimsonNetV7(ft_buckets=args.ft_buckets).to(device)
    elif args.arch == "v6":
        model = CrimsonNetV6(ft_buckets=args.ft_buckets, ft_out=args.ft_out).to(device)
    elif args.arch == "v5":
        model = CrimsonNetV5().to(device)
    else:
        model = CrimsonNetV2().to(device)
    if args.resume and os.path.exists(args.resume):
        print(f"Resuming weights from {args.resume}")
        model.load_state_dict(torch.load(args.resume, map_location=device, weights_only=True))

    delta_params = [model.ft_delta.weight, model.out_delta, model.ten_val_delta, model.deep_val_delta]
    if getattr(model, "ft_zone", None) is not None:
        delta_params.append(model.ft_zone.weight)
    delta_ids = {id(p) for p in delta_params}
    base_params = [p for p in model.parameters() if id(p) not in delta_ids]

    opt = torch.optim.AdamW(
        [
            {"params": base_params, "lr": args.lr, "weight_decay": args.base_wd},
            {"params": delta_params, "lr": args.lr * args.delta_lr_mult, "weight_decay": args.delta_wd},
        ],
        betas=(0.9, 0.999),
    )
    steps_per_epoch = max(1, train_n // B)
    total_steps = max(1, int(round(args.epochs * steps_per_epoch)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr_min)
    ema_start = int(total_steps * args.ema_start_frac)
    ema_state = None
    ema_decay = args.ema_decay

    def wdl_hybrid_loss(logits, target_wdl, val_weight):
        # Hybrid BCE (non-vanishing gradients in winning/losing conversion!) + MSE
        bce = F.binary_cross_entropy_with_logits(logits, target_wdl, reduction="none")
        mse = (torch.sigmoid(logits) - target_wdl) ** 2
        # Normalize BCE to match MSE scale (~0.18 factor) + sharp decisive gradients
        return ((0.18 * bce + 0.50 * mse) * val_weight).mean()

    phase_lambdas = torch.clamp(
        torch.tensor([0.36, 0.42, 0.48, 0.54, 0.58, 0.62, 0.66, 0.70], device=device) + args.phase_wdl_shift,
        0.15, 0.90,
    )

    def compute_losses(batch):
        stm, ntm, ten, bkt, scp, wdl, vol, pf, pt, qt = batch
        val_raw, val_main, vol_pred, pol_from, pol_to = model(stm, ntm, ten, bkt)

        scale = EVAL_SCALE / args.wdl_scale
        search_wdl = torch.sigmoid(scp / args.wdl_scale)
        lam = phase_lambdas[bkt] if args.phase_wdl else args.wdl_lambda
        target_wdl = lam * search_wdl + (1.0 - lam) * wdl
        val_weight = 0.25 + 0.75 * qt

        # Joint Asymmetric Dual-Depth Calibration: both QSearch (val_raw) and Main Search (val_main) share the exact WDL scale!
        loss_wide = wdl_hybrid_loss(val_raw * scale, target_wdl, val_weight)
        loss_main = wdl_hybrid_loss(val_main * scale, target_wdl, val_weight)
        val_loss = 0.60 * loss_main + 0.40 * loss_wide

        # Insight #2 Volatility Loss
        outcome_surprise = torch.abs(search_wdl - wdl) * 0.8
        vol_target = torch.clamp(vol / 100.0 + outcome_surprise, 0.15, 2.60)
        vol_loss = F.smooth_l1_loss(vol_pred, vol_target)

        # Insight #4 Factorized Policy Loss (marginal or true Rank-4 joint 4096-way bilinear!)
        pol_w = 0.30 + 0.70 * qt
        if isinstance(pol_from, tuple):
            u0, v0, u4, v4 = pol_from
            logits_4096 = (u0.unsqueeze(2) + v0.unsqueeze(1) + 0.25 * torch.einsum("brf,brt->bft", u4, v4)).reshape(-1, 4096)
            pol_ce = 0.5 * F.cross_entropy(logits_4096, pf * 64 + pt, reduction="none")
        else:
            pol_ce = 0.5 * (F.cross_entropy(pol_from, pf, reduction="none") + F.cross_entropy(pol_to, pt, reduction="none"))
        pol_loss = (pol_ce * pol_w).mean()

        # Report pure MSE of val_main for clean apples-to-apples tracking across generations!
        val_mse_metric = (((torch.sigmoid(val_main * scale) - target_wdl) ** 2) * val_weight).mean()
        total = val_loss + 0.08 * vol_loss + 0.05 * pol_loss
        return total, val_mse_metric, vol_loss, pol_loss

    best_va = 1e9
    best_state = None
    global_step = 0
    t_start = time.time()

    def run_val(eval_model=None):
        m = model if eval_model is None else eval_model
        m.eval()
        v_val = v_vol = v_pol = 0.0
        v_nb = 0
        with torch.no_grad():
            for vs in range(0, val_n, B):
                vbatch = decode_to_device(val_idx[vs : min(vs + B, val_n)])
                stm, ntm, ten, bkt, scp, wdl, vol, pf, pt, qt = vbatch
                val_raw, val_main, vol_pred, pol_from, pol_to = m(stm, ntm, ten, bkt)
                pred_wdl = torch.sigmoid(val_main * (EVAL_SCALE / args.wdl_scale))
                search_wdl = torch.sigmoid(scp / args.wdl_scale)
                target_wdl = args.wdl_lambda * search_wdl + (1.0 - args.wdl_lambda) * wdl
                val_weight = 0.25 + 0.75 * qt
                vl = (((pred_wdl - target_wdl) ** 2) * val_weight).mean()
                outcome_surprise = torch.abs(search_wdl - wdl) * 0.8
                vol_target = torch.clamp(vol / 100.0 + outcome_surprise, 0.15, 2.60)
                voll = F.smooth_l1_loss(vol_pred, vol_target)
                if isinstance(pol_from, tuple):
                    u0, v0, u4, v4 = pol_from
                    logits_4096 = (u0.unsqueeze(2) + v0.unsqueeze(1) + 0.25 * torch.einsum("brf,brt->bft", u4, v4)).reshape(-1, 4096)
                    pl = 0.5 * F.cross_entropy(logits_4096, pf * 64 + pt)
                else:
                    pl = 0.5 * (F.cross_entropy(pol_from, pf) + F.cross_entropy(pol_to, pt))
                v_val += vl.item()
                v_vol += voll.item()
                v_pol += pl.item()
                v_nb += 1
        m.train()
        return v_val / max(v_nb, 1), v_vol / max(v_nb, 1), v_pol / max(v_nb, 1)

    def maybe_eval_and_record(tag_str, tr_val_avg):
        nonlocal best_va, best_state
        va_val, va_vol, va_pol = run_val(model)
        mark = ""
        if va_val < best_va:
            best_va = va_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *"
        ema_str = ""
        if ema_state is not None:
            saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
            ev_val, _, _ = run_val(model)
            ema_str = f" ema={ev_val:.5f}"
            if ev_val < best_va:
                best_va = ev_val
                best_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
                mark = " *EMA"
            model.load_state_dict(saved)
        lr_now = scheduler.get_last_lr()[0]
        print(
            f"  {tag_str} | tr_val={tr_val_avg:.5f} va_val={va_val:.5f}{ema_str} | "
            f"va_vol={va_vol:.4f} va_pol={va_pol:.3f} | lr={lr_now:.5f}{mark}",
            flush=True,
        )

    ep = 0
    while global_step < total_steps:
        ep += 1
        model.train()
        np.random.shuffle(train_idx)
        ep_val = ep_vol = ep_pol = 0.0
        nb = 0
        t0 = time.time()
        for s in range(0, train_n - B + 1, B):
            if global_step >= total_steps:
                break
            batch = decode_to_device(train_idx[s : s + B])
            opt.zero_grad(set_to_none=True)
            total, vl, voll, pl = compute_losses(batch)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            scheduler.step()
            model.clamp_weights_()
            ep_val += vl.item()
            ep_vol += voll.item()
            ep_pol += pl.item()
            nb += 1
            global_step += 1

            if ema_decay > 0.0 and global_step >= ema_start:
                with torch.no_grad():
                    if ema_state is None:
                        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    else:
                        for k, v in model.state_dict().items():
                            if v.is_floating_point():
                                ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                            else:
                                ema_state[k].copy_(v.detach())

            if args.eval_every > 0 and (global_step % args.eval_every) == 0:
                maybe_eval_and_record(f"step {global_step:4d}/{total_steps} (ep {ep})", ep_val / nb)

        dt = time.time() - t0
        pos_s = (nb * B) / max(dt, 1e-6)
        maybe_eval_and_record(f"Ep {ep:02d} ({pos_s/1e6:.2f}M pos/s, {dt:.1f}s)", ep_val / max(nb, 1))

    if best_state is not None:
        print(f"Restoring best unseen-game validation checkpoint (va_val={best_va:.5f})")
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.export_cnn(args.out)
    if args.ckpt_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.ckpt_out)), exist_ok=True)
        torch.save(model.state_dict(), args.ckpt_out)
        print(f"Saved checkpoint {args.ckpt_out}")
    print(f"Total training time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
