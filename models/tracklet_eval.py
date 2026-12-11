"""Tracklet-level feature extraction, strided chunking, and flip TTA.

Pipeline role:
- Inputs: an `ELPWMModel` instance, a video tracklet tensor `x` (`[T, 3, H, W]`
  or `[B, T, 3, H, W]`), `t_chunk`, `eval_mode` (`"chunked"`, `"uniform"`,
  `"strided"`, or `"tracklet_global"`), and `flip_tta` flag.
- Outputs: dict with tracklet descriptor `"f_hat_id"`, part reliability
  `"r_s"`, and frame/slot surprise map `"e_tm"`.
- Keeps `src/models/elp_wm.py` concise while adding strided reliability-weighted
  pooling and horizontal-flip test-time augmentation.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


def _l2_normalize_descriptor(
    feat: Tensor,
    head_mode: str,
    embed_dim: int,
    part_dim: int,
    num_parts: int,
) -> Tensor:
    """L2-normalize part descriptors block-by-block in FP32, else full vector."""
    feat_f = feat.float()
    if head_mode == "part" and feat_f.shape[-1] == embed_dim + num_parts * part_dim:
        blocks = [F.normalize(feat_f[..., :embed_dim], p=2, dim=-1)]
        offset = embed_dim
        for _ in range(num_parts):
            blocks.append(F.normalize(feat_f[..., offset : offset + part_dim], p=2, dim=-1))
            offset += part_dim
        return torch.cat(blocks, dim=-1)
    return F.normalize(feat_f, p=2, dim=-1)


def _extract_tracklet_global(
    model: Any,
    x_cur: Tensor,
    t_chunk: int,
    head_mode: str,
    num_parts: int,
) -> dict[str, Tensor]:
    """Pool frame tokens across all `L` frames, then run VoE and head once."""
    bsz, seq_len = x_cur.shape[:2]
    if head_mode == "global":
        cls_all = torch.cat(
            [model.backbone(chunk)["cls"] for chunk in x_cur.split(t_chunk, dim=1)],
            dim=1,
        )
        head_out = model.head(cls_all.mean(dim=1))
        return {
            "f_hat_id": head_out["f_hat_id"],
            "r_s": torch.ones((bsz, num_parts), device=x_cur.device, dtype=torch.float32),
            "e_tm": torch.zeros((bsz, seq_len, 1), device=x_cur.device, dtype=torch.float32),
        }

    u_all = torch.cat(
        [model.encode_frame_tokens(chunk)["u"] for chunk in x_cur.split(t_chunk, dim=1)],
        dim=1,
    )
    if model.spec.use_temporal_baseline and model.predictor is not None:
        u_for_agg = torch.cat(
            [model.predictor.forward_temporal_baseline(c) for c in u_all.split(t_chunk, dim=1)],
            dim=1,
        )
    else:
        u_for_agg = u_all

    if model.spec.use_voe_attn and model.predictor is not None:
        u_hat_all = torch.empty_like(u_all)
        n_chunks = math.ceil(seq_len / t_chunk)
        for c in range(n_chunks):
            idx_c = torch.arange(c, seq_len, n_chunks, device=x_cur.device)
            if len(idx_c) >= 2:
                with torch.no_grad():
                    u_hat_c = model.predictor.forward_lofo(u_all[:, idx_c])
                u_hat_all[:, idx_c] = u_hat_c.to(u_hat_all.dtype)
            else:
                u_hat_all[:, idx_c] = u_all[:, idx_c]
    else:
        u_hat_all = None

    voe_out = model.voe_agg(u_for_agg, u_hat_lofo=u_hat_all, voe_gamma_enabled=True)
    head_out = model.head(voe_out["m_s"])
    return {"f_hat_id": head_out["f_hat_id"], "r_s": voe_out["r_s"], "e_tm": voe_out["e_tm"]}


def extract_tracklet_features(
    model: Any,
    x: Tensor,
    t_chunk: int = 8,
    eval_mode: str = "chunked",
    flip_tta: bool = False,
) -> dict[str, Tensor]:
    """Extract tracklet descriptor across uniform, chunked, strided, and global regimes."""
    if eval_mode not in ("chunked", "uniform", "strided", "tracklet_global"):
        raise ValueError(
            f"Unsupported eval_mode {eval_mode!r}; expected 'chunked', 'uniform', 'strided', or 'tracklet_global'."
        )

    squeeze_batch = x.ndim == 4
    x_in = x.unsqueeze(0) if squeeze_batch else x
    head_mode = model.spec.head_mode
    embed_dim = model.head.embed_dim
    part_dim = model.head.part_dim
    num_parts = model.num_parts

    def _run_single(x_cur: Tensor) -> dict[str, Tensor]:
        seq_len = x_cur.shape[1]
        if eval_mode == "uniform" and seq_len > t_chunk:
            idx = torch.linspace(0, seq_len - 1, steps=t_chunk, device=x_cur.device).long()
            out = model.forward_clip_eval(x_cur[:, idx])
            return {"f_hat_id": out["f_hat_id"], "r_s": out["r_s"], "e_tm": out["e_tm"]}
        if seq_len <= t_chunk:
            out = model.forward_clip_eval(x_cur)
            return {"f_hat_id": out["f_hat_id"], "r_s": out["r_s"], "e_tm": out["e_tm"]}
        if eval_mode == "chunked":
            f_acc: Tensor | None = None
            r_acc: Tensor | None = None
            e_chunks: list[Tensor] = []
            for chunk in x_cur.split(t_chunk, dim=1):
                w = chunk.shape[1] / float(seq_len)
                out_c = model.forward_clip_eval(chunk)
                f_acc = out_c["f_hat_id"] * w if f_acc is None else f_acc + out_c["f_hat_id"] * w
                r_acc = out_c["r_s"] * w if r_acc is None else r_acc + out_c["r_s"] * w
                e_chunks.append(out_c["e_tm"])
            assert f_acc is not None and r_acc is not None
            return {"f_hat_id": f_acc, "r_s": r_acc, "e_tm": torch.cat(e_chunks, dim=1)}
        if eval_mode == "tracklet_global":
            return _extract_tracklet_global(model, x_cur, t_chunk, head_mode, num_parts)

        bsz = x_cur.shape[0]
        n_chunks = math.ceil(seq_len / t_chunk)
        f_g_num: Tensor | None = None
        f_p_num: Tensor | None = None
        w_g_den: Tensor | None = None
        w_p_den: Tensor | None = None
        r_acc: Tensor | None = None
        e_full: Tensor | None = None
        part_mode = False
        for c in range(n_chunks):
            idx_c = torch.arange(c, seq_len, n_chunks, device=x_cur.device)
            len_w = len(idx_c) / float(seq_len)
            out_c = model.forward_clip_eval(x_cur[:, idx_c])
            f_c = _l2_normalize_descriptor(
                out_c["f_hat_id"], head_mode, embed_dim, part_dim, num_parts
            )
            r_c = out_c["r_s"].float()
            w_g = r_c.mean(dim=-1, keepdim=True) * len_w
            e_c = out_c["e_tm"]
            part_mode = head_mode == "part" and f_c.shape[-1] == embed_dim + num_parts * part_dim
            if f_g_num is None:
                e_full = e_c.new_zeros((bsz, seq_len, e_c.shape[-1]))
                r_acc = r_c * len_w
                w_g_den = w_g
                if part_mode:
                    f_g_num = f_c[:, :embed_dim] * w_g
                    f_p = f_c[:, embed_dim:].reshape(bsz, num_parts, part_dim)
                    w_p = r_c * len_w
                    f_p_num = f_p * w_p.unsqueeze(-1)
                    w_p_den = w_p
                else:
                    f_g_num = f_c * w_g
            else:
                assert r_acc is not None and w_g_den is not None and e_full is not None
                r_acc = r_acc + r_c * len_w
                w_g_den = w_g_den + w_g
                if part_mode:
                    assert f_p_num is not None and w_p_den is not None
                    f_g_num = f_g_num + f_c[:, :embed_dim] * w_g
                    f_p = f_c[:, embed_dim:].reshape(bsz, num_parts, part_dim)
                    w_p = r_c * len_w
                    f_p_num = f_p_num + f_p * w_p.unsqueeze(-1)
                    w_p_den = w_p_den + w_p
                else:
                    f_g_num = f_g_num + f_c * w_g
            e_full[:, idx_c] = e_c
        assert f_g_num is not None and w_g_den is not None and r_acc is not None and e_full is not None
        f_g_final = f_g_num / w_g_den.clamp(min=1e-12)
        if part_mode:
            assert f_p_num is not None and w_p_den is not None
            f_p_final = (f_p_num / w_p_den.clamp(min=1e-12).unsqueeze(-1)).reshape(
                bsz, num_parts * part_dim
            )
            f_hat_id = torch.cat([f_g_final, f_p_final], dim=-1)
        else:
            f_hat_id = f_g_final
        return {"f_hat_id": f_hat_id, "r_s": r_acc, "e_tm": e_full}

    if not flip_tta:
        res = _run_single(x_in)
    else:
        orig = _run_single(x_in)
        flip = _run_single(torch.flip(x_in, dims=(-1,)))
        f_orig = _l2_normalize_descriptor(
            orig["f_hat_id"], head_mode, embed_dim, part_dim, num_parts
        )
        f_flip = _l2_normalize_descriptor(
            flip["f_hat_id"], head_mode, embed_dim, part_dim, num_parts
        )
        res = {
            "f_hat_id": 0.5 * (f_orig + f_flip),
            "r_s": 0.5 * (orig["r_s"] + flip["r_s"]),
            "e_tm": 0.5 * (orig["e_tm"] + flip["e_tm"]),
        }

    return {k: v.squeeze(0) for k, v in res.items()} if squeeze_batch else res
