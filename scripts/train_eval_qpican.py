"""
Portable 5-Fold Training and Evaluation Pipeline for Quasi-Pivotal Models (`M5: QP-ICAN-Pure` and `M6: QP-ICAN-Distill`).

Stage 1: Extracts 180 pre-whitened quasi-pivotal channels (`+x` and `-x`) and `K = 16` leak-free historical
         pseudo-online anchors `S_{hist,i}` (`x_{i,-H_i:-W_i-1}` vs `x_{i,-W_i:-1}`) via `src/qp_summaries.py`.
Stage 2: Fits 5-fold `GroupKFold` models `M5` (teacher-free, `distill_w=0.0`) and `M6` (soft-logit KD against
         out-of-fold reference logits on `fold != k`, `distill_w=0.65`, `T_kd=2.0`) with exact Z_2 Reynolds averaging.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.contextual_ssm_net import BreakPFN, cross_sectional_slice_auc_loss
from src.qp_summaries import MLP_LOG_IDX_125, N_QP_CHANNELS, extract_series_qp_180

_LOG_IDX = np.asarray(MLP_LOG_IDX_125, dtype=np.int64)


def stabilize_to_f16(mat_f32: np.ndarray) -> np.ndarray:
    x = np.asarray(mat_f32, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
    x[:, _LOG_IDX] = np.log1p(np.maximum(x[:, _LOG_IDX], 0.0))
    ax = np.abs(x)
    big = ax > 16.0
    if big.any():
        x[big] = np.sign(x[big]) * (16.0 + np.log1p(ax[big] - 16.0))
    return np.clip(x, -60.0, 60.0).astype(np.float16)


def extract_pseudo_online_anchors_16(xh: np.ndarray) -> np.ndarray:
    H = len(xh)
    if H < 48:
        return np.zeros((16, N_QP_CHANNELS), dtype=np.float16)
    wp = min(256, max(24, H // 4))
    fp = extract_series_qp_180(xh[:-wp], xh[-wp:])
    fp16 = stabilize_to_f16(fp)
    burn = min(24, wp // 3)
    idx = np.round(np.linspace(burn, wp - 1, 16)).astype(np.int64)
    return fp16[idx]


def make_length_buckets(lens: np.ndarray, batch_size: int, rng: np.random.Generator):
    noisy = lens.astype(np.float64) + rng.uniform(-3.0, 3.0, size=len(lens))
    order = np.argsort(noisy)
    batches = [order[i : i + batch_size] for i in range(0, len(lens), batch_size)]
    perm = rng.permutation(len(batches))
    return [batches[k] for k in perm]


def score_qpican_t4_z2(net: BreakPFN, pl_p, pl_m, on_p, on_m, mu, isd, H, L, offs, sids, batch_size: int = 192):
    net.eval()
    preds = {int(s): np.empty(int(L[s]), dtype=np.float32) for s in sids}
    order = sids[np.argsort(L[sids])]
    mu32 = mu.astype(np.float32)
    isd32 = isd.astype(np.float32)
    with torch.no_grad():
        for i in range(0, len(order), batch_size):
            grp = order[i : i + batch_size]
            B = len(grp)
            rh_p = np.clip((pl_p[grp].astype(np.float32) - mu32) * isd32, -10.0, 10.0)
            rh_m = np.clip((pl_m[grp].astype(np.float32) - mu32) * isd32, -10.0, 10.0)
            rh_cat = torch.from_numpy(np.concatenate([rh_p, rh_m], axis=0))
            hl_cat = torch.from_numpy(np.concatenate([H[grp], H[grp]]).astype(np.float32))
            for ph in range(4):
                p_lens = [max(0, (int(L[s]) - ph + 3) // 4) for s in grp]
                Tmax = max(p_lens) if p_lens else 0
                if Tmax == 0:
                    continue
                ro_p = np.zeros((B, Tmax, N_QP_CHANNELS), dtype=np.float32)
                ro_m = np.zeros((B, Tmax, N_QP_CHANNELS), dtype=np.float32)
                tt_b = np.zeros((B, Tmax), dtype=np.float32)
                for bi, s in enumerate(grp):
                    pl = p_lens[bi]
                    if pl > 0:
                        r0, r1 = int(offs[s]), int(offs[s + 1])
                        ro_p[bi, :pl] = np.clip((on_p[r0 + ph : r1 : 4].astype(np.float32) - mu32) * isd32, -10.0, 10.0)
                        ro_m[bi, :pl] = np.clip((on_m[r0 + ph : r1 : 4].astype(np.float32) - mu32) * isd32, -10.0, 10.0)
                        tt_b[bi, :pl] = ph + 4.0 * np.arange(pl, dtype=np.float32)
                ro_cat = torch.from_numpy(np.concatenate([ro_p, ro_m], axis=0))
                tt_cat = torch.from_numpy(np.concatenate([tt_b, tt_b], axis=0))
                z_cat = net(rh_cat, ro_cat, tt_cat, hl_cat, symmetric_z2=False)
                zp, zm = z_cat.chunk(2, dim=0)
                z_sym = (0.5 * (zp + zm)).numpy()
                for bi, s in enumerate(grp):
                    pl = p_lens[bi]
                    if pl > 0:
                        preds[int(s)][ph::4] = z_sym[bi, :pl]
    return preds


def fit_qpican_5fold(tag, pl_p_tr, pl_m_tr, pos_mm, neg_mm, H, L, tau, offs, fold_ser, is_grid, teacher_z_oof, distill_w, epochs, n_seeds, pl_te_p, pl_te_m, on_te_p, on_te_m, te_H, te_L, te_offs):
    t0 = time.time()
    oof_z = np.zeros(int(offs[-1]), dtype=np.float64)
    ng_sids = np.flatnonzero(~is_grid)

    seqs4_p, seqs4_m, labs4, teach4 = [], [], [], []
    lens4 = np.empty(len(ng_sids), dtype=np.int32)
    for i, s in enumerate(ng_sids):
        r0, r1 = int(offs[s]), int(offs[s + 1])
        li = r1 - r0
        ts = int(tau[s])
        i4 = np.arange(0, li, 4, dtype=np.int32)
        lens4[i] = len(i4)
        seqs4_p.append(np.asarray(pos_mm[r0 + i4], dtype=np.float16))
        seqs4_m.append(np.asarray(neg_mm[r0 + i4], dtype=np.float16))
        labs4.append((i4 >= ts).astype(np.float32) if ts >= 0 else np.zeros(len(i4), dtype=np.float32))
        teach4.append(teacher_z_oof[r0 + i4].astype(np.float32))

    te_acc_p = np.zeros(int(te_offs[-1]), dtype=np.float64)
    n_te_models = 0

    for fk in range(5):
        tr_mask_ng = fold_ser[ng_sids] != fk
        tr_slots = np.flatnonzero(tr_mask_ng)
        va_sids = ng_sids[~tr_mask_ng]

        cat_tr = np.concatenate([seqs4_p[sl].astype(np.float32) for sl in tr_slots[::2]], axis=0)
        mu = cat_tr.mean(axis=0).astype(np.float32)
        sd = cat_tr.std(axis=0).astype(np.float32)
        isd = np.where(sd > 1e-6, 1.0 / sd, 1.0).astype(np.float32)
        del cat_tr

        va_acc = {int(s): np.zeros(int(L[s]), dtype=np.float64) for s in va_sids}
        for sd_i in range(n_seeds):
            seed = 5000 + 100 * sd_i + fk
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = BreakPFN(n_raw_ch=N_QP_CHANNELS, d_model=80, n_heads=4, n_blocks=4, use_in_context=True, dropout=0.15)
            opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=4e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)

            net.train()
            for _ep in range(epochs):
                for b_sub in make_length_buckets(lens4[tr_slots], 128, rng):
                    grp_slots = tr_slots[b_sub]
                    grp_sids = ng_sids[grp_slots]
                    B = len(grp_slots)
                    Tmax = int(lens4[grp_slots].max())
                    rh_b = np.empty((B, 16, N_QP_CHANNELS), dtype=np.float32)
                    ro_b = np.zeros((B, Tmax, N_QP_CHANNELS), dtype=np.float32)
                    y_b = np.zeros((B, Tmax), dtype=np.float32)
                    tz_b = np.zeros((B, Tmax), dtype=np.float32)
                    m_b = np.zeros((B, Tmax), dtype=bool)
                    tt_b = np.broadcast_to((np.arange(Tmax, dtype=np.float32) * 4.0)[None, :], (B, Tmax)).copy()
                    flip = rng.random(B) < 0.5
                    for bi, sl in enumerate(grp_slots):
                        sid_g = int(grp_sids[bi])
                        lk = int(lens4[sl])
                        rh_raw = (pl_m_tr[sid_g] if flip[bi] else pl_p_tr[sid_g]).astype(np.float32)
                        sq_raw = (seqs4_m[sl] if flip[bi] else seqs4_p[sl]).astype(np.float32)
                        rh_b[bi] = np.clip((rh_raw - mu) * isd, -10.0, 10.0)
                        ro_b[bi, :lk] = np.clip((sq_raw - mu) * isd, -10.0, 10.0)
                        y_b[bi, :lk] = labs4[sl]
                        tz_b[bi, :lk] = teach4[sl]
                        m_b[bi, :lk] = True

                    logits = net(torch.from_numpy(rh_b), torch.from_numpy(ro_b), torch.from_numpy(tt_b), torch.from_numpy(H[grp_sids].astype(np.float32)), symmetric_z2=False)
                    mt = torch.from_numpy(m_b)
                    yt = torch.from_numpy(y_b)
                    bce = F.binary_cross_entropy_with_logits(logits[mt], yt[mt])
                    rnk = cross_sectional_slice_auc_loss(logits, yt, mt)
                    loss = (1.0 - distill_w) * (bce + 0.25 * rnk)
                    if distill_w > 0.0:
                        T_kd = 2.0
                        p_t = torch.sigmoid(torch.from_numpy(tz_b)[mt].clamp(-10.0, 10.0) / T_kd)
                        kd = F.binary_cross_entropy_with_logits(logits[mt] / T_kd, p_t) * (T_kd * T_kd)
                        loss = loss + distill_w * kd

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()

            p_va = score_qpican_t4_z2(net, pl_p_tr, pl_m_tr, pos_mm, neg_mm, mu, isd, H, L, offs, va_sids)
            for s, arr in p_va.items():
                va_acc[s] += arr.astype(np.float64) / float(n_seeds)

            te_sids = np.arange(len(te_L), dtype=np.int64)
            p_tep = score_qpican_t4_z2(net, pl_te_p, pl_te_m, on_te_p, on_te_m, mu, isd, te_H, te_L, te_offs, te_sids)
            for i_te in range(len(te_L)):
                a, b = int(te_offs[i_te]), int(te_offs[i_te + 1])
                te_acc_p[a:b] += p_tep[i_te].astype(np.float64)
            n_te_models += 1

        for s in va_sids:
            oof_z[int(offs[s]) : int(offs[s + 1])] = va_acc[int(s)]

    te_acc_p /= float(max(n_te_models, 1))
    print(f"  [{tag}] 5-fold all-tick OOF complete in {time.time()-t0:.1f}s!", flush=True)
    return oof_z, te_acc_p


def main():
    cache_dir = REPO_ROOT / "data" / "cache"
    res_dir = REPO_ROOT / "results"
    if not (cache_dir / "train.npz").exists():
        raise FileNotFoundError("Run `python scripts/prepare_benchmark_data.py --raw-dir ./data/raw` first.")

    tr = np.load(cache_dir / "train.npz", mmap_mode="r")
    te = np.load(cache_dir / "test.npz", mmap_mode="r")
    meta = np.load(res_dir / "benchmark_metadata.npz")
    teacher_z = np.load(res_dir / "oof_s1_ref.npz")["ref_cascade"].astype(np.float64)

    vals_tr, st_tr, H, L, tau = tr["values"], tr["start"], tr["H"], tr["L"], tr["tau"]
    is_grid = meta["is_grid_tr"].astype(bool)
    fold_ser = meta["fold_ser"]
    offs = np.concatenate([[0], np.cumsum(L)]).astype(np.int64)
    N = len(L)

    print("[1/2] Extracting 180 quasi-pivotal channels (+x and -x) and K=16 pre-break pseudo-online anchors...")
    pl_p_tr = np.zeros((N, 16, N_QP_CHANNELS), dtype=np.float16)
    pl_m_tr = np.zeros((N, 16, N_QP_CHANNELS), dtype=np.float16)
    pos_mm = np.memmap(cache_dir / "qp_pos180.f16", dtype=np.float16, mode="w+", shape=(int(offs[-1]), N_QP_CHANNELS))
    neg_mm = np.memmap(cache_dir / "qp_neg180.f16", dtype=np.float16, mode="w+", shape=(int(offs[-1]), N_QP_CHANNELS))
    for s in range(N):
        if is_grid[s]:
            continue
        s0, hi, li = int(st_tr[s]), int(H[s]), int(L[s])
        xh = vals_tr[s0 : s0 + hi].astype(np.float64)
        xo = vals_tr[s0 + hi : s0 + hi + li].astype(np.float64)
        r0, r1 = int(offs[s]), int(offs[s + 1])
        pos_mm[r0:r1] = stabilize_to_f16(extract_series_qp_180(xh, xo))
        neg_mm[r0:r1] = stabilize_to_f16(extract_series_qp_180(-xh, -xo))
        pl_p_tr[s] = extract_pseudo_online_anchors_16(xh)
        pl_m_tr[s] = extract_pseudo_online_anchors_16(-xh)
    pos_mm.flush()
    neg_mm.flush()

    tv, ts_i, tH, tL = te["values"], te["start"], te["H"], te["L"]
    te_offs = np.concatenate([[0], np.cumsum(tL)]).astype(np.int64)
    pl_te_p = np.zeros((len(tL), 16, N_QP_CHANNELS), dtype=np.float16)
    pl_te_m = np.zeros((len(tL), 16, N_QP_CHANNELS), dtype=np.float16)
    on_te_p = np.zeros((int(te_offs[-1]), N_QP_CHANNELS), dtype=np.float16)
    on_te_m = np.zeros((int(te_offs[-1]), N_QP_CHANNELS), dtype=np.float16)
    for i in range(len(tL)):
        s0, hi, li = int(ts_i[i]), int(tH[i]), int(tL[i])
        xh = tv[s0 : s0 + hi].astype(np.float64)
        xo = tv[s0 + hi : s0 + hi + li].astype(np.float64)
        a, b = int(te_offs[i]), int(te_offs[i + 1])
        on_te_p[a:b] = stabilize_to_f16(extract_series_qp_180(xh, xo))
        on_te_m[a:b] = stabilize_to_f16(extract_series_qp_180(-xh, -xo))
        pl_te_p[i] = extract_pseudo_online_anchors_16(xh)
        pl_te_m[i] = extract_pseudo_online_anchors_16(-xh)

    print("[2/2] Training 5-fold GroupKFold QP-ICAN models (M5: Pure, M6: Distill)...")
    torch.set_num_threads(4)
    z_m5, m5_tep = fit_qpican_5fold("M5_QPICAN_Pure", pl_p_tr, pl_m_tr, pos_mm, neg_mm, H, L, tau, offs, fold_ser, is_grid, teacher_z, 0.0, 9, 1, pl_te_p, pl_te_m, on_te_p, on_te_m, tH, tL, te_offs)
    z_m6, m6_tep = fit_qpican_5fold("M6_QPICAN_Distill", pl_p_tr, pl_m_tr, pos_mm, neg_mm, H, L, tau, offs, fold_ser, is_grid, teacher_z, 0.65, 11, 2, pl_te_p, pl_te_m, on_te_p, on_te_m, tH, tL, te_offs)

    np.savez_compressed(cache_dir / "retrained_qpican_oof.npz", z_m5=z_m5.astype(np.float32), z_m6=z_m6.astype(np.float32), m5_tep=m5_tep.astype(np.float32), m6_tep=m6_tep.astype(np.float32))
    print("[DONE] Saved retrained QP-ICAN 5-fold predictions to `data/cache/retrained_qpican_oof.npz`!")


if __name__ == "__main__":
    main()
