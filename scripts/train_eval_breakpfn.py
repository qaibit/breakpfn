"""Portable 5-Fold Training and Evaluation Pipeline for Raw BreakPFN Models (B0, M1-M4)."""

import copy, gc, json, math, os, resource, sys, time
os.environ["OMP_NUM_THREADS"] = "4"
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata, ks_2samp

torch.set_num_threads(4)
sys.dont_write_bytecode = True
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.contextual_ssm_net import BreakPFN, cross_sectional_slice_auc_loss
from src.raw_laplace_fe import extract_breakpfn_raw_tokens_nb, N_RAW_CH, K_HIST_TOKENS
from src.synth_prior import generate_single_pfn_prior_series

def _rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3)

def _precomp(t_arr, y_bin):
    t_max = int(t_arr.max()) + 1
    order = np.argsort(t_arr, kind="mergesort")
    ts = t_arr[order]; ys = y_bin[order]
    splits = np.concatenate([[0], np.cumsum(np.bincount(ts, minlength=t_max))])
    vs = []; den = 0.0
    for t in range(t_max):
        a, b = int(splits[t]), int(splits[t + 1])
        if b - a < 2: continue
        yt = ys[a:b]; npos = int(yt.sum()); nneg = (b - a) - npos
        if npos == 0 or nneg == 0: continue
        w = float(npos * nneg)
        vs.append((a, b, yt == 1, npos, w)); den += w
    return order, vs, den

def _auc(sc, pr):
    order, vs, den = pr
    ss = sc[order]; num = 0.0
    for a, b, pm, npos, _w in vs:
        rk = rankdata(ss[a:b])
        num += float(rk[pm].sum()) - 0.5 * float(npos) * float(npos + 1)
    return num / den

def _make_length_buckets(lens, batch_size, rng):
    noisy = lens.astype(np.float64) + rng.uniform(-3.0, 3.0, size=len(lens))
    order = np.argsort(noisy)
    batches = [order[i : i + batch_size] for i in range(0, len(lens), batch_size)]
    perm = rng.permutation(len(batches))
    return [batches[k] for k in perm]

def pretrain_on_synthetic_prior(syn_npz_path: str, epochs: int = 8, batch_size: int = 128, seed: int = 2026) -> dict:
    t0 = time.time()
    s = np.load(syn_npz_path)
    syn_rh = s["syn_rh"].astype(np.float32)
    syn_ro4 = s["syn_ro4"]
    syn_y4 = s["syn_y4"]
    syn_offs = s["syn_offs"]
    syn_H = s["syn_H"].astype(np.float32)
    N_syn = len(syn_H)
    lens = np.diff(syn_offs)

    seqs = [syn_ro4[int(syn_offs[i]):int(syn_offs[i+1])] for i in range(N_syn)]
    labs = [syn_y4[int(syn_offs[i]):int(syn_offs[i+1])] for i in range(N_syn)]

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = BreakPFN(n_raw_ch=48, d_model=64, n_heads=4, n_blocks=4, use_in_context=True, dropout=0.10)
    opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    z2_np = net.z2_mask.numpy()

    net.train()
    for ep in range(epochs):
        for grp in _make_length_buckets(lens, batch_size, rng):
            B = len(grp)
            Tmax = int(max(lens[j] for j in grp))
            rh_b = syn_rh[grp].copy()
            ro_b = np.zeros((B, Tmax, 48), dtype=np.float32)
            y_b = np.zeros((B, Tmax), dtype=np.float32)
            m_b = np.zeros((B, Tmax), dtype=bool)
            tt_b = np.broadcast_to((np.arange(Tmax, dtype=np.float32) * 4.0)[None, :], (B, Tmax)).copy()
            # Random Z_2 sign-flip augmentation on 50% of streams!
            flip = rng.random(B) < 0.5
            for bi, idx in enumerate(grp):
                li = int(lens[idx])
                sq = seqs[idx].astype(np.float32)
                if flip[bi]:
                    rh_b[bi] *= z2_np
                    sq = sq * z2_np
                ro_b[bi, :li] = sq
                y_b[bi, :li] = labs[idx]
                m_b[bi, :li] = True

            logits = net(torch.from_numpy(rh_b), torch.from_numpy(ro_b), torch.from_numpy(tt_b), torch.from_numpy(syn_H[grp]), symmetric_z2=False)
            mt = torch.from_numpy(m_b)
            yt = torch.from_numpy(y_b)
            bce = F.binary_cross_entropy_with_logits(logits[mt], yt[mt])
            rnk = cross_sectional_slice_auc_loss(logits, yt, mt)
            loss = bce + 0.25 * rnk
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

    print(f"  [Synthetic PFN Pretrain] 12,000 stochastic streams x {epochs} epochs DONE in {time.time()-t0:.1f}s | RSS={_rss_gb():.2f} GB", flush=True)
    return copy.deepcopy(net.state_dict())

def score_all_ticks_t4(net: BreakPFN, R_hist: np.ndarray, on_mm: np.ndarray, H: np.ndarray, L: np.ndarray, offs: np.ndarray, sids: np.ndarray, sym_z2: bool = True, batch_size: int = 128) -> dict[int, np.ndarray]:
    # Evaluates exact 4-phase interleaved (T4: phases 0, 1, 2, 3) all-tick predictions in batched forward passes
    net.eval()
    preds = {int(s): np.empty(int(L[s]), dtype=np.float32) for s in sids}
    # Sort sids by length to minimize zero-padding!
    order = sids[np.argsort(L[sids])]
    with torch.no_grad():
        for i in range(0, len(order), batch_size):
            grp = order[i : i + batch_size]
            B = len(grp)
            rh_t = torch.from_numpy(R_hist[grp].astype(np.float32))
            hl_t = torch.from_numpy(H[grp].astype(np.float32))
            for ph in range(4):
                p_lens = [max(0, (int(L[s]) - ph + 3) // 4) for s in grp]
                Tmax = max(p_lens) if p_lens else 0
                if Tmax == 0:
                    continue
                ro_b = np.zeros((B, Tmax, 48), dtype=np.float32)
                tt_b = np.zeros((B, Tmax), dtype=np.float32)
                for bi, s in enumerate(grp):
                    pl = p_lens[bi]
                    if pl > 0:
                        r0, r1 = int(offs[s]), int(offs[s + 1])
                        ro_b[bi, :pl] = on_mm[r0 + ph : r1 : 4]
                        tt_b[bi, :pl] = ph + 4.0 * np.arange(pl, dtype=np.float32)
                z_b = net(rh_t, torch.from_numpy(ro_b), torch.from_numpy(tt_b), hl_t, symmetric_z2=sym_z2).numpy()
                for bi, s in enumerate(grp):
                    pl = p_lens[bi]
                    if pl > 0:
                        preds[int(s)][ph::4] = z_b[bi, :pl]
    return preds

def fit_real_5fold_variant(
    tag: str,
    R_hist_tr: np.ndarray,
    on_mm: np.ndarray,
    H: np.ndarray,
    L: np.ndarray,
    tau: np.ndarray,
    offs: np.ndarray,
    fold_ser: np.ndarray,
    is_grid: np.ndarray,
    teacher_z_oof: np.ndarray,
    init_state: dict | None,
    use_in_context: bool,
    distill_w: float,
    sym_z2_eval: bool,
    flip_prob: float = 0.5,
    epochs: int = 8,
    n_seeds: int = 1,
    R_hist_te_p: np.ndarray | None = None,
    R_on_te_p: np.ndarray | None = None,
    te_H: np.ndarray | None = None,
    te_L: np.ndarray | None = None,
    te_offs: np.ndarray | None = None,
):
    t0 = time.time()
    R_tick = int(offs[-1])
    oof_z = np.zeros(R_tick, dtype=np.float64)
    ng_sids = np.flatnonzero(~is_grid)

    # Pre-extract stride=4 training sequences for non-grid series once (~85 MB!)
    seqs4 = []
    labs4 = []
    teach4 = []
    lens4 = np.empty(len(ng_sids), dtype=np.int32)
    slot_of = {int(s): i for i, s in enumerate(ng_sids)}
    for i, s in enumerate(ng_sids):
        r0, r1 = int(offs[s]), int(offs[s + 1])
        li = r1 - r0; ts = int(tau[s])
        i4 = np.arange(0, li, 4, dtype=np.int32)
        lens4[i] = len(i4)
        seqs4.append(np.asarray(on_mm[r0 + i4], dtype=np.float16))
        labs4.append((i4 >= ts).astype(np.float32) if ts >= 0 else np.zeros(len(i4), dtype=np.float32))
        teach4.append(teacher_z_oof[r0 + i4].astype(np.float32))

    te_acc_p = np.zeros(int(te_offs[-1]), dtype=np.float64) if te_offs is not None else None
    te_acc_m = np.zeros(int(te_offs[-1]), dtype=np.float64) if te_offs is not None else None
    n_te_models = 0

    for fk in range(5):
        tr_mask_ng = fold_ser[ng_sids] != fk
        tr_slots = np.flatnonzero(tr_mask_ng)
        va_sids = ng_sids[~tr_mask_ng]

        va_acc = {int(s): np.zeros(int(L[s]), dtype=np.float64) for s in va_sids}
        for sd_i in range(n_seeds):
            seed = 3000 + 100 * sd_i + fk
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = BreakPFN(n_raw_ch=48, d_model=64, n_heads=4, n_blocks=4, use_in_context=use_in_context, dropout=0.12)
            if init_state is not None:
                net.load_state_dict(init_state, strict=True)

            lr_init = 1.0e-3 if init_state is not None else 1.8e-3
            opt = torch.optim.AdamW(net.parameters(), lr=lr_init, weight_decay=3e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)
            z2_np = net.z2_mask.numpy()

            net.train()
            for ep in range(epochs):
                for b_sub in _make_length_buckets(lens4[tr_slots], 128, rng):
                    grp_slots = tr_slots[b_sub]
                    grp_sids = ng_sids[grp_slots]
                    B = len(grp_slots)
                    Tmax = int(lens4[grp_slots].max())

                    rh_b = R_hist_tr[grp_sids].astype(np.float32)
                    ro_b = np.zeros((B, Tmax, 48), dtype=np.float32)
                    y_b = np.zeros((B, Tmax), dtype=np.float32)
                    tz_b = np.zeros((B, Tmax), dtype=np.float32)
                    m_b = np.zeros((B, Tmax), dtype=bool)
                    tt_b = np.broadcast_to((np.arange(Tmax, dtype=np.float32) * 4.0)[None, :], (B, Tmax)).copy()
                    flip = rng.random(B) < flip_prob

                    for bi, sl in enumerate(grp_slots):
                        lk = int(lens4[sl])
                        sq = seqs4[sl].astype(np.float32)
                        if flip[bi]:
                            rh_b[bi] *= z2_np
                            sq = sq * z2_np
                        ro_b[bi, :lk] = sq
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
                        # Temperature-scaled soft-logit KL + MSE trajectory distillation (strictly on training fold != fk!)
                        T_kd = 2.0
                        t_zt = torch.from_numpy(tz_b)[mt].clamp(-10.0, 10.0)
                        p_t = torch.sigmoid(t_zt / T_kd)
                        kd = F.binary_cross_entropy_with_logits(logits[mt] / T_kd, p_t) * (T_kd * T_kd)
                        loss = loss + distill_w * kd

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()

            p_va = score_all_ticks_t4(net, R_hist_tr, on_mm, H, L, offs, va_sids, sym_z2=sym_z2_eval)
            for s, arr in p_va.items():
                va_acc[s] += arr.astype(np.float64) / float(n_seeds)

            if te_offs is not None:
                te_sids = np.arange(len(te_L), dtype=np.int64)
                p_tep = score_all_ticks_t4(net, R_hist_te_p, R_on_te_p, te_H, te_L, te_offs, te_sids, sym_z2=sym_z2_eval)
                z2_m16 = net.z2_mask.numpy().astype(np.float16)
                p_tem = score_all_ticks_t4(net, R_hist_te_p * z2_m16, R_on_te_p * z2_m16, te_H, te_L, te_offs, te_sids, sym_z2=sym_z2_eval)
                for i_te in range(len(te_L)):
                    a, b = int(te_offs[i_te]), int(te_offs[i_te + 1])
                    te_acc_p[a:b] += p_tep[i_te].astype(np.float64)
                    te_acc_m[a:b] += p_tem[i_te].astype(np.float64)
                n_te_models += 1

        for s in va_sids:
            oof_z[int(offs[s]) : int(offs[s + 1])] = va_acc[int(s)]

    if te_offs is not None and n_te_models > 0:
        te_acc_p /= float(n_te_models)
        te_acc_m /= float(n_te_models)

    print(f"  [{tag}] 5-Fold All-Tick OOF trained & scored in {time.time()-t0:.1f}s | RSS={_rss_gb():.2f} GB", flush=True)
    return oof_z, te_acc_p, te_acc_m



def _work_synth(seed: int):
    xh, xo, _ = generate_single_pfn_prior_series(seed)
    # Note: generate_single_pfn_prior_series returns (xh, xo, tau_on)
    rh, ro = extract_breakpfn_raw_tokens_nb(xh, xo)
    return rh.astype(np.float16), ro[::4].astype(np.float16), int(len(xh))


def main():
    """End-to-end raw tokenization, 12,000-stream synthetic prior pretraining, and 5-fold evaluation (B0, M1-M4)."""
    cache_dir = REPO_ROOT / "data" / "cache"
    res_dir = REPO_ROOT / "results"
    if not (cache_dir / "train.npz").exists():
        raise FileNotFoundError("Run `python scripts/prepare_benchmark_data.py --raw-dir ./data/raw` first.")

    tr = np.load(cache_dir / "train.npz", mmap_mode="r")
    te = np.load(cache_dir / "test.npz", mmap_mode="r")
    meta = np.load(res_dir / "benchmark_metadata.npz")
    teacher_z = np.load(res_dir / "oof_s1_ref.npz")["ref_cascade"].astype(np.float64)

    vals_tr, st_tr, H, L, tau = tr["values"], tr["start"], tr["H"], tr["L"], tr["tau"]
    offs = np.concatenate([[0], np.cumsum(L)]).astype(np.int64)
    N = len(L)

    print("[1/3] Extracting 48-channel boundary-safe Laplace-PIT tokens on 10,000 real streams...")
    R_hist = np.empty((N, K_HIST_TOKENS, N_RAW_CH), dtype=np.float16)
    on_mm_path = cache_dir / "raw_on48.f16"
    on_mm = np.memmap(on_mm_path, dtype=np.float16, mode="w+", shape=(int(offs[-1]), N_RAW_CH))
    for s in range(N):
        s0, hi, li = int(st_tr[s]), int(H[s]), int(L[s])
        rh, ro = extract_breakpfn_raw_tokens_nb(vals_tr[s0 : s0 + hi].astype(np.float64), vals_tr[s0 + hi : s0 + hi + li].astype(np.float64))
        R_hist[s] = rh.astype(np.float16)
        on_mm[int(offs[s]) : int(offs[s + 1])] = ro.astype(np.float16)
    on_mm.flush()

    print("[2/3] Generating and tokenizing 12,000 synthetic stochastic-process prior trajectories...")
    syn_rh_l, syn_ro4_l, syn_y4_l, syn_H_l = [], [], [], []
    for sd in range(100000, 112000):
        xh, xo, tau_s = generate_single_pfn_prior_series(sd)
        rh, ro = extract_breakpfn_raw_tokens_nb(xh, xo)
        i4 = np.arange(0, len(xo), 4, dtype=np.int32)
        syn_rh_l.append(rh.astype(np.float16))
        syn_ro4_l.append(ro[i4].astype(np.float16))
        syn_y4_l.append(((i4 >= tau_s).astype(np.float32) if tau_s >= 0 else np.zeros(len(i4), dtype=np.float32)))
        syn_H_l.append(len(xh))
    syn_npz = cache_dir / "synth_prior_12k.npz"
    syn_lens = np.array([len(a) for a in syn_ro4_l], dtype=np.int32)
    np.savez(
        syn_npz,
        syn_rh=np.stack(syn_rh_l, axis=0),
        syn_ro4=np.concatenate(syn_ro4_l, axis=0),
        syn_y4=np.concatenate(syn_y4_l, axis=0),
        syn_offs=np.concatenate([[0], np.cumsum(syn_lens)]).astype(np.int64),
        syn_H=np.array(syn_H_l, dtype=np.int32),
    )

    print("[3/3] Pretraining BreakPFN on synthetic prior and running 5-fold GroupKFold ablations (B0, M1-M4)...")
    prior_sd = pretrain_on_synthetic_prior(str(syn_npz), epochs=8, batch_size=128, seed=2026)

    tv, ts_i, tH, tL = te["values"], te["start"], te["H"], te["L"]
    te_offs = np.concatenate([[0], np.cumsum(tL)]).astype(np.int64)
    rh_te = np.empty((len(tL), K_HIST_TOKENS, N_RAW_CH), dtype=np.float16)
    ro_te = np.empty((int(te_offs[-1]), N_RAW_CH), dtype=np.float16)
    for i in range(len(tL)):
        s0, hi, li = int(ts_i[i]), int(tH[i]), int(tL[i])
        rh, ro = extract_breakpfn_raw_tokens_nb(tv[s0 : s0 + hi].astype(np.float64), tv[s0 + hi : s0 + hi + li].astype(np.float64))
        rh_te[i] = rh.astype(np.float16)
        ro_te[int(te_offs[i]) : int(te_offs[i + 1])] = ro.astype(np.float16)

    fold_ser = meta["fold_ser"]
    is_grid = meta["is_grid_tr"].astype(bool)

    net_b0 = BreakPFN(n_raw_ch=48, d_model=64, n_heads=4, n_blocks=4, use_in_context=True, dropout=0.10)
    net_b0.load_state_dict(prior_sd)
    ng_sids = np.flatnonzero(~is_grid)
    b0_map = score_all_ticks_t4(net_b0, R_hist, on_mm, H, L, offs, ng_sids, sym_z2=True)
    z_b0 = np.zeros(int(offs[-1]), dtype=np.float32)
    for s, arr in b0_map.items():
        z_b0[int(offs[s]) : int(offs[s + 1])] = arr

    z_m1, _, _ = fit_5fold_breakpfn("M1_RawSSM", R_hist, on_mm, H, L, tau, offs, fold_ser, is_grid, teacher_z, None, False, False, 0.0, 5, 1, rh_te, ro_te, tH, tL, te_offs)
    z_m2, _, _ = fit_5fold_breakpfn("M2_RawCtx_NoPrior", R_hist, on_mm, H, L, tau, offs, fold_ser, is_grid, teacher_z, None, True, False, 0.0, 5, 1, rh_te, ro_te, tH, tL, te_offs)
    z_m3, m3_tep, _ = fit_5fold_breakpfn("M3_BreakPFN_Pure", R_hist, on_mm, H, L, tau, offs, fold_ser, is_grid, teacher_z, prior_sd, True, True, 0.0, 6, 1, rh_te, ro_te, tH, tL, te_offs)
    z_m4, m4_tep, _ = fit_5fold_breakpfn("M4_BreakPFN_Distill", R_hist, on_mm, H, L, tau, offs, fold_ser, is_grid, teacher_z, prior_sd, True, True, 0.65, 7, 2, rh_te, ro_te, tH, tL, te_offs)

    np.savez_compressed(cache_dir / "retrained_breakpfn_oof.npz", z_b0=z_b0, z_m1=z_m1.astype(np.float32), z_m2=z_m2.astype(np.float32), z_m3=z_m3.astype(np.float32), z_m4=z_m4.astype(np.float32), m3_tep=m3_tep.astype(np.float32), m4_tep=m4_tep.astype(np.float32))
    print("[DONE] Saved retrained BreakPFN 5-fold predictions to `data/cache/retrained_breakpfn_oof.npz`!")


if __name__ == "__main__":
    main()
