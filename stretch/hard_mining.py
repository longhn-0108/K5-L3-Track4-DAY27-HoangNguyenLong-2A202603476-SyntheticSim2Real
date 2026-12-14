"""ST2 (+5 điểm) · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm 50% ngân sách mẫu tổng hợp.

Chấm điểm độ bất định của det-v1 trên kho dữ liệu tổng hợp đã làm sạch
(cur_X = [gen_curated; sim_targeted_dr]), chỉ giữ lại 50% mẫu gần biên quyết định nhất
(|p - 0.5| nhỏ nhất, phân xử hoà tất định theo chỉ số mẫu) và so sánh đường cong trộn
cùng ngân sách qua ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85) giữa:
  (i)   Toàn bộ 100% kho tổng hợp sạch (tham chiếu),
  (ii)  Chọn ngẫu nhiên 50% (seed=42 cố định VÀ trung bình ± độ lệch chuẩn qua 20 seed 0..19),
  (iii) Hard-mining 50% thuần (|p - 0.5| nhỏ nhất),
  (iv)  Hard-mining 50% có cân bằng lớp (select_informative_budget, min_class_ratio=0.40).

Chạy trực tiếp:
    .\\.venv\\Scripts\\python.exe stretch/hard_mining.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lib.io import DataPack, load_pack, write_json
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt

STRETCH_DIR = LAB / "stretch"
ALPHAS: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
MAX_DAY_DROP: float = 0.04
MAX_DAY_FPR: float = 0.05
DR_SEED: int = 12
SINGLE_RANDOM_SEED: int = 42
MULTI_RANDOM_SEEDS: list[int] = list(range(20))


def build_cleaned_synth_pool(pack: DataPack) -> dict:
    """Xây dựng kho dữ liệu tổng hợp sạch khớp chính xác chuỗi CP2 -> CP3 -> CP4 -> CP5 của run.py."""
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    tk, _ = label_trust.filter_label_trust(G)
    gen_keep, _ = curation.dedup_and_decontaminate(G["emb"], tk, X_va)

    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=DR_SEED)

    gen_X = G["emb"][gen_keep]
    gen_y = G["label"][gen_keep]
    cur_X = np.vstack([gen_X, sim_dr])
    cur_y = np.concatenate([gen_y, csy])
    is_from_gen = np.concatenate([
        np.ones(len(gen_y), dtype=bool),
        np.zeros(len(csy), dtype=bool),
    ])

    m_v1 = train_detector_head(X_tr, y_tr)
    v1_probs = m_v1.predict_proba(cur_X)
    boundary_dist = np.abs(v1_probs - 0.5)
    uncertainty_u = 1.0 - np.abs(2.0 * v1_probs - 1.0)

    return {
        "X_tr": X_tr,
        "y_tr": y_tr,
        "X_va": X_va,
        "y_va": y_va,
        "sl_va": sl_va,
        "cur_X": cur_X,
        "cur_y": cur_y,
        "is_from_gen": is_from_gen,
        "n_gen_clean": int(len(gen_y)),
        "n_sim_clean": int(len(csy)),
        "v1_probs": v1_probs,
        "boundary_dist": boundary_dist,
        "uncertainty_u": uncertainty_u,
    }


def summarize_subset(mask: np.ndarray, pool: dict) -> dict:
    """Thống kê thành phần nguồn, tỷ lệ lớp và độ bất định của một tập con được chọn."""
    sub_y = pool["cur_y"][mask]
    sub_dist = pool["boundary_dist"][mask]
    sub_u = pool["uncertainty_u"][mask]
    sub_gen = pool["is_from_gen"][mask]
    n = int(len(sub_y))
    pos = int(np.sum(sub_y == 1))
    neg = n - pos
    return {
        "n_samples": n,
        "budget_fraction": float(n / max(1, len(pool["cur_y"]))),
        "pos_count": pos,
        "neg_count": neg,
        "pos_ratio": float(pos / max(1, n)),
        "from_gen_count": int(np.sum(sub_gen)),
        "from_sim_count": int(np.sum(~sub_gen)),
        "mean_boundary_dist": float(np.mean(sub_dist)) if n > 0 else 0.0,
        "max_boundary_dist": float(np.max(sub_dist)) if n > 0 else 0.0,
        "mean_uncertainty_u": float(np.mean(sub_u)) if n > 0 else 0.0,
    }


def run_mixing_sweep(pool: dict, mask: np.ndarray) -> dict:
    """Chạy đường cong trộn cùng ngân sách qua ALPHAS cho một tập con tổng hợp."""
    X_tr, y_tr = pool["X_tr"], pool["y_tr"]
    X_va, y_va, sl_va = pool["X_va"], pool["y_va"], pool["sl_va"]
    sub_X = pool["cur_X"][mask]
    sub_y = pool["cur_y"][mask]

    sweep: list[dict] = []
    heads: dict[float, object] = {}
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, sub_X, sub_y, a)
        mh = train_detector_head(Xm, ym, wm)
        heads[a] = mh
        probs_va = mh.predict_proba(X_va)
        sm = audit.slice_metrics(y_va, probs_va, sl_va)
        sweep.append({
            "alpha": float(a),
            "night_rain_recall": float(sm["per_slice"]["night_rain"]["recall"]),
            "night_rain_f1": float(sm["per_slice"]["night_rain"]["f1"]),
            "night_rain_precision": float(sm["per_slice"]["night_rain"]["precision"]),
            "day_clear_f1": float(sm["per_slice"]["day_clear"]["f1"]),
            "day_clear_recall": float(sm["per_slice"]["day_clear"]["recall"]),
            "day_occluded_recall": float(sm["per_slice"]["day_occluded"]["recall"]),
            "macro_recall": float(sm["macro_recall"]),
            "ece": float(mixing.expected_calibration_error(y_va, probs_va)),
        })

    choice = mixing.select_mix_ratio(sweep, max_day_drop=MAX_DAY_DROP)
    best_a = float(choice["selected_alpha"])
    best_row = next(r for r in sweep if abs(r["alpha"] - best_a) < 1e-9)
    best_head = heads[best_a]
    best_probs = best_head.predict_proba(X_va)
    cal_th = mixing.calibrate_decision_threshold(y_va, best_probs, sl_va, max_day_fpr=MAX_DAY_FPR)
    cal_sm = audit.slice_metrics(y_va, best_probs, sl_va, threshold=float(cal_th["threshold"]))

    return {
        "subset_stats": summarize_subset(mask, pool),
        "sweep": sweep,
        "selection": choice,
        "at_selected_alpha_th050": {
            "selected_alpha": best_a,
            "night_rain_recall": best_row["night_rain_recall"],
            "night_rain_f1": best_row["night_rain_f1"],
            "day_clear_f1": best_row["day_clear_f1"],
            "day_clear_recall": best_row["day_clear_recall"],
            "macro_recall": best_row["macro_recall"],
            "ece": best_row["ece"],
        },
        "calibrated_at_selected_alpha": {
            "threshold": float(cal_th["threshold"]),
            "night_rain_recall": float(cal_th["night_rain_recall"]),
            "night_rain_f1": float(cal_th["night_rain_f1"]),
            "day_clear_fpr": float(cal_th["day_clear_fpr"]),
            "day_clear_f1": float(cal_sm["per_slice"]["day_clear"]["f1"]),
            "day_clear_recall": float(cal_sm["per_slice"]["day_clear"]["recall"]),
            "macro_recall": float(cal_sm["macro_recall"]),
        },
    }


def evaluate_dataset_st2(name: str, pack_path: Path) -> dict:
    """Chạy đầy đủ 4 chiến lược ST2 trên một gói dữ liệu."""
    pack = load_pack(pack_path)
    pool = build_cleaned_synth_pool(pack)
    n_pool = len(pool["cur_y"])
    k_50 = n_pool // 2

    # (i) Full 100% cleaned synthetic pool
    full_mask = np.ones(n_pool, dtype=bool)
    res_full = run_mixing_sweep(pool, full_mask)

    # (ii-a) Random 50% single seed = 42
    rng42 = np.random.default_rng(SINGLE_RANDOM_SEED)
    rand42_mask = np.zeros(n_pool, dtype=bool)
    rand42_mask[rng42.choice(n_pool, size=k_50, replace=False)] = True
    res_rand42 = run_mixing_sweep(pool, rand42_mask)

    # (ii-b) Random 50% across 20 seeds (0..19)
    seed_runs = []
    for s in MULTI_RANDOM_SEEDS:
        rng_s = np.random.default_rng(s)
        m_s = np.zeros(n_pool, dtype=bool)
        m_s[rng_s.choice(n_pool, size=k_50, replace=False)] = True
        seed_runs.append(run_mixing_sweep(pool, m_s))

    metric_keys = (
        "night_rain_recall",
        "night_rain_f1",
        "day_clear_f1",
        "day_clear_recall",
        "macro_recall",
        "ece",
    )
    rand20_sweep = []
    for a_idx, a in enumerate(ALPHAS):
        agg_row: dict[str, float] = {"alpha": float(a)}
        for mk in metric_keys:
            vals = np.array([sr["sweep"][a_idx][mk] for sr in seed_runs], dtype=float)
            agg_row[f"{mk}_mean"] = float(np.mean(vals))
            agg_row[f"{mk}_std"] = float(np.std(vals, ddof=0))
        rand20_sweep.append(agg_row)

    sel_alphas_20 = [sr["at_selected_alpha_th050"]["selected_alpha"] for sr in seed_runs]
    unique_a, counts_a = np.unique(sel_alphas_20, return_counts=True)
    mode_alpha = float(unique_a[int(np.argmax(counts_a))])
    rand20_at_selected = {
        "num_seeds": len(MULTI_RANDOM_SEEDS),
        "mode_selected_alpha": mode_alpha,
        "mean_selected_alpha": float(np.mean(sel_alphas_20)),
        "selected_alpha_counts": {f"{float(ua):.2f}": int(ca) for ua, ca in zip(unique_a, counts_a)},
    }
    for mk in metric_keys:
        vals_sel = np.array([sr["at_selected_alpha_th050"][mk] for sr in seed_runs], dtype=float)
        rand20_at_selected[f"{mk}_mean"] = float(np.mean(vals_sel))
        rand20_at_selected[f"{mk}_std"] = float(np.std(vals_sel, ddof=0))

    for mk in ("night_rain_recall", "night_rain_f1", "day_clear_f1", "macro_recall"):
        vals_cal = np.array([sr["calibrated_at_selected_alpha"][mk] for sr in seed_runs], dtype=float)
        rand20_at_selected[f"calibrated_{mk}_mean"] = float(np.mean(vals_cal))
        rand20_at_selected[f"calibrated_{mk}_std"] = float(np.std(vals_cal, ddof=0))

    rand20_pos_ratios = [sr["subset_stats"]["pos_ratio"] for sr in seed_runs]
    rand20_dists = [sr["subset_stats"]["mean_boundary_dist"] for sr in seed_runs]

    # (iii) Hard-mining 50%: |p - 0.5| nhỏ nhất (phân xử hoà tất định theo chỉ số tăng dần)
    order_hard = np.lexsort((np.arange(n_pool), pool["boundary_dist"]))
    hard_mask = np.zeros(n_pool, dtype=bool)
    hard_mask[order_hard[:k_50]] = True
    res_hard = run_mixing_sweep(pool, hard_mask)

    # (iv) Class-balanced Hard-mining 50% (select_informative_budget với min_class_ratio=0.40)
    bal_hard_mask = curation.select_informative_budget(
        pool["cur_y"],
        pool["v1_probs"],
        np.ones(n_pool, dtype=bool),
        budget_k=k_50,
        min_class_ratio=0.40,
    )
    res_bal_hard = run_mixing_sweep(pool, bal_hard_mask)

    # So sánh trực tiếp Hard-mining 50% vs Random 50% (20 seeds) tại từng mốc alpha
    alpha_gains = []
    for a_idx, a in enumerate(ALPHAS):
        r20 = rand20_sweep[a_idx]
        rh = res_hard["sweep"][a_idx]
        rb = res_bal_hard["sweep"][a_idx]
        rf = res_full["sweep"][a_idx]
        alpha_gains.append({
            "alpha": float(a),
            "hard_minus_rand20_nr_recall": float(rh["night_rain_recall"] - r20["night_rain_recall_mean"]),
            "hard_minus_rand20_nr_f1": float(rh["night_rain_f1"] - r20["night_rain_f1_mean"]),
            "bal_hard_minus_rand20_nr_recall": float(rb["night_rain_recall"] - r20["night_rain_recall_mean"]),
            "bal_hard_minus_rand20_nr_f1": float(rb["night_rain_f1"] - r20["night_rain_f1_mean"]),
            "hard_minus_full_nr_recall": float(rh["night_rain_recall"] - rf["night_rain_recall"]),
            "bal_hard_minus_full_nr_recall": float(rb["night_rain_recall"] - rf["night_rain_recall"]),
        })

    return {
        "dataset": name,
        "mshv": pack.meta.get("mshv"),
        "pool_overview": {
            "total_cleaned_synth": n_pool,
            "budget_50pct_k": k_50,
            "curated_gen_count": pool["n_gen_clean"],
            "adapted_sim_count": pool["n_sim_clean"],
            "full_pos_ratio": res_full["subset_stats"]["pos_ratio"],
            "full_mean_boundary_dist": res_full["subset_stats"]["mean_boundary_dist"],
        },
        "strategies": {
            "full_100pct": res_full,
            "random_50pct_seed42": res_rand42,
            "random_50pct_20seeds": {
                "subset_stats_mean": {
                    "n_samples": k_50,
                    "budget_fraction": float(k_50 / max(1, n_pool)),
                    "pos_ratio_mean": float(np.mean(rand20_pos_ratios)),
                    "pos_ratio_std": float(np.std(rand20_pos_ratios, ddof=0)),
                    "mean_boundary_dist_mean": float(np.mean(rand20_dists)),
                },
                "sweep": rand20_sweep,
                "at_selected_alpha_th050": rand20_at_selected,
            },
            "hard_50pct": res_hard,
            "balanced_hard_50pct": res_bal_hard,
        },
        "per_alpha_gains": alpha_gains,
    }


def plot_st2_hard_mining(my_res: dict, out_path: Path) -> None:
    """Vẽ biểu đồ 2 khung cho ST2: (1) Recall đêm mưa theo alpha, (2) F1 ban ngày & ngưỡng bảo vệ."""
    strat = my_res["strategies"]
    alphas_pct = np.array([a * 100 for a in ALPHAS], dtype=float)

    full_sw = strat["full_100pct"]["sweep"]
    r42_sw = strat["random_50pct_seed42"]["sweep"]
    r20_sw = strat["random_50pct_20seeds"]["sweep"]
    hard_sw = strat["hard_50pct"]["sweep"]
    bal_sw = strat["balanced_hard_50pct"]["sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=140)

    # Khung 1: night_rain Recall (%) qua ALPHAS
    r20_nr_mean = np.array([r["night_rain_recall_mean"] * 100 for r in r20_sw])
    r20_nr_std = np.array([r["night_rain_recall_std"] * 100 for r in r20_sw])

    ax1.fill_between(
        alphas_pct, r20_nr_mean - r20_nr_std, r20_nr_mean + r20_nr_std,
        color="#94a3b8", alpha=0.28, label="Random 50% (±1 std, 20 seeds)",
    )
    ax1.plot(
        alphas_pct, [r["night_rain_recall"] * 100 for r in full_sw],
        "k--", lw=1.9, marker="s", markersize=4.8,
        label=f"Full 100% ({my_res['pool_overview']['total_cleaned_synth']} mẫu)",
    )
    ax1.plot(
        alphas_pct, r20_nr_mean,
        "o-", color="#64748b", lw=1.9, markersize=4.8,
        label="Random 50% (trung bình 20 seeds)",
    )
    ax1.plot(
        alphas_pct, [r["night_rain_recall"] * 100 for r in r42_sw],
        ":", color="#94a3b8", lw=1.4,
        label="Random 50% (seed=42)",
    )
    ax1.plot(
        alphas_pct, [r["night_rain_recall"] * 100 for r in hard_sw],
        "^-", color="#dc2626", lw=2.2, markersize=5.8,
        label=f"Hard-mining 50% (|p−0.5| nhỏ nhất, {my_res['pool_overview']['budget_50pct_k']} mẫu)",
    )
    ax1.plot(
        alphas_pct, [r["night_rain_recall"] * 100 for r in bal_sw],
        "d-.", color="#0f766e", lw=2.0, markersize=5.5,
        label="Class-balanced Hard 50% (min_class=0.40)",
    )

    ax1.set_xlabel("Tỷ lệ trọng số dữ liệu tổng hợp α (%)")
    ax1.set_ylabel("Recall đêm mưa trên tập val thật (%)")
    ax1.set_title(f"ST2 · Recall đêm mưa cùng ngân sách ({my_res['mshv']})", fontsize=9.8)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.93)

    # Khung 2: day_clear F1 (%) với ngưỡng bảo vệ max_day_drop = 4% & chú thích F1 đêm mưa tại alpha*
    base_dc_f1 = full_sw[0]["day_clear_f1"] * 100
    r20_dc_mean = np.array([r["day_clear_f1_mean"] * 100 for r in r20_sw])
    r20_dc_std = np.array([r["day_clear_f1_std"] * 100 for r in r20_sw])

    ax2.fill_between(
        alphas_pct, r20_dc_mean - r20_dc_std, r20_dc_mean + r20_dc_std,
        color="#94a3b8", alpha=0.24,
    )
    ax2.plot(
        alphas_pct, [r["day_clear_f1"] * 100 for r in full_sw],
        "k--", lw=1.8, marker="s", markersize=4.5, label="Full 100% · Day F1",
    )
    ax2.plot(
        alphas_pct, r20_dc_mean,
        "o-", color="#64748b", lw=1.8, markersize=4.5, label="Random 50% (mean 20 seeds) · Day F1",
    )
    ax2.plot(
        alphas_pct, [r["day_clear_f1"] * 100 for r in hard_sw],
        "^-", color="#dc2626", lw=2.1, markersize=5.5, label="Hard-mining 50% · Day F1",
    )
    ax2.plot(
        alphas_pct, [r["day_clear_f1"] * 100 for r in bal_sw],
        "d-.", color="#0f766e", lw=1.9, markersize=5.2, label="Class-balanced Hard 50% · Day F1",
    )
    ax2.axhline(
        base_dc_f1 - MAX_DAY_DROP * 100, color="#b91c1c", ls="--", lw=1.5,
        label=f"Sàn bảo vệ Day F1 (−{MAX_DAY_DROP*100:.0f} đ% = {base_dc_f1 - MAX_DAY_DROP*100:.1f}%)",
    )

    h_sel = strat["hard_50pct"]["at_selected_alpha_th050"]
    b_sel = strat["balanced_hard_50pct"]["at_selected_alpha_th050"]
    r_sel = strat["random_50pct_20seeds"]["at_selected_alpha_th050"]
    f_sel = strat["full_100pct"]["at_selected_alpha_th050"]
    box_txt = (
        f"Tại α* thoả sàn bảo vệ (max_day_drop=4%):\n"
        f"• Full 100% (α*={f_sel['selected_alpha']*100:.0f}%): NR Rec {f_sel['night_rain_recall']*100:.1f}%, NR F1 {f_sel['night_rain_f1']*100:.1f}%\n"
        f"• Random 50% (20 seeds): NR Rec {r_sel['night_rain_recall_mean']*100:.1f}±{r_sel['night_rain_recall_std']*100:.1f}%, "
        f"NR F1 {r_sel['night_rain_f1_mean']*100:.1f}±{r_sel['night_rain_f1_std']*100:.1f}%\n"
        f"• Hard 50% (α*={h_sel['selected_alpha']*100:.0f}%): NR Rec {h_sel['night_rain_recall']*100:.1f}%, NR F1 {h_sel['night_rain_f1']*100:.1f}%\n"
        f"• Balanced Hard 50% (α*={b_sel['selected_alpha']*100:.0f}%): NR Rec {b_sel['night_rain_recall']*100:.1f}%, NR F1 {b_sel['night_rain_f1']*100:.1f}%"
    )
    ax2.text(
        0.03, 0.05, box_txt,
        transform=ax2.transAxes, fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.94},
    )

    ax2.set_xlabel("Tỷ lệ trọng số dữ liệu tổng hợp α (%)")
    ax2.set_ylabel("F1 ban ngày (day_clear — nhóm bảo vệ) (%)")
    ax2.set_title("ST2 · Ràng buộc bảo vệ nhóm ban ngày & điểm chọn α*", fontsize=9.8)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.5, framealpha=0.93)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def print_vietnamese_report(my_res: dict) -> None:
    """In bảng so sánh Markdown tiếng Việt rõ ràng ra stdout."""
    ov = my_res["pool_overview"]
    st = my_res["strategies"]
    print(f"## ST2 · Tuyển chọn mẫu khó (Hard-Mining 50%) trên `data/my_data` (MSHV `{my_res['mshv']}`)\n")
    print(
        f"- Kho tổng hợp sạch 100%: **{ov['total_cleaned_synth']} mẫu** "
        f"(`{ov['curated_gen_count']}` AI-gen sạch + `{ov['adapted_sim_count']}` Sim Targeted-DR), "
        f"ngân sách 50%: **`k = {ov['budget_50pct_k']}` mẫu**.\n"
    )

    print("### 1. Thống kê tập con & Kết quả tại `α*` (ràng buộc `max_day_drop = 4%`)\n")
    print(
        "| Chiến lược tuyển chọn | Số mẫu | Tỷ lệ dương (`y=1`) | `mean(|p_v1 - 0.5|)` | "
        "`α*` chọn | NR Recall (`th=0.50`) | NR F1 (`th=0.50`) | Day F1 (`th=0.50`) | "
        "Macro Recall | NR F1 (`th*` hiệu chuẩn) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    rows_meta = [
        ("Full 100% (tham chiếu)", st["full_100pct"]),
        ("Random 50% (`seed=42`)", st["random_50pct_seed42"]),
        ("Hard-mining 50% (`|p-0.5|` nhỏ nhất)", st["hard_50pct"]),
        ("Class-balanced Hard 50% (`min_class=0.40`)", st["balanced_hard_50pct"]),
    ]
    for label, blk in rows_meta:
        ss = blk["subset_stats"]
        sel = blk["at_selected_alpha_th050"]
        cal = blk["calibrated_at_selected_alpha"]
        print(
            f"| {label} | {ss['n_samples']} | {ss['pos_ratio']*100:.1f}% | {ss['mean_boundary_dist']:.4f} | "
            f"{sel['selected_alpha']*100:.0f}% | {sel['night_rain_recall']*100:.2f}% | "
            f"{sel['night_rain_f1']*100:.2f}% | {sel['day_clear_f1']*100:.2f}% | "
            f"{sel['macro_recall']*100:.2f}% | {cal['night_rain_f1']*100:.2f}% (`th*={cal['threshold']:.2f}`) |"
        )
        if label == "Random 50% (`seed=42`)":
            r20_ss = st["random_50pct_20seeds"]["subset_stats_mean"]
            r20_sel = st["random_50pct_20seeds"]["at_selected_alpha_th050"]
            print(
                f"| Random 50% (`mean ± std`, 20 seeds `0..19`) | {r20_ss['n_samples']} | "
                f"{r20_ss['pos_ratio_mean']*100:.1f}±{r20_ss['pos_ratio_std']*100:.1f}% | "
                f"{r20_ss['mean_boundary_dist_mean']:.4f} | mode {r20_sel['mode_selected_alpha']*100:.0f}% | "
                f"{r20_sel['night_rain_recall_mean']*100:.2f}±{r20_sel['night_rain_recall_std']*100:.2f}% | "
                f"{r20_sel['night_rain_f1_mean']*100:.2f}±{r20_sel['night_rain_f1_std']*100:.2f}% | "
                f"{r20_sel['day_clear_f1_mean']*100:.2f}±{r20_sel['day_clear_f1_std']*100:.2f}% | "
                f"{r20_sel['macro_recall_mean']*100:.2f}±{r20_sel['macro_recall_std']*100:.2f}% | "
                f"{r20_sel['calibrated_night_rain_f1_mean']*100:.2f}±{r20_sel['calibrated_night_rain_f1_std']*100:.2f}% |"
            )

    print("\n### 2. Đường cong trộn `night_rain` Recall / F1 và `day_clear` F1 theo `α`\n")
    print(
        "| `α` | Full 100% NR Rec | Random 50% (20 seeds) NR Rec | Hard 50% NR Rec | "
        "Balanced Hard 50% NR Rec | Random 50% NR F1 | Hard 50% NR F1 | Balanced Hard 50% NR F1 | Hard 50% Day F1 |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for idx, a in enumerate(ALPHAS):
        rf = st["full_100pct"]["sweep"][idx]
        r20 = st["random_50pct_20seeds"]["sweep"][idx]
        rh = st["hard_50pct"]["sweep"][idx]
        rb = st["balanced_hard_50pct"]["sweep"][idx]
        print(
            f"| {a*100:4.0f}% | {rf['night_rain_recall']*100:6.2f}% | "
            f"{r20['night_rain_recall_mean']*100:5.2f}±{r20['night_rain_recall_std']*100:4.2f}% | "
            f"{rh['night_rain_recall']*100:6.2f}% | {rb['night_rain_recall']*100:6.2f}% | "
            f"{r20['night_rain_f1_mean']*100:5.2f}±{r20['night_rain_f1_std']*100:4.2f}% | "
            f"{rh['night_rain_f1']*100:6.2f}% | {rb['night_rain_f1']*100:6.2f}% | "
            f"{rh['day_clear_f1']*100:6.2f}% |"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ST2: Hard-Example Curation tiết kiệm 50% ngân sách dữ liệu tổng hợp")
    ap.add_argument("--data", default=str(LAB / "data" / "my_data"), help="Đường dẫn gói dữ liệu chính")
    ap.add_argument("--out-json", default=str(STRETCH_DIR / "st2_results.json"))
    ap.add_argument("--out-fig", default=str(STRETCH_DIR / "fig_st2_hard_mining.png"))
    args = ap.parse_args(argv)

    my_res = evaluate_dataset_st2("my_data", Path(args.data))

    cross_verification: dict[str, dict] = {}
    for fix_name in ("P1", "P2"):
        p = LAB / "tests" / "fixtures" / fix_name
        if (p / "meta.json").is_file():
            fx = evaluate_dataset_st2(fix_name, p)
            cross_verification[fix_name] = {
                "pool_overview": fx["pool_overview"],
                "full_100pct_at_selected": fx["strategies"]["full_100pct"]["at_selected_alpha_th050"],
                "random_50pct_20seeds_at_selected": fx["strategies"]["random_50pct_20seeds"]["at_selected_alpha_th050"],
                "hard_50pct_at_selected": fx["strategies"]["hard_50pct"]["at_selected_alpha_th050"],
                "balanced_hard_50pct_at_selected": fx["strategies"]["balanced_hard_50pct"]["at_selected_alpha_th050"],
            }

    out_json = Path(args.out_json)
    out_fig = Path(args.out_fig)
    plot_st2_hard_mining(my_res, out_fig)

    payload = {
        "task": "ST2_hard_example_curation_50pct",
        "primary_mshv": my_res["mshv"],
        "alphas": list(ALPHAS),
        "max_day_drop": MAX_DAY_DROP,
        "my_data": my_res,
        "cross_dataset_verification": cross_verification,
    }
    write_json(out_json, payload)
    print_vietnamese_report(my_res)
    print(f"\nĐã ghi kết quả ST2 tại: {out_json.relative_to(LAB)} và {out_fig.relative_to(LAB)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
