"""ST1 (+5 điểm) · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay 60 mẫu.

Quét lưới 2D (min_iou, min_score) trên tập con kiểm tay 60 mẫu (audit_mask, audit_is_clean)
với max_ghosts=0 sao cho clean_precision_kept >= 0.98 và tối đa hoá số mẫu giữ lại
trong tập kiểm tay (kept_in_audit), sau đó chạy trọn chuỗi CP2 -> CP3 -> CP4 -> CP5
để đo thay đổi Recall/F1 lát cắt night_rain và day_clear trên data/my_data cùng P1, P2.

Chạy trực tiếp:
    .\\.venv\\Scripts\\python.exe stretch/tune_trust.py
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
TARGET_PRECISION: float = 0.98
FIXED_MIN_IOU: float = 0.60
FIXED_MIN_SCORE: float = 0.55
MAX_GHOSTS: int = 0
DR_SEED: int = 12

IOU_GRID: list[float] = [round(0.25 + 0.05 * i, 2) for i in range(13)]    # 0.25 .. 0.85
SCORE_GRID: list[float] = [round(0.25 + 0.05 * i, 2) for i in range(13)]  # 0.25 .. 0.85


def scan_trust_grid(
    gen_pack: dict[str, np.ndarray],
    iou_grid: list[float] = IOU_GRID,
    score_grid: list[float] = SCORE_GRID,
    max_ghosts: int = MAX_GHOSTS,
    min_precision: float = TARGET_PRECISION,
) -> dict:
    """Quét lưới 2D (min_iou, min_score) trên tập kiểm tay 60 mẫu.

    Quy tắc chọn tất định trong các điểm thoả clean_precision_kept >= min_precision:
        1. Tối đa hoá kept_in_audit (số mẫu giữ lại trong 60 mẫu kiểm tay).
        2. Ưu tiên clean_precision_kept cao hơn.
        3. Ưu tiên kept trên toàn bộ gen_pool cao hơn.
        4. Khi vẫn hoà (tức giữ y hệt tập mẫu trên toàn gen_pool), chọn ngưỡng chặt/an toàn
           hơn (min_iou + min_score lớn hơn, rồi min_iou lớn hơn, rồi min_score lớn hơn)
           để giữ biên an toàn bảo thủ, tránh lọt nhiễu sát biên chưa nằm trong 60 mẫu audit.
    """
    audit_mask = gen_pack["audit_mask"]
    audit_is_clean = gen_pack["audit_is_clean"]

    n_iou, n_sc = len(iou_grid), len(score_grid)
    kept_audit_mat = np.zeros((n_iou, n_sc), dtype=int)
    prec_mat = np.zeros((n_iou, n_sc), dtype=float)
    kept_pool_mat = np.zeros((n_iou, n_sc), dtype=int)

    cells: list[dict] = []
    feasible_cells: list[dict] = []

    for i_idx, miou in enumerate(iou_grid):
        for j_idx, mscore in enumerate(score_grid):
            keep_mask, rep = label_trust.filter_label_trust(
                gen_pack, min_iou=miou, min_score=mscore, max_ghosts=max_ghosts
            )
            aq = label_trust.audit_filter_quality(keep_mask, audit_mask, audit_is_clean)
            feasible = bool(aq["clean_precision_kept"] + 1e-12 >= min_precision and aq["kept_in_audit"] > 0)

            kept_audit_mat[i_idx, j_idx] = int(aq["kept_in_audit"])
            prec_mat[i_idx, j_idx] = float(aq["clean_precision_kept"])
            kept_pool_mat[i_idx, j_idx] = int(rep["kept"])

            cell = {
                "min_iou": float(miou),
                "min_score": float(mscore),
                "kept_in_audit": int(aq["kept_in_audit"]),
                "clean_precision_kept": float(aq["clean_precision_kept"]),
                "dirty_rejection_recall": float(aq["dirty_rejection_recall"]),
                "residual_noise_rate": float(aq["residual_noise_rate"]),
                "pool_kept": int(rep["kept"]),
                "pool_retention_rate": float(rep["retention_rate"]),
                "dropped_missing": int(rep["dropped_missing"]),
                "dropped_low_iou": int(rep["dropped_low_iou"]),
                "dropped_ghost": int(rep["dropped_ghost"]),
                "feasible": feasible,
            }
            cells.append(cell)
            if feasible:
                feasible_cells.append(cell)

    def _rank_key(c: dict) -> tuple:
        return (
            int(c["kept_in_audit"]),
            round(float(c["clean_precision_kept"]), 9),
            int(c["pool_kept"]),
            round(float(c["min_iou"] + c["min_score"]), 6),
            round(float(c["min_iou"]), 6),
            round(float(c["min_score"]), 6),
        )

    if feasible_cells:
        best_cell = max(feasible_cells, key=_rank_key)
    else:
        # Dự phòng nếu không điểm lưới nào đạt ngưỡng min_precision
        best_cell = max(
            cells,
            key=lambda c: (
                round(float(c["clean_precision_kept"]), 9),
                int(c["kept_in_audit"]),
                int(c["pool_kept"]),
                round(float(c["min_iou"] + c["min_score"]), 6),
            ),
        )

    audit_total = int(np.sum(audit_mask.astype(bool)))
    audit_clean_total = int(np.sum(np.asarray(audit_is_clean) == 1))
    return {
        "iou_grid": iou_grid,
        "score_grid": score_grid,
        "target_precision": min_precision,
        "audit_total": audit_total,
        "audit_clean_total": audit_clean_total,
        "audit_dirty_total": audit_total - audit_clean_total,
        "num_grid_points": len(cells),
        "num_feasible_points": len(feasible_cells),
        "best": best_cell,
        "kept_audit_matrix": kept_audit_mat,
        "precision_matrix": prec_mat,
        "kept_pool_matrix": kept_pool_mat,
        "all_cells": cells,
    }


def run_pipeline_with_thresholds(
    pack: DataPack,
    min_iou: float,
    min_score: float,
    max_ghosts: int = MAX_GHOSTS,
    sim_dr_cache: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Chạy chuỗi CP2 -> CP3 -> CP4 -> CP5 cho một cặp (min_iou, min_score) cố định."""
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    # CP2: Label Trust
    trust_keep, trust_rep = label_trust.filter_label_trust(
        G, min_iou=min_iou, min_score=min_score, max_ghosts=max_ghosts
    )
    audit_q = label_trust.audit_filter_quality(trust_keep, G["audit_mask"], G["audit_is_clean"])

    # CP3: Dedup & Decontaminate
    gen_keep, dedup_stats = curation.dedup_and_decontaminate(G["emb"], trust_keep, X_va)

    # CP4: Targeted DR (seed=12 khớp run.py)
    if sim_dr_cache is None:
        csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
        gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
        sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=DR_SEED)
        sim_clean_y = csy
    else:
        sim_dr, sim_clean_y = sim_dr_cache

    # CP5: Trộn cùng ngân sách & chọn alpha* + hiệu chuẩn ngưỡng quyết định
    cur_X = np.vstack([G["emb"][gen_keep], sim_dr])
    cur_y = np.concatenate([G["label"][gen_keep], sim_clean_y])

    sweep: list[dict] = []
    heads: dict[float, object] = {}
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
        mh = train_detector_head(Xm, ym, wm)
        heads[a] = mh
        probs_va = mh.predict_proba(X_va)
        sm = audit.slice_metrics(y_va, probs_va, sl_va)
        sweep.append({
            "alpha": float(a),
            "night_rain_recall": float(sm["per_slice"]["night_rain"]["recall"]),
            "night_rain_f1": float(sm["per_slice"]["night_rain"]["f1"]),
            "night_rain_precision": float(sm["per_slice"]["night_rain"]["precision"]),
            "day_clear_recall": float(sm["per_slice"]["day_clear"]["recall"]),
            "day_clear_f1": float(sm["per_slice"]["day_clear"]["f1"]),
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
        "thresholds": {
            "min_iou": float(min_iou),
            "min_score": float(min_score),
            "max_ghosts": int(max_ghosts),
        },
        "cp2_filter_report": trust_rep,
        "cp2_audit_quality": audit_q,
        "cp3_dedup_decontamination": dedup_stats,
        "curated_gen_samples": int(np.sum(gen_keep)),
        "adapted_sim_samples": int(len(sim_dr)),
        "total_curated_synth_pool": int(len(cur_y)),
        "cp5_sweep": sweep,
        "cp5_selection": choice,
        "cp5_at_selected_alpha_th050": {
            "selected_alpha": best_a,
            "night_rain_recall": best_row["night_rain_recall"],
            "night_rain_f1": best_row["night_rain_f1"],
            "day_clear_f1": best_row["day_clear_f1"],
            "day_clear_recall": best_row["day_clear_recall"],
            "macro_recall": best_row["macro_recall"],
            "ece": best_row["ece"],
        },
        "cp5_calibrated": {
            "threshold": float(cal_th["threshold"]),
            "night_rain_recall": float(cal_th["night_rain_recall"]),
            "night_rain_f1": float(cal_th["night_rain_f1"]),
            "day_clear_fpr": float(cal_th["day_clear_fpr"]),
            "day_clear_f1": float(cal_sm["per_slice"]["day_clear"]["f1"]),
            "day_clear_recall": float(cal_sm["per_slice"]["day_clear"]["recall"]),
            "macro_recall": float(cal_sm["macro_recall"]),
        },
    }


def evaluate_dataset_st1(name: str, pack_path: Path) -> tuple[dict, dict]:
    """Đánh giá ST1 đầy đủ (quét lưới + so sánh baseline vs tuned) trên một gói dữ liệu."""
    pack = load_pack(pack_path)
    R, S = pack.real, pack.sim
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=DR_SEED)
    sim_cache = (sim_dr, csy)

    grid_info = scan_trust_grid(pack.gen)
    best_cell = grid_info["best"]

    baseline_res = run_pipeline_with_thresholds(
        pack, FIXED_MIN_IOU, FIXED_MIN_SCORE, MAX_GHOSTS, sim_dr_cache=sim_cache
    )
    tuned_res = run_pipeline_with_thresholds(
        pack, best_cell["min_iou"], best_cell["min_score"], MAX_GHOSTS, sim_dr_cache=sim_cache
    )

    b_th05 = baseline_res["cp5_at_selected_alpha_th050"]
    t_th05 = tuned_res["cp5_at_selected_alpha_th050"]
    b_cal = baseline_res["cp5_calibrated"]
    t_cal = tuned_res["cp5_calibrated"]

    delta = {
        "audit_kept_gain": int(tuned_res["cp2_audit_quality"]["kept_in_audit"])
        - int(baseline_res["cp2_audit_quality"]["kept_in_audit"]),
        "pool_kept_cp2_gain": int(tuned_res["cp2_filter_report"]["kept"])
        - int(baseline_res["cp2_filter_report"]["kept"]),
        "curated_gen_cp3_gain": int(tuned_res["curated_gen_samples"])
        - int(baseline_res["curated_gen_samples"]),
        "night_rain_recall_th050_delta": float(t_th05["night_rain_recall"] - b_th05["night_rain_recall"]),
        "night_rain_f1_th050_delta": float(t_th05["night_rain_f1"] - b_th05["night_rain_f1"]),
        "day_clear_f1_th050_delta": float(t_th05["day_clear_f1"] - b_th05["day_clear_f1"]),
        "macro_recall_th050_delta": float(t_th05["macro_recall"] - b_th05["macro_recall"]),
        "night_rain_recall_calibrated_delta": float(t_cal["night_rain_recall"] - b_cal["night_rain_recall"]),
        "night_rain_f1_calibrated_delta": float(t_cal["night_rain_f1"] - b_cal["night_rain_f1"]),
    }

    per_alpha_delta = []
    for b_row, t_row in zip(baseline_res["cp5_sweep"], tuned_res["cp5_sweep"]):
        per_alpha_delta.append({
            "alpha": b_row["alpha"],
            "fixed_nr_recall": b_row["night_rain_recall"],
            "tuned_nr_recall": t_row["night_rain_recall"],
            "delta_nr_recall": float(t_row["night_rain_recall"] - b_row["night_rain_recall"]),
            "fixed_nr_f1": b_row["night_rain_f1"],
            "tuned_nr_f1": t_row["night_rain_f1"],
            "delta_nr_f1": float(t_row["night_rain_f1"] - b_row["night_rain_f1"]),
            "fixed_dc_f1": b_row["day_clear_f1"],
            "tuned_dc_f1": t_row["day_clear_f1"],
        })

    summary = {
        "dataset": name,
        "mshv": pack.meta.get("mshv"),
        "grid_search": {
            "iou_range": [IOU_GRID[0], IOU_GRID[-1], 0.05],
            "score_range": [SCORE_GRID[0], SCORE_GRID[-1], 0.05],
            "target_precision": TARGET_PRECISION,
            "audit_total": grid_info["audit_total"],
            "audit_clean_total": grid_info["audit_clean_total"],
            "audit_dirty_total": grid_info["audit_dirty_total"],
            "num_grid_points": grid_info["num_grid_points"],
            "num_feasible_points": grid_info["num_feasible_points"],
            "selected_cell": best_cell,
        },
        "fixed_baseline": baseline_res,
        "tuned_st1": tuned_res,
        "delta_tuned_minus_fixed": delta,
        "per_alpha_comparison": per_alpha_delta,
    }
    return summary, grid_info


def plot_st1_grid(my_summary: dict, my_grid: dict, all_summaries: dict[str, dict], out_path: Path) -> None:
    """Vẽ biểu đồ 2 khung cho ST1: (1) Heatmap 2D tập kiểm tay 60 mẫu, (2) Đường cong CP5 theo alpha."""
    iou_grid = my_grid["iou_grid"]
    score_grid = my_grid["score_grid"]
    kept_mat = my_grid["kept_audit_matrix"].astype(float)
    prec_mat = my_grid["precision_matrix"]

    masked_kept = np.where(prec_mat + 1e-12 >= TARGET_PRECISION, kept_mat, np.nan)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=140)

    # Khung trái: Heatmap 2D kept_in_audit trên vùng hợp lệ precision >= 0.98
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#f3d6d6")
    im = ax1.imshow(masked_kept, origin="lower", aspect="auto", cmap=cmap)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Số mẫu giữ trong 60 mẫu audit (vùng ≥98% sạch)", fontsize=8.5)

    for i in range(len(iou_grid)):
        for j in range(len(score_grid)):
            if prec_mat[i, j] + 1e-12 >= TARGET_PRECISION:
                ax1.text(
                    j, i, f"{int(kept_mat[i, j])}",
                    ha="center", va="center", fontsize=6.8,
                    color="white" if kept_mat[i, j] >= np.nanmax(masked_kept) - 2 else "#111827",
                )
            else:
                ax1.text(j, i, "×", ha="center", va="center", fontsize=7.5, color="#991b1b")

    fixed_i = iou_grid.index(FIXED_MIN_IOU)
    fixed_j = score_grid.index(FIXED_MIN_SCORE)
    best = my_grid["best"]
    best_i = iou_grid.index(best["min_iou"])
    best_j = score_grid.index(best["min_score"])

    ax1.scatter(
        [fixed_j], [fixed_i], marker="s", s=130, facecolors="none",
        edgecolors="#d97706", linewidths=2.2,
        label=f"Cố định ({FIXED_MIN_IOU:.2f}, {FIXED_MIN_SCORE:.2f}) → {int(kept_mat[fixed_i, fixed_j])}/60",
    )
    ax1.scatter(
        [best_j], [best_i], marker="*", s=210, color="#dc2626",
        edgecolors="white", linewidths=0.9,
        label=f"Tối ưu ({best['min_iou']:.2f}, {best['min_score']:.2f}) → {best['kept_in_audit']}/60",
    )

    ax1.set_xticks(np.arange(len(score_grid)))
    ax1.set_xticklabels([f"{v:.2f}" for v in score_grid], rotation=45, fontsize=7.5)
    ax1.set_yticks(np.arange(len(iou_grid)))
    ax1.set_yticklabels([f"{v:.2f}" for v in iou_grid], fontsize=7.5)
    ax1.set_xlabel("Ngưỡng điểm verifier (min_score)")
    ax1.set_ylabel("Ngưỡng chồng lấp hộp (min_iou)")
    ax1.set_title(f"ST1 · Lưới Label Trust trên 60 mẫu kiểm tay ({my_summary['mshv']})\n(ô hồng × : precision < 98%)", fontsize=9.8)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # Khung phải: So sánh đường cong Recall & F1 đêm mưa qua ALPHAS ở CP5
    b_sweep = my_summary["fixed_baseline"]["cp5_sweep"]
    t_sweep = my_summary["tuned_st1"]["cp5_sweep"]
    alphas_pct = [r["alpha"] * 100 for r in b_sweep]

    b_nr = [r["night_rain_recall"] * 100 for r in b_sweep]
    t_nr = [r["night_rain_recall"] * 100 for r in t_sweep]
    b_f1 = [r["night_rain_f1"] * 100 for r in b_sweep]
    t_f1 = [r["night_rain_f1"] * 100 for r in t_sweep]

    b_gen = my_summary["fixed_baseline"]["curated_gen_samples"]
    t_gen = my_summary["tuned_st1"]["curated_gen_samples"]

    ax2.plot(
        alphas_pct, b_nr, "s--", color="#64748b", lw=1.8,
        label=f"Recall NR · Cố định (0.60, 0.55) [gen={b_gen}]",
    )
    ax2.plot(
        alphas_pct, t_nr, "o-", color="#1f5aa6", lw=2.2,
        label=f"Recall NR · Tối ưu ({best['min_iou']:.2f}, {best['min_score']:.2f}) [gen={t_gen}]",
    )
    ax2.plot(
        alphas_pct, b_f1, "^:", color="#d97706", lw=1.5, alpha=0.85,
        label="F1 NR · Cố định (0.60, 0.55)",
    )
    ax2.plot(
        alphas_pct, t_f1, "d-.", color="#0f766e", lw=1.8, alpha=0.9,
        label=f"F1 NR · Tối ưu ({best['min_iou']:.2f}, {best['min_score']:.2f})",
    )

    sel_a = my_summary["tuned_st1"]["cp5_at_selected_alpha_th050"]["selected_alpha"] * 100
    ax2.axvline(sel_a, color="#111827", ls=":", lw=1.4, label=f"α* được chọn = {sel_a:.0f}%")

    notes = []
    for ds_key, ds_sum in all_summaries.items():
        b0 = ds_sum["fixed_baseline"]["cp5_at_selected_alpha_th050"]
        t0 = ds_sum["tuned_st1"]["cp5_at_selected_alpha_th050"]
        g_gain = ds_sum["delta_tuned_minus_fixed"]["curated_gen_cp3_gain"]
        nr_d = (t0["night_rain_recall"] - b0["night_rain_recall"]) * 100
        notes.append(f"{ds_key}: gen {g_gain:+d}, NR@α* {b0['night_rain_recall']*100:.1f}%→{t0['night_rain_recall']*100:.1f}% ({nr_d:+.2f} đ%)")
    ax2.text(
        0.03, 0.05, "\n".join(notes),
        transform=ax2.transAxes, fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.94},
    )

    ax2.set_xlabel("Tỷ lệ dữ liệu tổng hợp sạch α (%)")
    ax2.set_ylabel("Hiệu năng lát cắt đêm mưa trên tập val thật (%)")
    ax2.set_title("ST1 · Tác động của hiệu chỉnh ngưỡng lên đường cong CP5", fontsize=9.8)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def print_vietnamese_report(all_summaries: dict[str, dict]) -> None:
    """In bảng tổng hợp Markdown tiếng Việt rõ ràng ra stdout."""
    print("## ST1 · Hiệu chỉnh ngưỡng Label Trust từ tập kiểm tay 60 mẫu (`clean_precision_kept >= 0.98`)\n")
    print(
        "| Bộ dữ liệu | Cấu hình `(min_iou, min_score)` | Audit giữ (`/60`) | Precision audit | "
        "CP2 giữ (`/640`) | CP3 gen sạch | `α*` | NR Recall (`th=0.50`) | NR F1 (`th=0.50`) | "
        "Day F1 (`th=0.50`) | NR Recall (`th*` hiệu chuẩn) | NR F1 (`th*`) |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for ds_name, s in all_summaries.items():
        for tag, block in (("Cố định", s["fixed_baseline"]), ("Tối ưu ST1", s["tuned_st1"])):
            th = block["thresholds"]
            aq = block["cp2_audit_quality"]
            rep = block["cp2_filter_report"]
            c05 = block["cp5_at_selected_alpha_th050"]
            ccal = block["cp5_calibrated"]
            print(
                f"| `{ds_name}` | {tag} `({th['min_iou']:.2f}, {th['min_score']:.2f})` | "
                f"{aq['kept_in_audit']} | {aq['clean_precision_kept']*100:.2f}% | "
                f"{rep['kept']} | {block['curated_gen_samples']} | "
                f"{c05['selected_alpha']*100:.0f}% | {c05['night_rain_recall']*100:.2f}% | "
                f"{c05['night_rain_f1']*100:.2f}% | {c05['day_clear_f1']*100:.2f}% | "
                f"{ccal['night_rain_recall']*100:.2f}% (`th*={ccal['threshold']:.2f}`) | "
                f"{ccal['night_rain_f1']*100:.2f}% |"
            )

    my_s = all_summaries["my_data"]
    best = my_s["grid_search"]["selected_cell"]
    print(f"\n### Chi tiết theo tỷ lệ trộn `α` trên `data/my_data` (MSHV `{my_s['mshv']}`)")
    print(
        f"- Điểm tối ưu trên lưới `{len(IOU_GRID)}x{len(SCORE_GRID)} = {my_s['grid_search']['num_grid_points']}` mốc "
        f"(`{my_s['grid_search']['num_feasible_points']}` mốc đạt `precision >= 98%`): "
        f"`(min_iou*={best['min_iou']:.2f}, min_score*={best['min_score']:.2f})`.\n"
    )
    print(
        "| `α` | NR Recall cố định | NR Recall tối ưu | `Δ` NR Recall | "
        "NR F1 cố định | NR F1 tối ưu | `Δ` NR F1 | Day F1 cố định | Day F1 tối ưu |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in my_s["per_alpha_comparison"]:
        print(
            f"| {row['alpha']*100:4.0f}% | {row['fixed_nr_recall']*100:6.2f}% | "
            f"{row['tuned_nr_recall']*100:6.2f}% | {row['delta_nr_recall']*100:+6.2f} đ% | "
            f"{row['fixed_nr_f1']*100:6.2f}% | {row['tuned_nr_f1']*100:6.2f}% | "
            f"{row['delta_nr_f1']*100:+6.2f} đ% | {row['fixed_dc_f1']*100:6.2f}% | "
            f"{row['tuned_dc_f1']*100:6.2f}% |"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ST1: Hiệu chỉnh ngưỡng Label Trust từ tập kiểm tay 60 mẫu")
    ap.add_argument("--data", default=str(LAB / "data" / "my_data"), help="Đường dẫn gói dữ liệu chính")
    ap.add_argument("--out-json", default=str(STRETCH_DIR / "st1_results.json"))
    ap.add_argument("--out-fig", default=str(STRETCH_DIR / "fig_st1_grid.png"))
    args = ap.parse_args(argv)

    datasets: list[tuple[str, Path]] = [("my_data", Path(args.data))]
    for fix_name in ("P1", "P2"):
        p = LAB / "tests" / "fixtures" / fix_name
        if (p / "meta.json").is_file():
            datasets.append((fix_name, p))

    all_summaries: dict[str, dict] = {}
    my_grid_cache: dict | None = None

    for ds_name, ds_path in datasets:
        summary, grid_info = evaluate_dataset_st1(ds_name, ds_path)
        all_summaries[ds_name] = summary
        if ds_name == "my_data":
            my_grid_cache = grid_info

    assert my_grid_cache is not None
    out_json = Path(args.out_json)
    out_fig = Path(args.out_fig)

    plot_st1_grid(all_summaries["my_data"], my_grid_cache, all_summaries, out_fig)

    payload = {
        "task": "ST1_tune_label_trust",
        "tie_break_rule": (
            "clean_precision_kept >= 0.98 -> max kept_in_audit -> max clean_precision_kept "
            "-> max full_pool_kept -> max (min_iou + min_score, min_iou, min_score) for conservative safety margin"
        ),
        "primary_mshv": all_summaries["my_data"]["mshv"],
        "datasets": all_summaries,
        "primary_grid_kept_in_audit": my_grid_cache["kept_audit_matrix"],
        "primary_grid_clean_precision": my_grid_cache["precision_matrix"],
        "iou_grid": IOU_GRID,
        "score_grid": SCORE_GRID,
    }
    write_json(out_json, payload)
    print_vietnamese_report(all_summaries)
    print(f"\nĐã ghi kết quả ST1 tại: {out_json.relative_to(LAB)} và {out_fig.relative_to(LAB)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
