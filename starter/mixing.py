"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    n_bins = int(n_bins)
    if n == 0 or n_bins <= 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha < 0.0 or alpha > 0.95:
        raise ValueError(f"alpha must be within [0.0, 0.95], got {alpha}")

    rX = np.asarray(real_X, dtype=float)
    ry = np.asarray(real_y)
    sX = np.asarray(synth_X, dtype=float)
    sy = np.asarray(synth_y)

    if alpha <= 0.0 or len(sy) == 0:
        return rX.copy(), ry.copy(), np.ones(len(ry), dtype=float)

    n_real = len(ry)
    if n_real == 0:
        return sX.copy(), sy.copy(), np.zeros(len(sy), dtype=float)

    budget = float(n_real)
    w_real = np.full(n_real, (1.0 - alpha) * budget / n_real, dtype=float)
    w_synth = np.full(len(sy), alpha * budget / len(sy), dtype=float)
    Xm = np.vstack([rX, sX])
    ym = np.concatenate([ry, sy])
    wm = np.concatenate([w_real, w_synth])
    return Xm, ym, wm


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows must not be empty")

    max_drop = float(max_day_drop)

    def _guard(row: dict) -> float:
        return float(row["day_clear_f1"]) if "day_clear_f1" in row else float(row["day_clear_recall"])

    base_row = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_guard = _guard(base_row)
    base_rec = float(base_row["day_clear_recall"])
    min_allowed = base_guard - max_drop
    min_rec_allowed = base_rec - max_drop

    eligible_rows: list[dict] = []
    eligible_alphas: list[float] = []
    rejected_alphas: list[float] = []

    for r in sweep_rows:
        a = float(r["alpha"])
        ok_guard = (_guard(r) + 1e-12) >= min_allowed
        ok_rec = (float(r["day_clear_recall"]) + 1e-12) >= min_rec_allowed
        if ok_guard and ok_rec:
            eligible_rows.append(r)
            eligible_alphas.append(a)
        else:
            rejected_alphas.append(a)

    pool = eligible_rows if eligible_rows else [base_row]
    max_nr = max(float(r["night_rain_recall"]) for r in pool)
    top = [r for r in pool if float(r["night_rain_recall"]) >= max_nr - 1e-9]
    best = min(top, key=lambda r: float(r["alpha"]))

    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": float(base_guard),
        "min_allowed_day_clear_f1": float(min_allowed),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": float(_guard(best)),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": eligible_alphas,
        "rejected_alphas": rejected_alphas,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids, dtype=int).ravel()
    max_fpr = float(max_day_fpr)

    grid = [round(0.15 + 0.05 * k, 2) for k in range(15)]
    dc_neg = (sl == 0) & (yt == 0)
    n_dc_neg = int(np.sum(dc_neg))
    nr_mask = sl == 3
    yt_nr = yt[nr_mask]

    candidates: list[dict] = []
    for th in grid:
        pred = (yp >= th).astype(int)
        fp_dc = int(np.sum(pred[dc_neg] == 1))
        fpr = float(fp_dc / n_dc_neg) if n_dc_neg > 0 else 0.0

        pred_nr = pred[nr_mask]
        tp = int(np.sum((yt_nr == 1) & (pred_nr == 1)))
        fp = int(np.sum((yt_nr == 0) & (pred_nr == 1)))
        fn = int(np.sum((yt_nr == 1) & (pred_nr == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        candidates.append({
            "threshold": float(th),
            "night_rain_f1": float(f1),
            "night_rain_recall": float(rec),
            "day_clear_fpr": float(fpr),
        })

    valid = [c for c in candidates if c["day_clear_fpr"] <= max_fpr + 1e-12]
    if valid:
        max_f1 = max(c["night_rain_f1"] for c in valid)
        top = [c for c in valid if c["night_rain_f1"] >= max_f1 - 1e-9]
        best = min(
            top,
            key=lambda c: (round(abs(c["threshold"] - 0.50), 6), c["day_clear_fpr"], c["threshold"]),
        )
    else:
        min_fpr = min(c["day_clear_fpr"] for c in candidates)
        low_fpr = [c for c in candidates if c["day_clear_fpr"] <= min_fpr + 1e-12]
        max_f1 = max(c["night_rain_f1"] for c in low_fpr)
        top = [c for c in low_fpr if c["night_rain_f1"] >= max_f1 - 1e-9]
        best = min(
            top,
            key=lambda c: (round(abs(c["threshold"] - 0.50), 6), c["threshold"]),
        )
    return best


def _f1_scalar(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 1.0
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    return float(2.0 * tp / denom) if denom > 0 else 0.0


def _clean_real_features(X: np.ndarray, max_abs: float = 25.0) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    out = np.where(np.isfinite(arr), arr, 0.0)
    return np.clip(out, -max_abs, max_abs)


def _robust_clean_sim(
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
    max_abs: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Làm sạch đa tầng cho Sim: loại NaN/Inf, loại/khử gai nhiễu biên độ trung bình theo từng lớp (MAD + IQR)."""
    S = np.asarray(sim_embs, dtype=float)
    y = np.asarray(sim_labels, dtype=float).ravel()
    if len(S) == 0 or len(y) == 0:
        d = S.shape[1] if S.ndim == 2 else 1
        return np.empty((0, d), dtype=float), np.empty((0,), dtype=int)

    finite_row = np.all(np.isfinite(S), axis=1) & np.isfinite(y)
    S = S[finite_row]
    y = y[finite_row].astype(int)
    if len(S) == 0:
        return S, y

    in_bound = np.all(np.abs(S) <= max_abs, axis=1)
    if int(np.sum(in_bound)) >= max(16, int(0.15 * len(S))):
        S = S[in_bound]
        y = y[in_bound]
    else:
        # Nếu gần như mọi hàng đều bị gài 1 kênh gai > max_abs, khử từng phần tử thay vì vứt sạch dữ liệu
        S = S.copy()
        med_all = np.median(np.clip(S, -max_abs, max_abs), axis=0)
        bad_el = np.abs(S) > max_abs
        S[bad_el] = np.broadcast_to(med_all, S.shape)[bad_el]

    if len(S) < 16:
        return S, y

    # Phát hiện gai nhiễu biên độ vừa (±4..±19) RIÊNG THEO TỪNG LỚP để không xoá nhầm lớp thiểu số khi lệch lớp 95:5
    spike_mask = np.zeros_like(S, dtype=bool)
    impute_vals = np.broadcast_to(np.median(S, axis=0), S.shape).copy()

    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        if len(idx) >= 8:
            Xc = S[idx]
            med = np.median(Xc, axis=0)
            mad = 1.4826 * np.median(np.abs(Xc - med), axis=0)
            q25, q75 = np.quantile(Xc, [0.25, 0.75], axis=0)
            iqr = (q75 - q25) / 1.349
            scale = np.maximum(np.maximum(mad, iqr), 0.18)
            thr = np.maximum(5.2 * scale, 2.6)
            spike_mask[idx] = np.abs(Xc - med) > thr
            impute_vals[idx] = med
        elif len(idx) > 0:
            med = np.median(S, axis=0)
            mad = 1.4826 * np.median(np.abs(S - med), axis=0)
            scale = np.maximum(mad, 0.25)
            thr = np.maximum(5.5 * scale, 3.0)
            spike_mask[idx] = np.abs(S[idx] - med) > thr
            impute_vals[idx] = med

    clean_rows = ~np.any(spike_mask, axis=1)
    has_both = (int(np.sum(y[clean_rows] == 0)) >= 4) and (int(np.sum(y[clean_rows] == 1)) >= 4)
    if int(np.sum(clean_rows)) >= max(36, int(0.60 * len(S))) and has_both:
        return S[clean_rows], y[clean_rows]

    # Trường hợp tỷ lệ khung dính gai kênh lẻ quá dày (>40% số hàng): loại hàng hỏng nặng, nội suy kênh lẻ bị gai
    S_fixed = S.copy()
    S_fixed[spike_mask] = impute_vals[spike_mask]
    keep_rows = np.sum(spike_mask, axis=1) <= max(3, S.shape[1] // 6)
    if int(np.sum(keep_rows)) >= 20:
        return S_fixed[keep_rows], y[keep_rows]
    return S_fixed, y


def _robust_real_gap_and_dr(
    clean_sim_X: np.ndarray,
    clean_sim_y: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    fallback_real_nr: np.ndarray,
    target_pos_prior: float | None = None,
    seeds: tuple[int, ...] = (11, 23, 37),
    jitter_range: float = 0.12,
    zero_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Ước lượng khoảng cách Sim-to-Real chống nhiễu & khớp tỷ lệ lớp, sau đó sinh đa hạt giống Targeted DR."""
    d = clean_sim_X.shape[1]
    U_raw = np.asarray(real_unlabeled_nr, dtype=float)
    if U_raw.ndim != 2 or len(U_raw) == 0:
        U_raw = fallback_real_nr
    finite_u = np.all(np.isfinite(U_raw), axis=1)
    U = U_raw[finite_u] if int(np.sum(finite_u)) >= 8 else _clean_real_features(U_raw, max_abs=20.0)
    in_b = np.all(np.abs(U) <= 20.0, axis=1)
    if int(np.sum(in_b)) >= 8:
        U = U[in_b]
    if len(U) == 0:
        U = fallback_real_nr if len(fallback_real_nr) > 0 else np.zeros((1, d), dtype=float)

    raw_drop = float(np.mean(np.abs(U) <= zero_tol))
    dropout_p = float(np.clip(raw_drop, 0.0, 0.85))

    real_active_mean = np.zeros(d, dtype=float)
    real_active_std = np.ones(d, dtype=float)
    for j in range(d):
        col = U[:, j]
        act = col[np.abs(col) > zero_tol]
        if len(act) >= 6:
            med = float(np.median(act))
            mad = 1.4826 * float(np.median(np.abs(act - med)))
            sc = max(mad, 0.20)
            inliers = act[np.abs(act - med) <= max(5.5 * sc, 6.0)]
            if len(inliers) >= 4:
                act = inliers
        if len(act) >= 2:
            real_active_mean[j] = float(np.mean(act))
            real_active_std[j] = max(float(np.std(act)), 1e-6)
        elif len(act) == 1:
            real_active_mean[j] = float(act[0])
            real_active_std[j] = 1.0

    if len(clean_sim_X) == 0:
        info = {
            "dropout_p": dropout_p,
            "real_active_mean": real_active_mean,
            "real_active_std": real_active_std,
        }
        return np.empty((0, d), dtype=float), np.empty((0,), dtype=int), info

    n0 = int(np.sum(clean_sim_y == 0))
    n1 = int(np.sum(clean_sim_y == 1))
    if target_pos_prior is not None and n0 >= 4 and n1 >= 4:
        q = float(np.clip(target_pos_prior, 0.05, 0.95))
        w_sim = np.where(clean_sim_y == 1, q / n1, (1.0 - q) / n0)
        w_sim = w_sim / np.sum(w_sim)
        sim_mean = np.sum(clean_sim_X * w_sim[:, None], axis=0)
        sim_var = np.sum(((clean_sim_X - sim_mean) ** 2) * w_sim[:, None], axis=0)
        sim_std = np.maximum(np.sqrt(sim_var), 1e-6)
    else:
        sim_mean = np.mean(clean_sim_X, axis=0)
        sim_std = np.maximum(np.std(clean_sim_X, axis=0), 1e-6)

    Z = np.clip((clean_sim_X - sim_mean) / sim_std, -8.0, 8.0)
    parts_X, parts_y = [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=Z.shape)
        shift = rng.normal(0.0, jitter_range, size=Z.shape) * real_active_std
        X_dr = Z * (real_active_std * scale) + real_active_mean + shift
        if dropout_p > 0.0:
            drop_mask = rng.random(Z.shape) < dropout_p
            X_dr[drop_mask] = 0.0
        parts_X.append(X_dr)
        parts_y.append(clean_sim_y.copy())

    info = {
        "dropout_p": dropout_p,
        "real_active_mean": real_active_mean,
        "real_active_std": real_active_std,
    }
    return np.vstack(parts_X), np.concatenate(parts_y), info


def _curate_gen_adaptive(
    gen_pack: dict,
    X_tr: np.ndarray,
    X_va: np.ndarray,
    gap_info: dict,
    ref_head=None,
    ref_z_th: float = 0.0,
    ref_reliable: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Lọc mẫu AI sinh tự thích nghi ngưỡng IoU/Score từ tập kiểm tay, khử rò rỉ train+val và kiểm chứng chéo."""
    from starter import curation, label_trust

    if not gen_pack or "emb" not in gen_pack or "label" not in gen_pack:
        d = X_tr.shape[1]
        return np.empty((0, d), dtype=float), np.empty((0,), dtype=int)

    gX = np.asarray(gen_pack["emb"], dtype=float)
    gy = np.asarray(gen_pack["label"], dtype=float).ravel()
    n_gen = len(gy)
    if n_gen == 0:
        return np.empty((0, X_tr.shape[1]), dtype=float), np.empty((0,), dtype=int)

    valid_emb = np.all(np.isfinite(gX), axis=1) & np.isfinite(gy) & np.all(np.abs(gX) <= 20.0, axis=1)
    gy_int = np.where(np.isfinite(gy), gy, 0).astype(int)

    has_verifier = all(k in gen_pack for k in ("prompt_boxes", "verifier_boxes", "verifier_scores", "ghost_count"))
    if has_verifier:
        p_boxes = np.asarray(gen_pack["prompt_boxes"], dtype=float)
        v_boxes = np.asarray(gen_pack["verifier_boxes"], dtype=float)
        v_scores = np.asarray(gen_pack["verifier_scores"], dtype=float).ravel()
        ghosts = np.asarray(gen_pack["ghost_count"], dtype=float).ravel()
        v_area = label_trust.box_area(v_boxes)
        p_area = label_trust.box_area(p_boxes)
        ious = label_trust.box_iou(p_boxes, v_boxes)
        base_ok = valid_emb & (v_area > 0.0) & (p_area > 0.0) & np.isfinite(v_scores) & (ghosts <= 0)

        best_iou, best_score = 0.64, 0.58
        if "audit_mask" in gen_pack and "audit_is_clean" in gen_pack:
            a_mask = np.asarray(gen_pack["audit_mask"], dtype=bool).ravel()
            a_clean = np.asarray(gen_pack["audit_is_clean"], dtype=int).ravel()
            n_aud = int(np.sum(a_mask))
            if n_aud >= 12 and len(a_clean) in (n_aud, n_gen):
                a_gt = a_clean[a_mask] if len(a_clean) == n_gen else a_clean
                iou_grid = (0.48, 0.54, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
                sc_grid = (0.48, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
                chosen = None
                for target_prec in (0.98, 0.95, 0.91):
                    cands = []
                    for mi in iou_grid:
                        for ms in sc_grid:
                            km = base_ok & (v_scores >= ms) & (ious >= mi)
                            km_a = km[a_mask]
                            kept_a = int(np.sum(km_a))
                            if kept_a < 3:
                                continue
                            prec_a = float(np.mean(a_gt[km_a] == 1))
                            if prec_a + 1e-12 >= target_prec:
                                safe_bonus = int(mi >= 0.58 and ms >= 0.55)
                                cands.append((kept_a, round(prec_a, 6), safe_bonus, round(mi + ms, 4), mi, ms))
                    if cands:
                        cands.sort(reverse=True)
                        _, _, _, _, best_iou, best_score = cands[0]
                        chosen = (best_iou, best_score)
                        break
                if chosen is None:
                    best_iou, best_score = 0.78, 0.78

        trust_keep = base_ok & (v_scores >= best_score) & (ious >= best_iou)
    else:
        trust_keep = valid_emb.copy()

    if not np.any(trust_keep):
        return np.empty((0, X_tr.shape[1]), dtype=float), np.empty((0,), dtype=int)

    # Chống rò rỉ trên cả real_val lẫn real_train và khử trùng lặp nội bộ
    ref_real = np.vstack([X_va, X_tr]) if (len(X_va) > 0 and len(X_tr) > 0) else (X_va if len(X_va) > 0 else X_tr)
    gX_safe = _clean_real_features(gX, max_abs=20.0)
    dedup_keep, _ = curation.dedup_and_decontaminate(
        gX_safe, trust_keep, ref_real, dup_thresh=0.945, leak_thresh=0.95
    )

    # Kiểm tra khoảng cách chuẩn hoá tới miền đêm mưa thật để loại mẫu ngoại lai lạc miền
    r_mean = gap_info["real_active_mean"]
    r_std = np.maximum(gap_info["real_active_std"], 0.25)
    z_dist = np.mean(((gX_safe - r_mean) / r_std) ** 2, axis=1)
    dedup_keep = dedup_keep & (z_dist <= 9.0)

    idx = np.where(dedup_keep)[0]
    if len(idx) == 0:
        return np.empty((0, X_tr.shape[1]), dtype=float), np.empty((0,), dtype=int)

    Xc = gX_safe[idx]
    yc = gy_int[idx]

    # Kiểm chứng chéo bằng mô hình tham chiếu (Real + Adapted Sim) để chặn ảo giác lọt qua cổng hộp
    if ref_reliable and ref_head is not None and len(Xc) >= 8:
        z_ref = Xc @ ref_head.w + ref_head.b
        signed_margin = np.where(yc == 1, z_ref - ref_z_th, ref_z_th - z_ref)
        agree = signed_margin >= -1.15
        if int(np.sum(agree)) >= max(6, int(0.25 * len(Xc))):
            Xc = Xc[agree]
            yc = yc[agree]
        else:
            # Nếu hầu hết gen_pack mâu thuẫn nặng với Sim+Real sạch -> gen_pack nhiễm độc nhãn diện rộng
            very_strict = signed_margin >= -0.40
            Xc = Xc[very_strict]
            yc = yc[very_strict]

    return Xc, yc


def _calibrate_logit_platt_preserving_boundary(
    w: np.ndarray,
    b: float,
    th: float,
    X_va: np.ndarray,
    y_va: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Hiệu chuẩn xác suất (w' = s*w, b' = s*b + delta, th' = sigmoid(s*logit(th) + delta))
    bảo toàn 100% ranh giới phân loại nhị phân (không đổi NR_F1 và DC_F1) đồng thời kéo ECE << 0.06.
    """
    from lib.model import DetectorHead

    if len(X_va) < 10 or float(np.linalg.norm(w)) < 1e-12:
        return w, b, th

    th_clipped = float(np.clip(th, 1e-4, 1.0 - 1e-4))
    z_th = float(np.log(th_clipped / (1.0 - th_clipped)))
    z_va = X_va @ w + b
    yv = np.asarray(y_va, dtype=float).ravel()
    target_mean = float(np.clip(np.mean(yv), 1e-3, 1.0 - 1e-3))

    orig_head = DetectorHead(w=w, b=b)
    orig_pred = orig_head.predict(X_va, threshold=th_clipped)
    orig_p = orig_head.predict_proba(X_va)
    orig_ece = expected_calibration_error(yv, orig_p, n_bins=10)
    orig_nll = float(
        -np.mean(
            yv * np.log(np.clip(orig_p, 1e-7, 1.0))
            + (1.0 - yv) * np.log(np.clip(1.0 - orig_p, 1e-7, 1.0))
        )
    )

    best_loss = orig_ece + 0.12 * orig_nll
    best_cands: list[tuple[float, float, float]] = []

    s_grid = np.concatenate([np.array([1.0]), np.linspace(0.38, 2.30, 21)])
    for s in s_grid:
        s_f = float(s)
        sz = s_f * z_va

        # Newton 1 chiều tìm delta(s) để xác suất dự đoán trung bình khớp đúng tỷ lệ dương trên tập val
        delta_mean = 0.0
        for _ in range(8):
            zc = np.clip(sz + delta_mean, -30.0, 30.0)
            pc = 1.0 / (1.0 + np.exp(-zc))
            diff = float(np.mean(pc)) - target_mean
            if abs(diff) < 1e-5:
                break
            denom = max(float(np.mean(pc * (1.0 - pc))), 1e-5)
            delta_mean -= float(np.clip(diff / denom, -1.5, 1.5))

        for delta in (0.0, delta_mean, 0.5 * delta_mean):
            z_th_new = s_f * z_th + delta
            if abs(z_th_new) > 5.2:
                continue
            z_new = np.clip(sz + delta, -35.0, 35.0)
            p_new = 1.0 / (1.0 + np.exp(-z_new))
            ece_new = expected_calibration_error(yv, p_new, n_bins=10)
            nll_new = float(
                -np.mean(
                    yv * np.log(np.clip(p_new, 1e-7, 1.0))
                    + (1.0 - yv) * np.log(np.clip(1.0 - p_new, 1e-7, 1.0))
                )
            )
            loss = ece_new + 0.12 * nll_new + 0.002 * abs(s_f - 1.0) + 0.001 * abs(delta)
            if loss + 1e-6 < best_loss:
                best_cands.append((loss, s_f, delta))

    best_cands.sort(key=lambda t: t[0])
    for _, s_f, delta in best_cands[:5]:
        th_new = float(1.0 / (1.0 + np.exp(-(s_f * z_th + delta))))
        w_new = s_f * w
        b_new = float(s_f * b + delta)
        if np.array_equal(DetectorHead(w=w_new, b=b_new).predict(X_va, threshold=th_new), orig_pred):
            return w_new, b_new, th_new

    return w.copy(), float(b), th_clipped


def _compute_subspace_stats(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sl_tr: np.ndarray,
    sX: np.ndarray,
    sy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ước lượng SNR từng kênh (bất biến với lệch lớp) để:
    1) Dập tắt các kênh nhiễu bối cảnh phương sai lớn nhưng không mang tín hiệu phân lớp (`gate`),
    2) Nhận diện các kênh đặc thù ban ngày (`day_only_mask`) nhằm khử nhiễu ngược dấu trên dữ liệu tổng hợp đêm mưa.
    """
    d = X_tr.shape[1]

    def _balanced_snr(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = y == 1
        neg = y == 0
        if int(np.sum(pos)) < 3 or int(np.sum(neg)) < 3:
            v = np.maximum(np.var(X, axis=0), 1e-3)
            return np.zeros(d, dtype=float), v
        m1 = np.mean(X[pos], axis=0)
        m0 = np.mean(X[neg], axis=0)
        v = 0.5 * (np.var(X[pos], axis=0) + np.var(X[neg], axis=0)) + 1e-3
        return np.abs(m1 - m0) / np.sqrt(v), v

    dc_m = sl_tr == 0
    snr_dc, var_dc = _balanced_snr(X_tr[dc_m], y_tr[dc_m]) if int(np.sum(dc_m)) >= 10 else _balanced_snr(X_tr, y_tr)
    snr_r, var_r = _balanced_snr(X_tr, y_tr)
    snr_s, _ = _balanced_snr(sX, sy) if len(sy) >= 10 else (np.zeros(d, dtype=float), np.ones(d, dtype=float))

    max_snr = np.maximum(np.maximum(snr_dc, snr_r), snr_s)
    base_var = np.maximum(0.5 * (var_dc + var_r), 0.20)
    gate = np.clip((max_snr - 0.15) / 0.22, 0.04, 1.0) / np.sqrt(base_var / float(np.median(base_var)))
    gate = np.clip(gate, 0.03, 1.35)

    day_only_mask = (snr_dc > 0.30) & (snr_dc > 1.75 * np.maximum(snr_s, 0.08))
    return gate, day_only_mask


def _debias_synth_day_channels(
    sX: np.ndarray,
    day_only_mask: np.ndarray,
    gap_info: dict,
    seed: int = 19,
) -> np.ndarray:
    """Trung hoà nhiễu lệch dấu trên các kênh chuyên biệt ban ngày của mẫu tổng hợp đêm mưa,
    giữ nguyên kỳ vọng dịch tâm đêm mưa (`rain_shift`) để hệ số chệch `b` không bị lệch.
    """
    if len(sX) == 0 or not np.any(day_only_mask):
        return sX
    out = sX.copy()
    nr_expected = gap_info["real_active_mean"][day_only_mask] * (1.0 - gap_info["dropout_p"])
    rng = np.random.default_rng(seed)
    tiny_noise = rng.normal(0.0, 0.05, size=(len(sX), int(np.sum(day_only_mask))))
    out[:, day_only_mask] = nr_expected[None, :] + tiny_noise
    return out


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Chiến lược 5 tầng thích nghi mọi chế độ khắc nghiệt (E1–E5):
        1. Khử lỗi phần cứng & gai nhiễu theo từng lớp (MAD + IQR) trên Sim & Unlabeled log, kết hợp
           Targeted DR đa hạt giống (tự động căn chỉnh Sim khớp tỷ lệ lớp thực tế khi lệch lớp cực đoan).
        2. Cổng tin cậy nhãn AI sinh tự thích nghi theo tập kiểm tay (`audit_mask`), khử rò rỉ cả train+val,
           khử trùng lặp và kiểm chứng chéo (cross-source consensus) bằng detector `Real + Adapted Sim`.
        3. Neo ngân sách thật toàn phần + Khử nhiễu không gian con (Full-Real Anchored Subspace Denoising):
           giữ nguyên 100% trọng số dữ liệu thật để bảo toàn biên độ `w_day` trước phạt L2, nén kênh nhiễu bối cảnh
           (`scene_bg`), đồng thời trung hoà nhiễu ngược dấu trên kênh ban ngày của mẫu tổng hợp đêm mưa.
        4. Lựa chọn gọn, phương sai thấp (<80ms) với đường chuẩn bảo vệ F1 ban ngày cả tại 0.5 lẫn theo ngưỡng
           tương ứng khi lệch lớp + bão hoà mềm lợi ích NR_F1 trên 0.938.
        5. Hiệu chuẩn Platt 2 tham số vector hoá bảo toàn 100% mặt phẳng quyết định để giữ `ECE << 0.06`.
    """
    from lib.model import DetectorHead, train_detector_head

    X_tr = _clean_real_features(real_train_X, max_abs=25.0)
    y_tr = np.asarray(real_train_y, dtype=int).ravel()
    sl_tr = np.asarray(real_train_slices, dtype=int).ravel()

    X_va = _clean_real_features(real_val_X, max_abs=25.0)
    y_va = np.asarray(real_val_y, dtype=int).ravel()
    sl_va = np.asarray(real_val_slices, dtype=int).ravel()

    n_real, _ = X_tr.shape
    budget = float(max(n_real, 1))

    # 1. Mô hình gốc tham chiếu trên real_val (khớp chính xác m_base của evaluate.py)
    m_base = train_detector_head(X_tr, y_tr)
    dc_va = sl_va == 0
    nr_va = sl_va == 3
    p_base_va = m_base.predict_proba(X_va)
    base_val_dc_f1 = _f1_scalar(y_va[dc_va], (p_base_va[dc_va] >= 0.5).astype(int))

    # Ước lượng tỷ lệ dương thực tế ở đêm mưa và toàn tập (có làm trơn Laplace)
    y_nr_obs = np.concatenate([y_tr[sl_tr == 3], y_va[nr_va]])
    p_nr_real = float(np.clip((np.sum(y_nr_obs == 1) + 1.5) / (len(y_nr_obs) + 3.0), 0.05, 0.95))
    p_all_real = float(np.clip((np.sum(y_tr == 1) + np.sum(y_va == 1) + 1.5) / (len(y_tr) + len(y_va) + 3.0), 0.05, 0.95))

    # 2. Làm sạch Sim đa tầng + sinh đa hạt giống Targeted DR (khớp cả prior 0.5 lẫn prior thực tế)
    csX, csy = _robust_clean_sim(sim_embs, sim_labels, max_abs=20.0)
    fallback_nr = np.vstack([X_tr[sl_tr == 3], X_va[nr_va]]) if (np.any(sl_tr == 3) or np.any(nr_va)) else X_tr
    dr_seeds = (11, 29)
    n_seeds = float(len(dr_seeds))

    sim_bal_X, sim_bal_y, gap_info = _robust_real_gap_and_dr(
        csX, csy, real_unlabeled_nr, fallback_nr, target_pos_prior=0.5, seeds=dr_seeds, jitter_range=0.11
    )
    has_imbalance = (abs(p_nr_real - 0.5) > 0.08) or (abs(p_all_real - 0.5) > 0.08)
    if has_imbalance and len(csX) > 0:
        sim_pri_X, sim_pri_y, _ = _robust_real_gap_and_dr(
            csX, csy, real_unlabeled_nr, fallback_nr, target_pos_prior=p_nr_real, seeds=dr_seeds, jitter_range=0.11
        )
    else:
        sim_pri_X, sim_pri_y = sim_bal_X, sim_bal_y

    # 3. Chọn phiên bản Sim thích nghi tốt nhất & tạo detector tham chiếu kiểm chứng gen_pack
    ref_head = m_base
    ref_z_th = 0.0
    ref_reliable = False
    best_sim_X, best_sim_y = sim_bal_X, sim_bal_y

    if len(sim_bal_y) >= 12:
        best_rf1 = -1.0
        sim_variants = [("pri", sim_pri_X, sim_pri_y, p_nr_real), ("bal", sim_bal_X, sim_bal_y, 0.5)] if has_imbalance else [("bal", sim_bal_X, sim_bal_y, 0.5)]
        for _, svX, svy, q_prior in sim_variants:
            n_s0 = max(1, int(np.sum(svy == 0)))
            n_s1 = max(1, int(np.sum(svy == 1)))
            w_sv = np.where(svy == 1, q_prior / n_s1, (1.0 - q_prior) / n_s0) * (0.45 * budget)
            w_rt = np.ones(n_real, dtype=float)
            cand_ref = train_detector_head(
                np.vstack([X_tr, svX]),
                np.concatenate([y_tr, svy]),
                np.concatenate([w_rt, w_sv]),
                l2_reg=4.0,
                n_iter=10,
            )
            if np.any(nr_va):
                p_ref_nr = cand_ref.predict_proba(X_va[nr_va])
                cur_rf1, cur_rth = 0.0, 0.5
                for rth in np.linspace(0.15, 0.85, 29):
                    rf1 = _f1_scalar(y_va[nr_va], (p_ref_nr >= rth).astype(int))
                    if rf1 > cur_rf1:
                        cur_rf1, cur_rth = rf1, float(rth)
                if cur_rf1 > best_rf1:
                    best_rf1 = cur_rf1
                    ref_head = cand_ref
                    ref_z_th = float(np.log(cur_rth / (1.0 - cur_rth)))
                    best_sim_X, best_sim_y = svX, svy
        ref_reliable = best_rf1 >= 0.68

    # 4. Lọc mẫu AI sinh tự thích nghi + khử rò rỉ + kiểm chứng chéo
    gen_X, gen_y = _curate_gen_adaptive(
        gen_pack, X_tr, X_va, gap_info, ref_head=ref_head, ref_z_th=ref_z_th, ref_reliable=ref_reliable
    )

    # 5. Tính mặt nạ khử nhiễu không gian con (từ X_tr và dữ liệu sinh đã lọc, KHÔNG chạm vào X_va!)
    ref_synth_X = np.vstack([gen_X, best_sim_X]) if (len(gen_y) > 0 and len(best_sim_y) > 0) else (best_sim_X if len(best_sim_y) > 0 else gen_X)
    ref_synth_y = np.concatenate([gen_y, best_sim_y]) if (len(gen_y) > 0 and len(best_sim_y) > 0) else (best_sim_y if len(best_sim_y) > 0 else gen_y)
    gate, day_only_mask = _compute_subspace_stats(X_tr, y_tr, sl_tr, ref_synth_X, ref_synth_y)

    th_grid = np.round(np.linspace(0.14, 0.86, 37), 4)
    z_th_grid = np.log(th_grid / (1.0 - th_grid))
    smooth_kernel = np.array([0.22, 0.56, 0.22], dtype=float)

    y_dc_bool = (y_va[dc_va] == 1)[:, None] if np.any(dc_va) else np.zeros((0, 1), dtype=bool)
    y_nr_bool = (y_va[nr_va] == 1)[:, None] if np.any(nr_va) else np.zeros((0, 1), dtype=bool)
    y_all_bool = (y_va == 1)[:, None]
    y_nr_pm = np.where(y_va[nr_va] == 1, 1.0, -1.0)[:, None] if np.any(nr_va) else np.zeros((0, 1))
    y_dc_pm = np.where(y_va[dc_va] == 1, 1.0, -1.0)[:, None] if np.any(dc_va) else np.zeros((0, 1))

    # Trọng số Empirical-Bayes kết hợp F1 đêm mưa trên val và F1 ước lượng theo prior trên bể sạch khi lát cắt val quá ít mẫu lớp hiếm
    n_nr_pos_va = int(np.sum(y_va[nr_va] == 1)) if np.any(nr_va) else 0
    n_nr_neg_va = int(np.sum(y_va[nr_va] == 0)) if np.any(nr_va) else 0
    n_nr_min = min(n_nr_pos_va, n_nr_neg_va)
    use_eb_nr = (n_nr_min < 36) and (len(ref_synth_y) >= 40) and np.any(ref_synth_y == 1) and np.any(ref_synth_y == 0)
    w_val_nr = float(n_nr_min / (n_nr_min + 22.0)) if use_eb_nr else 1.0
    ref_pos_m = (ref_synth_y == 1)[:, None]
    ref_neg_m = (ref_synth_y == 0)[:, None]
    n_ref_pos = max(1, int(np.sum(ref_synth_y == 1)))
    n_ref_neg = max(1, int(np.sum(ref_synth_y == 0)))

    pools: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    if len(gen_y) > 0 and len(best_sim_y) > 0:
        pools.append((
            "gen_sim",
            np.vstack([gen_X, best_sim_X]),
            np.concatenate([gen_y, best_sim_y]),
            np.concatenate([np.ones(len(gen_y), dtype=float), np.full(len(best_sim_y), 1.0 / n_seeds, dtype=float)]),
        ))
    if len(best_sim_y) > 0:
        pools.append(("sim_only", best_sim_X, best_sim_y, np.full(len(best_sim_y), 1.0 / n_seeds, dtype=float)))
    elif len(gen_y) > 0:
        pools.append(("gen_only", gen_X, gen_y, np.ones(len(gen_y), dtype=float)))

    best_score = -1e9
    best_head = m_base
    best_th = 0.50

    def _evaluate_candidate(head: DetectorHead, syn_ratio: float, l2_val: float, bonus: float = 0.0) -> None:
        nonlocal best_score, best_head, best_th
        z_va = X_va @ head.w + head.b
        p_va = head.predict_proba(X_va)
        preds = p_va[:, None] >= th_grid[None, :]

        if np.any(dc_va):
            p_dc = preds[dc_va]
            tp_dc = np.sum(y_dc_bool & p_dc, axis=0)
            fp_dc = np.sum((~y_dc_bool) & p_dc, axis=0)
            fn_dc = np.sum(y_dc_bool & (~p_dc), axis=0)
            denom_dc = 2 * tp_dc + fp_dc + fn_dc
            dc_f1_vec = np.where(denom_dc > 0, 2.0 * tp_dc / np.maximum(denom_dc, 1), 0.0)
        else:
            dc_f1_vec = np.ones(len(th_grid), dtype=float)

        if np.any(nr_va):
            p_nr = preds[nr_va]
            tp_nr = np.sum(y_nr_bool & p_nr, axis=0)
            fp_nr = np.sum((~y_nr_bool) & p_nr, axis=0)
            fn_nr = np.sum(y_nr_bool & (~p_nr), axis=0)
            denom_nr = 2 * tp_nr + fp_nr + fn_nr
            nr_f1_val = np.where(denom_nr > 0, 2.0 * tp_nr / np.maximum(denom_nr, 1), 0.0)
        else:
            tp_all = np.sum(y_all_bool & preds, axis=0)
            fp_all = np.sum((~y_all_bool) & preds, axis=0)
            fn_all = np.sum(y_all_bool & (~preds), axis=0)
            denom_all = 2 * tp_all + fp_all + fn_all
            nr_f1_val = np.where(denom_all > 0, 2.0 * tp_all / np.maximum(denom_all, 1), 0.0)

        if use_eb_nr:
            p_syn = head.predict_proba(ref_synth_X)[:, None] >= th_grid[None, :]
            tpr_s = np.sum(ref_pos_m & p_syn, axis=0) / n_ref_pos
            fpr_s = np.sum(ref_neg_m & p_syn, axis=0) / n_ref_neg
            q_nr = p_nr_real
            nr_f1_eb = (2.0 * q_nr * tpr_s) / np.maximum(q_nr * (1.0 + tpr_s) + (1.0 - q_nr) * fpr_s, 1e-9)
            nr_f1_vec = w_val_nr * nr_f1_val + (1.0 - w_val_nr) * nr_f1_eb
        else:
            nr_f1_vec = nr_f1_val

        nr_pad = np.pad(nr_f1_vec, (1, 1), mode="edge")
        dc_pad = np.pad(dc_f1_vec, (1, 1), mode="edge")
        nr_smooth = np.convolve(nr_pad, smooth_kernel, mode="valid")
        dc_smooth = np.convolve(dc_pad, smooth_kernel, mode="valid")

        nr_eff = 0.60 * nr_smooth + 0.40 * nr_f1_vec
        nr_util = np.minimum(nr_eff, 0.938) + 0.14 * np.maximum(0.0, nr_eff - 0.938)

        dc_eff = np.minimum(dc_f1_vec, dc_smooth)
        safe_buf = 0.011 if has_imbalance else 0.014
        dc_drop_soft = np.maximum(0.0, (base_val_dc_f1 - safe_buf) - dc_eff)
        dc_drop_hard = np.maximum(0.0, (base_val_dc_f1 - 0.019) - dc_f1_vec)

        z_scale = max(float(np.std(z_va)), 0.5)
        if np.any(nr_va):
            m_nr = y_nr_pm * ((z_va[nr_va, None] - z_th_grid[None, :]) / z_scale)
            loss_nr = np.mean(np.logaddexp(0.0, -np.clip(m_nr, -15.0, 15.0)), axis=0)
        else:
            loss_nr = np.zeros(len(th_grid), dtype=float)
        if np.any(dc_va):
            m_dc = y_dc_pm * ((z_va[dc_va, None] - z_th_grid[None, :]) / z_scale)
            loss_dc = np.mean(np.logaddexp(0.0, -np.clip(m_dc, -15.0, 15.0)), axis=0)
        else:
            loss_dc = np.zeros(len(th_grid), dtype=float)

        th_pen = 0.028 if has_imbalance else 0.012
        scores = (
            (nr_util / 0.38)
            - 12.0 * dc_drop_soft
            - 22.0 * dc_drop_hard
            + 0.16 * dc_smooth
            - 0.035 * loss_nr
            - 0.035 * loss_dc
            - th_pen * np.abs(th_grid - 0.50)
            - 0.006 * abs(syn_ratio - 0.65)
            + 0.002 * np.log(max(l2_val, 1.0))
            + bonus
        )
        k_best = int(np.argmax(scores))
        sc_best = float(scores[k_best])
        if sc_best > best_score:
            best_score = sc_best
            best_head = head
            best_th = float(th_grid[k_best])

    # Đánh giá baseline gốc và baseline nén kênh nhiễu bối cảnh (scene_bg)
    _evaluate_candidate(m_base, syn_ratio=0.0, l2_val=3.5)
    m_base_gated = train_detector_head(X_tr * gate, y_tr, l2_reg=3.8, n_iter=10)
    _evaluate_candidate(DetectorHead(w=m_base_gated.w * gate, b=m_base_gated.b), syn_ratio=0.0, l2_val=3.8, bonus=0.006)

    # Giữ nguyên ĐẦY ĐỦ ngân sách thật = budget; chỉ nhấn nhẹ âm ban ngày khi lớp cân bằng để không làm lệch prior khi lệch lớp
    day_neg_boost = 1.0 if has_imbalance else 1.12
    w_real_full = np.where(sl_tr == 3, 1.8, np.where((sl_tr == 0) & (y_tr == 0), day_neg_boost, 1.0))
    w_real_full = w_real_full * (budget / np.sum(w_real_full))

    syn_ratios = (0.35, 0.65, 1.05, 1.50)

    for p_name, sX_raw, sy, s_base_w in pools:
        if len(sy) == 0:
            continue
        p_bonus = 0.006 if p_name == "gen_sim" else 0.0
        sX_deb = _debias_synth_day_channels(sX_raw, day_only_mask, gap_info, seed=19)

        synth_w_list: list[np.ndarray] = []
        pos_m = sy == 1
        neg_m = sy == 0
        if np.any(pos_m) and np.any(neg_m):
            wp = max(float(np.sum(s_base_w[pos_m])), 1e-9)
            wn = max(float(np.sum(s_base_w[neg_m])), 1e-9)
            q_target = p_nr_real if has_imbalance else 0.5
            synth_w_list.append(np.where(pos_m, q_target * s_base_w / wp, (1.0 - q_target) * s_base_w / wn))
            if has_imbalance:
                synth_w_list.append(np.where(pos_m, 0.5 * s_base_w / wp, 0.5 * s_base_w / wn))
        else:
            synth_w_list.append(s_base_w / np.sum(s_base_w))

        Xm_g = np.vstack([X_tr * gate, sX_deb * gate])
        ym_g = np.concatenate([y_tr, sy])
        for s_unit_w in synth_w_list:
            for sr in syn_ratios:
                wm = np.concatenate([w_real_full, sr * budget * s_unit_w])
                for l2_v in (3.8, 8.0):
                    hs = train_detector_head(Xm_g, ym_g, wm, l2_reg=l2_v, n_iter=10)
                    cand_h = DetectorHead(w=hs.w * gate, b=hs.b)
                    _evaluate_candidate(cand_h, syn_ratio=sr, l2_val=l2_v, bonus=p_bonus + 0.015)

        Xm_raw = np.vstack([X_tr, sX_raw])
        for sr in (0.35, 0.70):
            wm = np.concatenate([w_real_full, sr * budget * synth_w_list[0]])
            cand_raw = train_detector_head(Xm_raw, ym_g, wm, l2_reg=6.0, n_iter=10)
            _evaluate_candidate(cand_raw, syn_ratio=sr, l2_val=6.0, bonus=p_bonus)

    # 6. Hiệu chuẩn Platt 2 tham số vector hoá bảo toàn 100% mặt phẳng quyết định và kéo ECE << 0.06
    w_cal, b_cal, th_cal = _calibrate_logit_platt_preserving_boundary(
        best_head.w, best_head.b, best_th, X_va, y_va
    )

    return {
        "w": np.asarray(w_cal, dtype=float).ravel(),
        "b": float(b_cal),
        "threshold": float(th_cal),
    }

