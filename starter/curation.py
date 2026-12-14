"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math

import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)
    if A_arr.ndim == 1:
        A_arr = A_arr.reshape(0, 0) if A_arr.size == 0 else A_arr.reshape(1, -1)
    if B_arr.ndim == 1:
        B_arr = B_arr.reshape(0, 0) if B_arr.size == 0 else B_arr.reshape(1, -1)

    n, m = A_arr.shape[0], B_arr.shape[0]
    if n == 0 or m == 0 or A_arr.shape[1] == 0 or B_arr.shape[1] == 0:
        return np.zeros((n, m), dtype=float)

    a_norm = A_arr / np.maximum(np.linalg.norm(A_arr, axis=1, keepdims=True), 1e-12)
    b_norm = B_arr / np.maximum(np.linalg.norm(B_arr, axis=1, keepdims=True), 1e-12)
    return (a_norm @ b_norm.T).astype(float)


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    X = np.asarray(embs, dtype=float)
    cand = np.asarray(candidate_mask, dtype=bool).ravel()
    V = np.asarray(val_embs, dtype=float)

    n = len(X)
    cand_indices = np.where(cand)[0]
    candidates_in = int(len(cand_indices))
    dropped_val_leak = 0
    dropped_duplicate = 0
    final_keep_mask = np.zeros(n, dtype=bool)

    if candidates_in > 0:
        if len(V) > 0 and V.size > 0:
            sim_to_val = cosine_sim_matrix(X[cand_indices], V)
            leak_mask = np.max(sim_to_val, axis=1) >= leak_thresh
            dropped_val_leak = int(np.sum(leak_mask))
            surviving_indices = cand_indices[~leak_mask]
        else:
            surviving_indices = cand_indices

        if len(surviving_indices) > 0:
            X_surv = X[surviving_indices]
            U = X_surv / np.maximum(np.linalg.norm(X_surv, axis=1, keepdims=True), 1e-12)
            kept_local: list[int] = []
            for k in range(len(surviving_indices)):
                if not kept_local:
                    kept_local.append(k)
                else:
                    sims = U[kept_local] @ U[k]
                    if float(np.max(sims)) >= dup_thresh:
                        dropped_duplicate += 1
                    else:
                        kept_local.append(k)
            final_keep_mask[surviving_indices[kept_local]] = True

    kept_final = int(np.sum(final_keep_mask))
    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": kept_final,
    }
    return final_keep_mask, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    w = np.asarray(weights, dtype=float).ravel()
    if len(w) == 0:
        return 0.0
    w = np.maximum(w, 0.0)
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    if s1 <= 0.0 or s2 <= 0.0:
        return 0.0
    return float((s1 * s1) / s2)


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    y = np.asarray(labels).ravel()
    p = np.asarray(v1_probs, dtype=float).ravel()
    km = np.asarray(keep_mask, dtype=bool).ravel()

    n = len(y)
    if budget_k <= 0 or n == 0:
        return np.zeros(n, dtype=bool)

    cand_idx = np.where(km)[0]
    if len(cand_idx) <= budget_k:
        return km.copy()

    u = 1.0 - np.abs(2.0 * p - 1.0)
    sort_key = lambda idx: (-float(u[idx]), int(idx))

    pos = sorted((int(i) for i in cand_idx if y[i] == 1), key=sort_key)
    neg = sorted((int(i) for i in cand_idx if y[i] == 0), key=sort_key)

    q = max(0, int(math.floor(budget_k * min_class_ratio)))
    chosen = pos[:q] + neg[:q]
    if len(chosen) > budget_k:
        chosen = sorted(chosen, key=sort_key)[:budget_k]

    rem = max(0, int(budget_k) - len(chosen))
    if rem > 0:
        pool = sorted(pos[q:] + neg[q:], key=sort_key)
        chosen.extend(pool[:rem])

    selected_mask = np.zeros(n, dtype=bool)
    if chosen:
        selected_mask[np.array(chosen, dtype=int)] = True
    return selected_mask
