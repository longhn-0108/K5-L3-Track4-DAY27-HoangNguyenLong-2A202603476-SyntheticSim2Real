"""CP2 · Cổng kiểm chứng độ tin cậy nhãn của dữ liệu AI sinh (Label Trust Filter)."""
from __future__ import annotations

import numpy as np


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Tính diện tích của mảng N hộp giới hạn [x1, y1, x2, y2].

    Hộp suy biến hoặc không hợp lệ (x2 <= x1 hoặc y2 <= y1, ví dụ [-1, -1, -1, -1]) phải có diện tích bằng 0.0.
    """
    boxes = np.asarray(boxes, dtype=float)
    if boxes.size == 0:
        return np.zeros((0,), dtype=float)
    if boxes.ndim == 1:
        if boxes.shape[0] != 4:
            raise ValueError(f"Expected box shape (4,) or (N, 4), got {boxes.shape}")
        boxes = boxes.reshape(1, 4)
    w = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
    h = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    area = w * h
    return np.where(np.isfinite(area), area, 0.0).astype(float)


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU (Intersection over Union) từng cặp giữa hai mảng hộp cùng kích thước (N, 4).

    Mỗi hàng có dạng [x1, y1, x2, y2]. Nếu một trong hai hộp có diện tích <= 0 (ví dụ hộp rỗng [-1, -1, -1, -1]),
    IoU của cặp đó bằng 0.0.

    Ví dụ:
        box_a = [[0, 0, 10, 10]], box_b = [[5, 0, 15, 10]]
        -> diện tích giao = 50, diện tích hợp = 100 + 100 - 50 = 150 -> IoU = 1/3 ≈ 0.333333.
    """
    a = np.asarray(boxes_a, dtype=float)
    b = np.asarray(boxes_b, dtype=float)
    if a.size == 0 or b.size == 0:
        return np.zeros((0,), dtype=float)
    if a.ndim == 1:
        a = a.reshape(1, 4)
    if b.ndim == 1:
        b = b.reshape(1, 4)

    area_a = box_area(a)
    area_b = box_area(b)

    inter_x1 = np.maximum(a[:, 0], b[:, 0])
    inter_y1 = np.maximum(a[:, 1], b[:, 1])
    inter_x2 = np.minimum(a[:, 2], b[:, 2])
    inter_y2 = np.minimum(a[:, 3], b[:, 3])
    inter_area = box_area(np.stack([inter_x1, inter_y1, inter_x2, inter_y2], axis=1))

    union = area_a + area_b - inter_area
    valid = (area_a > 0.0) & (area_b > 0.0) & (union > 0.0)
    iou = np.zeros(len(a), dtype=float)
    iou[valid] = inter_area[valid] / union[valid]
    return iou


def filter_label_trust(
    gen_pack: dict,
    min_iou: float = 0.60,
    min_score: float = 0.55,
    max_ghosts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Lọc mẫu AI sinh bị lỗi nhãn bằng detector độc lập (verifier).

    Xét từng mẫu theo đúng thứ tự ưu tiên loại trừ (mỗi mẫu bị loại chỉ tính vào nguyên nhân đầu tiên khớp):
        1. Thiếu vật ("missing_object"): `verifier_scores < min_score` HOẶC `box_area(verifier_boxes) <= 0`.
        2. Lệch hộp ("low_iou")        : `box_iou(prompt_boxes, verifier_boxes) < min_iou`.
        3. Thừa vật ma ("unlabeled_ghost"): `ghost_count > max_ghosts`.
        4. Các mẫu qua cả 3 cổng trên được giữ (`keep_mask[i] = True`).

    Trả về `(keep_mask, report)` với `report` gồm:
        `total`, `kept`, `retention_rate`, `dropped_missing`, `dropped_low_iou`, `dropped_ghost`.
    """
    p_boxes = np.asarray(gen_pack["prompt_boxes"], dtype=float)
    v_boxes = np.asarray(gen_pack["verifier_boxes"], dtype=float)
    scores = np.asarray(gen_pack["verifier_scores"], dtype=float).reshape(-1)
    ghosts = np.asarray(gen_pack["ghost_count"]).reshape(-1)

    total = int(len(scores))
    if total == 0:
        return np.zeros((0,), dtype=bool), {
            "total": 0,
            "kept": 0,
            "retention_rate": 0.0,
            "dropped_missing": 0,
            "dropped_low_iou": 0,
            "dropped_ghost": 0,
        }

    cond_missing = (scores < float(min_score)) | (box_area(v_boxes) <= 0.0)
    ious = box_iou(p_boxes, v_boxes)
    cond_low_iou = (~cond_missing) & (ious < float(min_iou))
    cond_ghost = (~cond_missing) & (~cond_low_iou) & (ghosts > int(max_ghosts))

    keep_mask = ~(cond_missing | cond_low_iou | cond_ghost)
    kept = int(np.sum(keep_mask))
    dropped_missing = int(np.sum(cond_missing))
    dropped_low_iou = int(np.sum(cond_low_iou))
    dropped_ghost = int(np.sum(cond_ghost))
    retention_rate = float(kept / total)

    report = {
        "total": total,
        "kept": kept,
        "retention_rate": retention_rate,
        "dropped_missing": dropped_missing,
        "dropped_low_iou": dropped_low_iou,
        "dropped_ghost": dropped_ghost,
    }
    return keep_mask, report


def audit_filter_quality(
    keep_mask: np.ndarray,
    audit_mask: np.ndarray,
    audit_is_clean: np.ndarray,
) -> dict:
    """Đo chất lượng cổng lọc trên tập con đã kiểm tay (human audit subset — Slide 75).

    Tham số:
        keep_mask      : mảng bool (N,) toàn bộ gen_pool từ filter_label_trust.
        audit_mask     : mảng bool (N,) đánh dấu M mẫu đã được người kiểm tay.
        audit_is_clean : mảng {0, 1} dài M (1 = mẫu thật sự sạch, 0 = mẫu lỗi nhãn).

    Trả về dict:
        - "kept_in_audit"          : số mẫu được giữ trong tập kiểm tay.
        - "clean_precision_kept"   : tỷ lệ mẫu sạch trong nhóm được giữ (0.0 nếu kept_in_audit == 0).
        - "dirty_rejection_recall" : tỷ lệ mẫu bẩn (audit_is_clean == 0) đã bị loại thành công (1.0 nếu không có mẫu bẩn).
        - "residual_noise_rate"    : 1.0 - clean_precision_kept (0.0 nếu kept_in_audit == 0).
    """
    km = np.asarray(keep_mask, dtype=bool).reshape(-1)
    am = np.asarray(audit_mask, dtype=bool).reshape(-1)
    gt = np.asarray(audit_is_clean).reshape(-1)

    n_audit = int(np.sum(am))
    if len(gt) == n_audit:
        is_clean = gt.astype(bool)
    elif len(gt) == len(km):
        is_clean = gt[am].astype(bool)
    else:
        raise ValueError(
            f"audit_is_clean length ({len(gt)}) must match sum(audit_mask) ({n_audit}) or len(keep_mask) ({len(km)})"
        )

    kept_audit_mask = km[am]
    kept_in_audit = int(np.sum(kept_audit_mask))
    if kept_in_audit > 0:
        clean_precision_kept = float(np.sum(kept_audit_mask & is_clean) / kept_in_audit)
        residual_noise_rate = float(1.0 - clean_precision_kept)
    else:
        clean_precision_kept = 0.0
        residual_noise_rate = 0.0

    is_dirty = ~is_clean
    n_dirty = int(np.sum(is_dirty))
    if n_dirty > 0:
        dirty_rejection_recall = float(np.sum((~kept_audit_mask) & is_dirty) / n_dirty)
    else:
        dirty_rejection_recall = 1.0

    return {
        "kept_in_audit": kept_in_audit,
        "clean_precision_kept": clean_precision_kept,
        "dirty_rejection_recall": dirty_rejection_recall,
        "residual_noise_rate": residual_noise_rate,
    }
