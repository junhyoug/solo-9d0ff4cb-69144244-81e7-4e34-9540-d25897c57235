"""内置场景编排：供 /docs 一键试跑与 scripts/self_test.py 复用。

两个函数都直接驱动引擎（与 HTTP 路由走同一套 execute_step 代码路径），
返回纯 JSON 可序列化的报告，包含：
- 坏图场景：所有读不出的文件名/原因、各步有效样本数、权重变化、最终回代准确率；
- 中断重试场景：失败尝试的错误、回滚前后核心状态比对、重试原步的窗口一致性。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import config
from .engine import (
    Session,
    StationInterrupted,
    ArchiveWriteError,
    create_session,
    evaluate_session,
    execute_step,
)
from .model import WEIGHT_KEYS, predict_proba, weights_to_dict
from .samples import ensure_scenario
from .schemas import ArchiveFaultIn, SessionCreate

# 归档留存一键演示使用的保留步数（固定取小值，保证 10 步场景必然越过保留上限）
RETENTION_DEMO_K = 2
# 参照会话使用的保留步数：远大于场景步数，等价于“全部明细常驻、不归档”
RETENTION_REFERENCE_K = 1000


def _step_brief(record_dict: Dict[str, Any]) -> Dict[str, Any]:
    """从 StepRecord.to_dict() 中抽取试跑者最关心的字段。"""
    return {
        "step": record_dict["step"],
        "batch_cap": record_dict["batch_cap"],
        "weights_before": record_dict["weights_before"],
        "weights_after": record_dict["weights_after"],
        "gradient_averaged_by_total_valid": record_dict[
            "gradient_averaged_by_total_valid"
        ],
        "loss_before": record_dict["loss_before"],
        "total_valid": record_dict["total_valid"],
        "total_unreadable": record_dict["total_unreadable"],
        "skipped_update": record_dict["skipped_update"],
        "station_valid_counts": [
            {
                "station": s["station"],
                "name": s["name"],
                "cursor_before": s["cursor_before"],
                "cursor_after": s["cursor_after"],
                "scanned_entries": s["scanned_entries"],
                "valid_samples": s["valid_samples"],
                "unreadable_count": s["unreadable_count"],
            }
            for s in record_dict["stations"]
        ],
        "unreadable_files": [
            {
                "station": u["station"],
                "path": u["path"],
                "filename": u["filename"],
                "reason": u["reason"],
            }
            for s in record_dict["stations"]
            for u in s["unreadable"]
        ],
    }


def _core(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """只保留可回滚核对的核心状态。"""
    return {
        "step": snapshot["step"],
        "weights": snapshot["weights"],
        "cursors": [c["position"] for c in snapshot["cursors"]],
    }


def run_bad_images_demo(data_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """内置坏图样例：跑完整 4 步并汇总坏文件名、各步有效数与权重。"""
    data_dir = Path(data_dir or config.DATA_DIR)
    spec = ensure_scenario(data_dir, "bad_images")

    from .schemas import SessionCreate

    req = SessionCreate(
        manifests=spec["manifests"],
        batch_cap=config.DEMO_BATCH_CAP,
        learning_rate=config.DEMO_LEARNING_RATE,
        name="内置样例-坏图处理",
    )
    session: Session = create_session(req)

    steps: List[Dict[str, Any]] = []
    while session.status != "completed":
        record = execute_step(session)
        steps.append(_step_brief(record.to_dict()))

    state = session.to_dict()
    return {
        "scenario": "bad_images",
        "title": "内置样例：读不出的图返回文件名，其余照片继续训练",
        "data_dir": str(data_dir),
        "sample_root": spec["root"],
        "session_id": session.id,
        "config": {"batch_cap": session.batch_cap, "learning_rate": session.learning_rate},
        "manifests": [
            {"name": m["name"], "entry_count": len(m["entries"])} for m in session.manifests
        ],
        "steps": steps,
        "per_step_valid_counts": [
            {"step": s["step"], "total_valid": s["total_valid"],
             "station_valid": [c["valid_samples"] for c in s["station_valid_counts"]],
             "total_unreadable": s["total_unreadable"],
             "skipped_update": s["skipped_update"]}
            for s in steps
        ],
        "unreadable": state["unreadable"],
        "unreadable_filenames": [u["filename"] for u in state["unreadable"]],
        "final_weights": state["weights"],
        "final_cursors": state["cursors"],
        "status": state["status"],
        "evaluation": evaluate_session(session),
        "retention": state["retention"],
        "summary": {
            "committed_steps": session.step,
            "total_valid_samples": session.total_valid_committed,
            "total_unreadable_images": session.total_unreadable_committed,
            "valid_samples_resident": len(session.sample_log),
            "valid_samples_archived": session.total_valid_committed - len(session.sample_log),
            "zero_valid_steps": [s["step"] for s in steps if s["skipped_update"]],
        },
        "next_actions": [
            "打开 GET /sessions/{id} 查看完整步历史与每张有效图的均值/方差（归档步自动从本地卷合并）",
            "调用 POST /demo/retention-archive 查看长批超保留上限后的归档/常驻计数与回代精度核对",
            "调用 POST /demo/archive-retry 查看归档写失败 → 步前停住 → 恢复重试",
            "调用 POST /demo/interrupt-retry 查看工位中断回滚与重试",
        ],
    }


def run_interrupt_retry_demo(data_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """内置中断样例：第 2 步首次尝试被工位 B 中断 → 核对回滚 → 重试成功 → 跑完。"""
    data_dir = Path(data_dir or config.DATA_DIR)
    spec = ensure_scenario(data_dir, "interrupt_retry")

    from .schemas import FaultIn, SessionCreate

    fault = FaultIn(
        station=1,
        at_attempt=2,
        reason="内置样例：工位 B 在第 2 步批次处理中模拟中断（一次性）",
        fire_once=True,
    )
    req = SessionCreate(
        manifests=spec["manifests"],
        batch_cap=config.DEMO_BATCH_CAP,
        learning_rate=config.DEMO_LEARNING_RATE,
        fault=fault,
        name="内置样例-工位中断重试",
    )
    session = create_session(req)

    timeline: List[Dict[str, Any]] = []

    # 第 1 步：正常提交
    step1 = execute_step(session)
    step1_dict = step1.to_dict()
    timeline.append({"phase": "step_1_committed", "step": _step_brief(step1_dict)})
    core_after_step1 = _core(session.core_state())

    # 第 2 步第一次尝试：预期被工位 B 中断
    core_before_fail_attempt = _core(session.core_state())
    failure: Dict[str, Any]
    try:
        execute_step(session)
        # 理论上不会到达
        failure = {"unexpected": "第 2 步首次尝试未触发中断"}
        fail_raised = False
    except StationInterrupted as exc:
        fail_raised = True
        failure = {
            "error": "station_interrupted",
            "message": str(exc),
            "station": exc.station,
            "attempt_step": exc.attempt,
            "reason": exc.reason,
            "processed_before_interrupt": exc.processed,
            "http_hint": "HTTP 接口下此尝试返回 409 Conflict，响应体含 state_before_step",
        }
    core_after_failure = _core(session.core_state())

    rollback_weights = core_before_fail_attempt["weights"] == core_after_failure["weights"]
    rollback_cursors = core_before_fail_attempt["cursors"] == core_after_failure["cursors"]
    rollback_step = core_before_fail_attempt["step"] == core_after_failure["step"] == 1

    # 重试原步（同一个 attempt=2，同样的窗口起点 [4:8]）
    retry_record = execute_step(session)
    retry_dict = retry_record.to_dict()
    retry_core_before = {
        "step": retry_dict["step"] - 1,
        "weights": retry_dict["weights_before"],
        "cursors": [s["cursor_before"] for s in retry_dict["stations"]],
    }
    retry_same_window = (
        retry_core_before["weights"] == core_after_failure["weights"]
        and retry_core_before["cursors"] == core_after_failure["cursors"]
        and retry_dict["step"] == 2
    )
    timeline.append({"phase": "step_2_first_attempt_interrupted", "failure": failure,
                      "core_state_after_failure": core_after_failure})
    timeline.append({"phase": "step_2_retry_committed", "step": _step_brief(retry_dict),
                     "retry_core_before": retry_core_before})

    # 跑完剩余步（第 3 步）
    remaining_steps: List[Dict[str, Any]] = []
    while session.status != "completed":
        rec = execute_step(session)
        remaining_steps.append(_step_brief(rec.to_dict()))
        timeline.append({"phase": f"step_{rec.step}_committed", "step": remaining_steps[-1]})

    state = session.to_dict()
    verification = {
        "interrupt_was_raised": fail_raised,
        "interrupted_station": 1,
        "interrupted_attempt_step": 2,
        "weights_unchanged_after_interrupt": rollback_weights,
        "cursors_unchanged_after_interrupt": rollback_cursors,
        "step_count_unchanged_after_interrupt": rollback_step,
        "retry_used_same_pre_step_weights_and_windows": retry_same_window,
        "retry_committed_step": retry_record.step,
        "final_status_completed": state["status"] == "completed",
        "final_committed_steps": state["step"],
    }

    return {
        "scenario": "interrupt_retry",
        "title": "内置样例：工位中断后权重与取样位置停在步前，重试原步成功",
        "data_dir": str(data_dir),
        "sample_root": spec["root"],
        "session_id": session.id,
        "config": {"batch_cap": session.batch_cap, "learning_rate": session.learning_rate},
        "manifests": [
            {"name": m["name"], "entry_count": len(m["entries"])} for m in session.manifests
        ],
        "timeline": timeline,
        "remaining_steps": remaining_steps,
        "verification": verification,
        "final_weights": state["weights"],
        "final_cursors": state["cursors"],
        "per_step_valid_counts": [
            {
                "step": s["step"],
                "total_valid": s["total_valid"],
                "station_valid": [c["valid_samples"] for c in s["station_valid_counts"]],
            }
            for s in (
                [_step_brief(step1_dict)]
                + [_step_brief(retry_dict)]
                + remaining_steps
            )
        ],
        "evaluation": evaluate_session(session),
        "retention": state["retention"],
        "summary": {
            "committed_steps": session.step,
            "total_valid_samples": session.total_valid_committed,
            "total_unreadable_images": session.total_unreadable_committed,
        },
        "next_actions": [
            "在 /docs 对任意会话调用 POST /sessions/{id}/faults 手工注入中断",
            "调用 POST /sessions/{id}/steps 观察 409 回滚响应，再调用一次完成重试",
        ],
    }


def _probabilities_and_samples(session: Session):
    """按会话当前合并后的全部样本计算预测概率（回代精度核对用，全 float64）。"""
    samples = session.all_committed_samples()
    x = np.array([[s.z_mean, s.z_var] for s in samples], dtype=np.float64)
    return predict_proba(session.weights, x), samples


def run_retention_archive_demo(data_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """长批归档演示：retention=2 跑 10 步，核对归档/常驻计数、完整历史与原精度回代。

    同时跑一个 ``retention_steps=100000`` 的参照会话（全部明细常驻、不归档），
    逐位比较两份会话的权重与每个样本的回代概率，证明归档不损失精度、样本不重不漏。
    """
    data_dir = Path(data_dir or config.DATA_DIR)
    spec = ensure_scenario(data_dir, "long_archive")

    arc = create_session(
        SessionCreate(
            manifests=spec["manifests"],
            batch_cap=config.DEMO_BATCH_CAP,
            learning_rate=config.DEMO_LEARNING_RATE,
            retention_steps=RETENTION_DEMO_K,
            name="内置样例-长批归档留存",
        )
    )
    ref = create_session(
        SessionCreate(
            manifests=spec["manifests"],
            batch_cap=config.DEMO_BATCH_CAP,
            learning_rate=config.DEMO_LEARNING_RATE,
            retention_steps=RETENTION_REFERENCE_K,
            name="内置样例-归档精度参照(全常驻)",
        )
    )

    timeline: List[Dict[str, Any]] = []
    while arc.status != "completed":
        archived_before = len(arc.archived_index)
        rec = execute_step(arc)
        new_infos = arc.archived_index[archived_before:]
        timeline.append(
            {
                "step": rec.step,
                "total_valid": rec.total_valid,
                "total_unreadable": rec.total_unreadable,
                "skipped_update": rec.skipped_update,
                "resident_steps_after_commit": len(arc.history),
                "archived_steps_after_commit": len(arc.archived_index),
                "newly_archived_steps": [i.step for i in new_infos],
                "new_archive_files": [i.file_name for i in new_infos],
            }
        )

    while ref.status != "completed":
        execute_step(ref)

    arc_state = arc.to_dict()
    arc_eval = evaluate_session(arc)
    ref_eval = evaluate_session(ref)

    p_arc, samples_arc = _probabilities_and_samples(arc)
    p_ref, samples_ref = _probabilities_and_samples(ref)
    count_match = (
        len(p_arc) == len(p_ref) == len(samples_arc) == len(samples_ref)
        == arc.total_valid_committed
    )
    prob_max_diff = float(np.max(np.abs(p_arc - p_ref))) if count_match else None
    weight_max_diff = max(
        abs(weights_to_dict(arc.weights)[k] - weights_to_dict(ref.weights)[k])
        for k in WEIGHT_KEYS
    )

    # 归档文件全精度往返核对：从磁盘重建的第 1 步特征 vs 参照会话内存中的第 1 步
    arc_step1 = arc.merged_history_records()[0]
    ref_step1 = ref.history[0]
    roundtrip_exact = (
        arc_step1.step == 1
        and ref_step1.step == 1
        and len(arc_step1.stations) == len(ref_step1.stations)
        and all(
            a.z_mean == b.z_mean
            and a.z_var == b.z_var
            and a.gray_mean == b.gray_mean
            and a.gray_variance == b.gray_variance
            for sa, sb in zip(arc_step1.stations, ref_step1.stations)
            for a, b in zip(sa.samples, sb.samples)
        )
    )

    retention = arc_state["retention"]
    prov = arc_eval["sample_provenance"] if arc_eval else None
    history_order = [
        {
            "step": h["step"],
            "storage": h["storage"],
            "total_valid": h["total_valid"],
            "total_unreadable": h["total_unreadable"],
            "skipped_update": h["skipped_update"],
            "station_valid": [s["valid_samples"] for s in h["stations"]],
        }
        for h in arc_state["history"]
    ]
    reconciliation = {
        "committed_steps": arc.step,
        "history_records_returned": len(arc_state["history"]),
        "step_order_complete": [h["step"] for h in arc_state["history"]]
        == list(range(1, arc.step + 1)),
        "storage_counts": {
            "memory_resident_steps": retention["resident_steps"],
            "archive_steps": retention["archived_steps"],
        },
        "readable_samples_total_committed": arc.total_valid_committed,
        "unreadable_total_committed": arc.total_unreadable_committed,
        "evaluation_provenance": prov,
        "counts_consistent": bool(
            prov is not None
            and prov["total_readable_samples"] == arc.total_valid_committed
            and prov["resident_in_memory"] + prov["loaded_from_archive"]
            == prov["total_readable_samples"]
            and prov["duplicate_count"] == 0
            and retention["resident_steps"] == len(arc.history)
            and retention["archived_steps"] == len(arc.archived_index)
        ),
    }
    precision_check = {
        "reference": f"同清单参照会话 retention_steps={RETENTION_REFERENCE_K}（全部明细常驻、不归档）",
        "sample_order_and_count_match": bool(count_match),
        "weights_max_abs_diff": weight_max_diff,
        "weights_identical": weight_max_diff == 0.0,
        "probability_max_abs_diff": prob_max_diff,
        "probabilities_identical_within_float64": (
            prob_max_diff is not None and prob_max_diff < 1e-12
        ),
        "archived_feature_full_precision_roundtrip_exact": bool(roundtrip_exact),
        "accuracy_with_archive": arc_eval["accuracy"] if arc_eval else None,
        "accuracy_reference_all_resident": ref_eval["accuracy"] if ref_eval else None,
        "confusion_with_archive": arc_eval["confusion"] if arc_eval else None,
        "confusion_reference_all_resident": ref_eval["confusion"] if ref_eval else None,
        "confusion_identical": bool(
            arc_eval is not None
            and ref_eval is not None
            and arc_eval["confusion"] == ref_eval["confusion"]
        ),
    }

    return {
        "scenario": "retention_archive",
        "title": "内置样例：长批超过保留上限后旧步归档本地卷，历史完整、回代原精度且每样本计一次",
        "data_dir": str(data_dir),
        "sample_root": spec["root"],
        "session_id": arc.id,
        "reference_session_id": ref.id,
        "config": {
            "startup_default_retention_steps": config.RETENTION_STEPS,
            "demo_retention_steps": RETENTION_DEMO_K,
            "reference_retention_steps": RETENTION_REFERENCE_K,
            "archive_dir_config": str(config.ARCHIVE_DIR),
            "session_archive_dir": retention["archive_dir"],
            "archive_backend": retention["archive_backend"],
        },
        "manifests": [
            {"name": m["name"], "entry_count": len(m["entries"])} for m in arc.manifests
        ],
        "run_timeline": timeline,
        "retention": retention,
        "history_order": history_order,
        "archive_files": [i.to_dict() for i in sorted(arc.archived_index, key=lambda i: i.step)],
        "reconciliation": reconciliation,
        "precision_check": precision_check,
        "evaluation": arc_eval,
        "reference_evaluation": ref_eval,
        "summary": {
            "committed_steps": arc.step,
            "resident_steps": len(arc.history),
            "archived_steps": len(arc.archived_index),
            "archive_bytes": retention["archive_bytes"],
            "readable_samples": arc.total_valid_committed,
            "unreadable_images": arc.total_unreadable_committed,
        },
        "next_actions": [
            f"GET /sessions/{arc.id} 查看按步序合并的完整历史与 retention 常驻/归档计数",
            f"POST /sessions/{arc.id}/evaluate 随时用内存+归档样本重新回代",
            "调用 POST /demo/archive-retry 查看归档写失败 → 步前停住 → 恢复重试",
        ],
    }


def run_archive_failure_retry_demo(data_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """归档失败 → 步前状态核对 → 一次性故障消耗 → 重试原步成功 → 跑完全程。"""
    data_dir = Path(data_dir or config.DATA_DIR)
    spec = ensure_scenario(data_dir, "long_archive")

    session = create_session(
        SessionCreate(
            manifests=spec["manifests"],
            batch_cap=config.DEMO_BATCH_CAP,
            learning_rate=config.DEMO_LEARNING_RATE,
            retention_steps=RETENTION_DEMO_K,
            archive_fault=ArchiveFaultIn(
                at_attempt=3,
                reason="内置样例：模拟归档卷写入失败（一次性；第 3 步腾位归档第 1 步时触发）",
                fire_once=True,
            ),
            name="内置样例-归档失败重试",
        )
    )

    timeline: List[Dict[str, Any]] = []
    step1 = execute_step(session)
    timeline.append({"phase": "step_1_committed", "step": _step_brief(step1.to_dict())})
    step2 = execute_step(session)
    core_after_step2 = _core(session.core_state())
    timeline.append(
        {"phase": "step_2_committed", "step": _step_brief(step2.to_dict()),
         "core_after_step2": core_after_step2}
    )

    core_before_failure = _core(session.core_state())
    failure: Dict[str, Any] = {}
    raised = False
    try:
        execute_step(session)
    except ArchiveWriteError as exc:
        raised = True
        failure = {
            "error": "archive_write_failed",
            "message": str(exc),
            "attempt_step": session.step + 1,
            "archiving_step": exc.step,
            "reason": exc.reason,
            "archive_path": exc.path,
            "archive_file_existed_after_failure": Path(exc.path).exists(),
            "http_hint": (
                "HTTP 接口下此尝试返回 409 Conflict，detail.error=archive_write_failed，"
                "detail.session_state 与步前一致；恢复写入后再次 POST /steps 重试同一原步"
            ),
        }

    core_after_failure = _core(session.core_state())
    failure_history_steps = [r.step for r in session.history]
    failure_archived_steps = [i.step for i in session.archived_index]
    fault_consumed = bool(session.archive_fault and session.archive_fault.get("fired"))

    rollback_weights = core_before_failure["weights"] == core_after_failure["weights"]
    rollback_cursors = core_before_failure["cursors"] == core_after_failure["cursors"]
    rollback_step = core_before_failure["step"] == core_after_failure["step"] == 2
    history_unchanged = failure_history_steps == [1, 2] and failure_archived_steps == []

    retry_record = execute_step(session)  # 重试第 3 步原批次（窗口起点 [8,8]）
    retry_dict = retry_record.to_dict()
    retry_core_before = {
        "step": retry_dict["step"] - 1,
        "weights": retry_dict["weights_before"],
        "cursors": [s["cursor_before"] for s in retry_dict["stations"]],
    }
    retry_same_window = (
        retry_record.step == 3
        and retry_core_before["weights"] == core_after_failure["weights"]
        and retry_core_before["cursors"] == [8, 8] == core_after_failure["cursors"]
    )

    timeline.append(
        {
            "phase": "step_3_first_attempt_archive_failed",
            "failure": failure,
            "core_state_after_failure": core_after_failure,
            "resident_history_steps_after_failure": failure_history_steps,
            "archived_steps_after_failure": failure_archived_steps,
        }
    )
    timeline.append(
        {
            "phase": "step_3_retry_committed",
            "step": _step_brief(retry_dict),
            "retry_core_before": retry_core_before,
            "retention_after_retry": session.retention_summary(),
        }
    )

    remaining_steps: List[Dict[str, Any]] = []
    while session.status != "completed":
        rec = execute_step(session)
        brief = _step_brief(rec.to_dict())
        remaining_steps.append(brief)
        timeline.append({"phase": f"step_{rec.step}_committed", "step": brief})

    state = session.to_dict()
    verification = {
        "archive_failure_raised": raised,
        "failure_error_type": failure.get("error"),
        "failure_reason_reported": bool(failure.get("reason")),
        "weights_unchanged_after_archive_failure": rollback_weights,
        "cursors_unchanged_after_archive_failure": rollback_cursors,
        "step_count_unchanged_after_archive_failure": rollback_step,
        "committed_history_and_archive_index_unchanged": history_unchanged,
        "no_partial_archive_file_left": failure.get(
            "archive_file_existed_after_failure"
        ) is False,
        "one_shot_archive_fault_consumed": fault_consumed,
        "retry_committed_step": retry_record.step,
        "retry_used_same_pre_step_weights_and_windows": retry_same_window,
        "step1_archived_after_retry": 1 in [i.step for i in session.archived_index],
        "final_status_completed": state["status"] == "completed",
        "final_committed_steps": state["step"],
        "final_resident_steps": state["retention"]["resident_steps"],
        "final_archived_steps": state["retention"]["archived_steps"],
        "final_history_complete_order": [h["step"] for h in state["history"]]
        == list(range(1, 11)),
    }

    return {
        "scenario": "archive_failure_retry",
        "title": "内置样例：腾位归档写失败 → 原因上报、权重/游标/历史停步前 → 恢复后重试原步成功",
        "data_dir": str(data_dir),
        "sample_root": spec["root"],
        "session_id": session.id,
        "config": {
            "retention_steps": session.retention_steps,
            "archive_dir": state["retention"]["archive_dir"],
        },
        "manifests": [
            {"name": m["name"], "entry_count": len(m["entries"])} for m in session.manifests
        ],
        "timeline": timeline,
        "verification": verification,
        "retention": state["retention"],
        "final_weights": state["weights"],
        "final_cursors": state["cursors"],
        "evaluation": evaluate_session(session),
        "summary": {
            "committed_steps": session.step,
            "resident_steps": len(session.history),
            "archived_steps": len(session.archived_index),
            "total_valid_samples": session.total_valid_committed,
            "total_unreadable_images": session.total_unreadable_committed,
        },
        "next_actions": [
            "HTTP 手工演练：POST /sessions/{id}/archive-faults 武装归档故障，POST /steps 观察 409，再 POST /steps 重试",
            "真实卷故障演练：把 SEAL_QC_ARCHIVE_DIR 指向不可写/被文件占用的路径，恢复后重试同一原步",
            "命令行：bash scripts/archive_walkthrough.sh",
        ],
    }


def scenarios_catalog() -> List[Dict[str, str]]:
    """/demo/scenarios 返回的一键场景目录（含两个归档留存新场景）。"""
    return [
        {
            "key": "bad_images",
            "title": "坏图处理：12 张读不出的图回传文件名与原因，其余继续训练（4 步）",
            "description": "两个工位各 16 条 PNG，含伪 PNG/空文件/截断；第 3 步全坏仅推进游标。",
            "endpoint": "POST /demo/bad-images",
        },
        {
            "key": "interrupt_retry",
            "title": "工位中断 → 状态回滚 → 重试原步成功（3 步）",
            "description": "第 2 次尝试对工位 B 注入一次性中断，核对权重/游标/步数停步前与同窗口重试。",
            "endpoint": "POST /demo/interrupt-retry",
        },
        {
            "key": "retention_archive",
            "title": "长批归档留存：10 步超过保留上限，旧步明细落本地卷，历史完整 + 原精度回代核对",
            "description": "每工位 40 条（含 16 张坏图），retention=2：归档 8 步/常驻 2 步；"
                           "与全常驻参照会话逐位比对权重与回代概率，样本内存+归档各计一次。",
            "endpoint": "POST /demo/retention-archive",
        },
        {
            "key": "archive_failure_retry",
            "title": "归档写失败 → 步前停住并报原因 → 恢复后重试原步（10 步）",
            "description": "第 3 步腾位归档时注入一次性写入故障，核对权重/两边游标/历史与归档索引不变，"
                           "重试同一原步后归档成功并跑完全程。",
            "endpoint": "POST /demo/archive-retry",
        },
    ]
