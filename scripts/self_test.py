#!/usr/bin/env python3
"""端到端自测：坏图处理 + 中断回滚重试 + FastAPI 路由（含 /docs 与 OpenAPI）。

直接运行（仓库根目录）：
    python scripts/self_test.py
依赖：fastapi uvicorn numpy pillow httpx（见 requirements.txt）。
可通过环境变量 SEAL_QC_DATA_DIR 指定样例目录；默认使用临时目录。

退出码 0 = 全部通过；非 0 = 有用例失败。
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

# 让脚本无论从哪里启动都能 import 到仓库内的 app 包
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# 自测一律使用独立临时数据目录，避免污染仓库 ./data（除非外部已指定）
_DATA_DIR = os.environ.get("SEAL_QC_DATA_DIR") or tempfile.mkdtemp(prefix="sealqc-selftest-")
os.environ["SEAL_QC_DATA_DIR"] = _DATA_DIR


def main() -> int:
    failures: list[tuple[str, str]] = []
    passed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed
        if cond:
            passed += 1
            print(f"  PASS  {name}")
        else:
            failures.append((name, detail))
            print(f"  FAIL  {name}  :: {detail}")

    print(f"== 数据目录: {_DATA_DIR}")

    # 延迟导入，确保上面的环境变量先生效
    import json

    from app.demo import (
        run_archive_failure_retry_demo,
        run_bad_images_demo,
        run_interrupt_retry_demo,
        run_retention_archive_demo,
    )
    from app.archive import ArchiveStore, ArchiveWriteError
    from app.engine import (
        Session,
        StationInterrupted,
        arm_archive_fault,
        arm_fault,
        create_session,
        evaluate_session,
        execute_step,
        run_until_done,
        step_record_from_archive_dict,
    )
    from app.model import predict_proba, weights_to_dict
    from app.imaging import UnreadableImageError, read_gray_features
    from app.samples import ensure_scenario
    from app.schemas import SessionCreate
    import numpy as np

    # ------------------------------------------------------------------
    # 1) 坏图内置场景（引擎编排，与 HTTP demo 同一代码路径）
    # ------------------------------------------------------------------
    print("\n[1] 坏图场景 run_bad_images_demo")
    bad = run_bad_images_demo(_DATA_DIR)

    pvc = [(item["step"], item["total_valid"]) for item in bad["per_step_valid_counts"]]
    check("各步有效样本数 = [(1,8),(2,4),(3,0),(4,8)]",
          pvc == [(1, 8), (2, 4), (3, 0), (4, 8)], f"实际 {pvc}")

    check("共 4 个提交步且最终 completed",
          bad["status"] == "completed" and bad["summary"]["committed_steps"] == 4,
          f"status={bad['status']} steps={bad['summary']['committed_steps']}")

    check("读不出的图共 12 张（每工位 6 张）并全部回传",
          len(bad["unreadable"]) == 12 and len(bad["unreadable_filenames"]) == 12,
          f"实际 {len(bad['unreadable'])}")

    expected_names = {
        "a_unread_notpng_01.png", "a_unread_trunc_01.png", "a_unread_empty_01.png",
        "a_unread_notpng_02.png", "a_unread_trunc_02.png", "a_unread_notpng_03.png",
        "b_unread_notpng_01.png", "b_unread_trunc_01.png", "b_unread_empty_01.png",
        "b_unread_trunc_02.png", "b_unread_notpng_02.png", "b_unread_trunc_03.png",
    }
    actual_names = set(bad["unreadable_filenames"])
    check("坏图文件名覆盖全部植入样例", expected_names.issubset(actual_names),
          f"缺少 {sorted(expected_names - actual_names)}")

    check("每条坏图记录都有非空原因且路径以 .png 结尾",
          all(u["reason"] and u["path"].endswith(".png") for u in bad["unreadable"]),
          str([(u["filename"], u["reason"]) for u in bad["unreadable"]][:3]))

    step3 = bad["steps"][2]
    check("第 3 步两批均无有效样本 -> skipped_update=True",
          step3["step"] == 3 and step3["total_valid"] == 0 and step3["skipped_update"] is True,
          str(step3.get("skipped_update")))

    w2_after = bad["steps"][1]["weights_after"]
    check("零有效步不改变权重（第2步后 == 第3步前 == 第3步后）",
          step3["weights_before"] == w2_after and step3["weights_after"] == w2_after,
          f"w2={w2_after} w3before={step3['weights_before']} w3after={step3['weights_after']}")

    final_w = bad["final_weights"]
    check("权重已从全 0 初始化发生更新",
          any(abs(final_w[k]) > 1e-9 for k in ("w_mean", "w_var", "bias")),
          str(final_w))

    acc = bad["evaluation"]["accuracy"]
    check(f"最终模型在 20 张可读样本上准确率 >= 0.9（实际 {acc}）", acc >= 0.9,
          f"confusion={bad['evaluation']['confusion']} errors={bad['evaluation']['misclassified']}")

    # 直接验证坏文件确实被图像层判为不可读，且缺失路径也走同一通道
    sample_bad_path = bad["unreadable"][0]["path"]
    try:
        read_gray_features(sample_bad_path)
        check("坏图路径调用 read_gray_features 抛 UnreadableImageError", False, "未抛异常")
    except UnreadableImageError as exc:
        check("坏图路径调用 read_gray_features 抛 UnreadableImageError",
              exc.path == sample_bad_path and bool(exc.reason), str(exc))

    try:
        read_gray_features(Path(_DATA_DIR) / "does_not_exist.png")
        check("缺失 PNG 抛 UnreadableImageError", False, "未抛异常")
    except UnreadableImageError as exc:
        check("缺失 PNG 抛 UnreadableImageError 且回传路径",
              "does_not_exist.png" in exc.path, str(exc))

    # 其余照片确实继续训练：第 4 步（在全坏窗口之后）仍有 8 个有效样本
    step4 = bad["steps"][3]
    check("全坏窗口之后的第 4 步继续训练且有效样本=8",
          step4["total_valid"] == 8 and step4["skipped_update"] is False,
          f"total_valid={step4['total_valid']}")

    # ------------------------------------------------------------------
    # 2) 中断重试内置场景（编排级核对）
    # ------------------------------------------------------------------
    print("\n[2] 中断重试场景 run_interrupt_retry_demo")
    ir = run_interrupt_retry_demo(_DATA_DIR)
    v = ir["verification"]
    for key in (
        "interrupt_was_raised",
        "weights_unchanged_after_interrupt",
        "cursors_unchanged_after_interrupt",
        "step_count_unchanged_after_interrupt",
        "retry_used_same_pre_step_weights_and_windows",
        "final_status_completed",
    ):
        check(f"verification.{key} == True", v.get(key) is True, f"value={v.get(key)!r}")
    check("中断工位=1 且发生在第 2 次尝试",
          v["interrupted_station"] == 1 and v["interrupted_attempt_step"] == 2, str(v))
    ir_pvc = [(item["step"], item["total_valid"]) for item in ir["per_step_valid_counts"]]
    check("中断场景各提交步有效数 = [(1,8),(2,8),(3,8)]",
          ir_pvc == [(1, 8), (2, 8), (3, 8)], f"实际 {ir_pvc}")
    phases = [t["phase"] for t in ir["timeline"]]
    check("时间线包含 中断失败 与 重试提交 两个阶段",
          "step_2_first_attempt_interrupted" in phases and "step_2_retry_committed" in phases,
          str(phases))

    # ------------------------------------------------------------------
    # 3) 引擎级精确复现：手动武装故障 -> 中断 -> 核心状态不变 -> 重试同窗口
    # ------------------------------------------------------------------
    print("\n[3] 引擎级中断回滚/重试")
    spec_ir = ensure_scenario(_DATA_DIR, "interrupt_retry")
    session = create_session(SessionCreate(
        manifests=spec_ir["manifests"], batch_cap=4, learning_rate=1.0, name="selftest-manual"
    ))
    r1 = execute_step(session)
    core_after_step1 = {
        "step": session.step,
        "weights": weights_to_dict(session.weights),
        "cursors": list(session.cursor),
    }
    check("手动流程第 1 步提交：step=1, 游标 [4,4]",
          session.step == 1 and session.cursor == [4, 4], str(session.cursor))

    fault_view = arm_fault(session, station=1, at_attempt=2, reason="selftest 注入")
    check("故障已武装到 station=1 attempt=2",
          fault_view["station"] == 1 and fault_view["at_attempt"] == 2 and fault_view["fired"] is False,
          str(fault_view))

    raised = None
    try:
        execute_step(session)
    except StationInterrupted as exc:
        raised = exc
    check("第 2 步首次尝试抛出 StationInterrupted(station=1, attempt=2)",
          raised is not None and raised.station == 1 and raised.attempt == 2,
          str(raised))

    check("中断后步数仍为 1", session.step == 1, f"step={session.step}")
    check("中断后两边游标仍为 [4,4]", session.cursor == [4, 4], str(session.cursor))
    check("中断后权重等于第 1 步后权重",
          weights_to_dict(session.weights) == core_after_step1["weights"], "")
    check("一次性故障已消耗（fired=True），重试不再中断",
          session.fault is not None and session.fault["fired"] is True, str(session.fault))
    check("会话状态标记为 interrupted", session.status == "interrupted", session.status)

    r2 = execute_step(session)  # 重试原步
    check("重试成功提交为第 2 步", r2.step == 2 and session.status in ("ready", "completed"),
          f"step={r2.step} status={session.status}")
    check("重试使用步前同一权重（weights_before 等于第1步后权重）",
          r2.weights_before == core_after_step1["weights"],
          f"{r2.weights_before} vs {core_after_step1['weights']}")
    check("重试两边窗口起点都是 4（与失败尝试同一批）",
          [s.cursor_before for s in r2.stations] == [4, 4],
          str([s.cursor_before for s in r2.stations]))
    check("重试第 2 步两批共 8 个有效样本", r2.total_valid == 8, f"total={r2.total_valid}")

    tail = execute_step(session)
    check("第 3 步后两份清单耗尽 -> completed",
          tail.step == 3 and session.status == "completed" and session.cursor == [12, 12],
          f"step={session.step} status={session.status} cursor={session.cursor}")

    # 持久故障（fire_once=False）应能重复触发
    session2 = create_session(SessionCreate(
        manifests=spec_ir["manifests"], batch_cap=4, learning_rate=1.0
    ))
    arm_fault(session2, station=0, at_attempt=1, fire_once=False, reason="persistent")
    for _ in range(2):
        try:
            execute_step(session2)
            check("持久故障每次尝试都中断", False, "未中断")
        except StationInterrupted:
            pass
    check("持久故障连续两次尝试均中断且状态始终步前（step=0, 游标[0,0]）",
          session2.step == 0 and session2.cursor == [0, 0] and session2.status == "interrupted",
          f"step={session2.step} cursor={session2.cursor}")

    # ------------------------------------------------------------------
    # 4) FastAPI 路由 / /docs / OpenAPI（TestClient 走完整 ASGI）
    # ------------------------------------------------------------------
    print("\n[4] FastAPI HTTP 接口（TestClient）")
    try:
        from fastapi.testclient import TestClient
        from app.main import app
    except ImportError as exc:
        check("TestClient 可用（安装 httpx）", False, f"ImportError: {exc}")
        _summary(passed, failures)
        return 1

    with TestClient(app) as client:
        r = client.get("/health")
        check("GET /health -> 200 status=ok", r.status_code == 200 and r.json().get("status") == "ok",
              f"{r.status_code} {r.text[:200]}")

        r = client.get("/docs")
        check("GET /docs -> 200 HTML Swagger 页面",
              r.status_code == 200 and "text/html" in r.headers.get("content-type", "")
              and b"swagger" in r.content.lower(), f"{r.status_code}")

        r = client.get("/openapi.json")
        paths = r.json().get("paths", {}) if r.status_code == 200 else {}
        check("OpenAPI 包含全部关键路径（含归档留存）",
              all(p in paths for p in (
                  "/sessions", "/sessions/{session_id}/steps", "/sessions/{session_id}/run",
                  "/sessions/{session_id}/evaluate",
                  "/sessions/{session_id}/faults", "/sessions/{session_id}/interrupt",
                  "/sessions/{session_id}/archive-faults",
                  "/demo/bad-images", "/demo/interrupt-retry",
                  "/demo/retention-archive", "/demo/archive-retry", "/demo/scenarios", "/meta")),
              str(sorted(paths)))

        r = client.get("/")
        check("GET / 暴露 retention_steps_default=3 与 archive_dir",
              r.status_code == 200 and r.json().get("retention_steps_default") == 3
              and bool(r.json().get("archive_dir")), r.text[:200])

        r = client.get("/demo/scenarios")
        catalog = r.json().get("scenarios", []) if r.status_code == 200 else []
        check("GET /demo/scenarios 返回四个内置场景（含两个归档场景）",
              r.status_code == 200 and len(catalog) == 4
              and {c["key"] for c in catalog} == {
                  "bad_images", "interrupt_retry", "retention_archive", "archive_failure_retry"},
              r.text[:200])

        r = client.post("/demo/bad-images")
        check("POST /demo/bad-images -> 200 且回传 12 个坏文件名",
              r.status_code == 200 and len(r.json().get("unreadable_filenames", [])) == 12,
              f"{r.status_code} {r.text[:300]}")

        r = client.post("/demo/interrupt-retry")
        body = r.json() if r.status_code == 200 else {}
        check("POST /demo/interrupt-retry -> 200 且回滚/重试校验全 True",
              r.status_code == 200 and all(body.get("verification", {}).get(k) is True for k in (
                  "weights_unchanged_after_interrupt",
                  "cursors_unchanged_after_interrupt",
                  "retry_used_same_pre_step_weights_and_windows",
                  "final_status_completed")),
              f"{r.status_code} {r.text[:400]}")

        # 手工 API 流程：创建 -> 武装下一步中断 -> 步返回 409 -> 状态未变 -> 重试 200 -> run 完成
        r = client.post("/sessions", json={
            "manifests": spec_ir["manifests"], "batch_cap": 4, "learning_rate": 1.0,
        })
        check("POST /sessions -> 200", r.status_code == 200, f"{r.status_code} {r.text[:300]}")
        sid = r.json()["session_id"]

        r = client.post(f"/sessions/{sid}/faults", json={"station": 1})
        check("POST /faults 武装下一步(attempt=1)工位B中断 -> 200",
              r.status_code == 200 and r.json()["fault"]["at_attempt"] == 1, r.text[:300])

        r = client.post(f"/sessions/{sid}/steps")
        check("首次 POST /steps -> 409 station_interrupted",
              r.status_code == 409 and r.json()["detail"]["error"] == "station_interrupted"
              and r.json()["detail"]["attempt_step"] == 1, f"{r.status_code} {r.text[:400]}")

        st = client.get(f"/sessions/{sid}").json()
        check("409 后 GET 会话：step=0、权重全 0、游标 [0,0]、status=interrupted",
              st["step"] == 0 and all(abs(st["weights"][k]) < 1e-12 for k in ("w_mean", "w_var", "bias"))
              and [c["position"] for c in st["cursors"]] == [0, 0]
              and st["status"] == "interrupted", str({k: st.get(k) for k in ("step", "weights", "cursors", "status")}))

        r = client.post(f"/sessions/{sid}/steps")
        check("重试 POST /steps -> 200 且提交第 1 步、有效样本 8",
              r.status_code == 200 and r.json()["step"] == 1 and r.json()["total_valid"] == 8,
              f"{r.status_code} {r.text[:400]}")

        r = client.post(f"/sessions/{sid}/run", json={"max_steps": 10})
        check("POST /run -> 200 且跑完 3 步 completed",
              r.status_code == 200 and r.json()["completed"] is True and r.json()["session"]["step"] == 3,
              f"{r.status_code} {r.text[:300]}")

        # 便捷 /interrupt 接口（新会话）
        r = client.post("/sessions", json={"manifests": spec_ir["manifests"], "batch_cap": 4})
        sid2 = r.json()["session_id"]
        r = client.post(f"/sessions/{sid2}/interrupt", json={"station": 0})
        check("POST /interrupt 武装工位0 -> 200", r.status_code == 200, r.text[:200])
        r = client.post(f"/sessions/{sid2}/steps")
        check("被中断的步 -> 409 且 station=0",
              r.status_code == 409 and r.json()["detail"]["station"] == 0, f"{r.status_code}")
        r = client.post(f"/sessions/{sid2}/steps")
        check("中断后重试 -> 200", r.status_code == 200 and r.json()["step"] == 1, f"{r.status_code} {r.text[:200]}")

        # 参数校验
        r = client.post("/sessions", json={"manifests": spec_ir["manifests"][:1]})
        check("只给一份清单 -> 422", r.status_code == 422, f"{r.status_code}")

        bad_label_body = {
            "manifests": [
                {"name": "x", "entries": [{"path": "/data/x.png", "label": "未知标签"}]},
                spec_ir["manifests"][1],
            ]
        }
        r = client.post("/sessions", json=bad_label_body)
        check("非法标签 -> 422", r.status_code == 422, f"{r.status_code}")

        r = client.get("/sessions/does-not-exist")
        check("未知会话 GET -> 404", r.status_code == 404, f"{r.status_code}")
        r = client.post("/sessions/does-not-exist/steps")
        check("未知会话 STEP -> 404", r.status_code == 404, f"{r.status_code}")
        r = client.post("/sessions/does-not-exist/faults", json={"station": 0})
        check("未知会话 FAULTS -> 404", r.status_code == 404, f"{r.status_code}")

        # station_a/station_b 别名写法也应可用
        r = client.post("/sessions", json={
            "station_a": spec_ir["manifests"][0],
            "station_b": spec_ir["manifests"][1],
            "batch_cap": 2,
        })
        check("station_a/station_b 成对别名创建 -> 200", r.status_code == 200, f"{r.status_code} {r.text[:200]}")

        # ------------------------------------------------------------------
        # 4b) 归档留存 + 归档失败重试（HTTP 全链路，默认归档根=临时数据目录/archive）
        # ------------------------------------------------------------------
        print("\n[4b] 归档留存 / 归档失败重试（FastAPI TestClient）")
        spec_long = ensure_scenario(_DATA_DIR, "long_archive")
        long_manifests = spec_long["manifests"]

        r = client.post("/demo/retention-archive")
        check("POST /demo/retention-archive -> 200",
              r.status_code == 200, f"{r.status_code} {r.text[:300]}")
        rd = r.json() if r.status_code == 200 else {}
        rv = rd.get("reconciliation", {})
        pc = rd.get("precision_check", {})
        check("归档演示：10 步历史按步序完整返回",
              rv.get("step_order_complete") is True
              and [h["step"] for h in rd.get("history_order", [])] == list(range(1, 11)),
              json.dumps(rv, ensure_ascii=False)[:300])
        check("归档演示：K=2 -> 常驻 2 步(9,10)/归档 8 步(1..8)",
              rd.get("retention", {}).get("resident_steps") == 2
              and rd.get("retention", {}).get("archived_steps") == 8
              and rd.get("retention", {}).get("resident_step_numbers") == [9, 10]
              and rd.get("retention", {}).get("archived_step_numbers") == list(range(1, 9)),
              str(rd.get("retention")))
        check("归档演示：64 可读 = 内存 16 + 归档 48，计数一致",
              rv.get("counts_consistent") is True
              and rd.get("evaluation", {}).get("sample_provenance", {}).get(
                  "resident_in_memory") == 16
              and rd.get("evaluation", {}).get("sample_provenance", {}).get(
                  "loaded_from_archive") == 48,
              json.dumps(rd.get("evaluation", {}).get("sample_provenance"), ensure_ascii=False))
        check("归档演示：与全常驻参照权重/逐样本概率完全一致（diff=0）",
              pc.get("weights_identical") is True
              and pc.get("weights_max_abs_diff") == 0.0
              and pc.get("probability_max_abs_diff") == 0.0
              and pc.get("archived_feature_full_precision_roundtrip_exact") is True
              and pc.get("confusion_identical") is True,
              json.dumps(pc, ensure_ascii=False)[:500])
        check("归档演示：8 个归档文件索引含 sha256 与字节数",
              len(rd.get("archive_files", [])) == 8
              and all(f.get("sha256") and f.get("bytes", 0) > 0 for f in rd["archive_files"]),
              str(rd.get("archive_files")[:1]))

        r = client.post("/demo/archive-retry")
        check("POST /demo/archive-retry -> 200",
              r.status_code == 200, f"{r.status_code} {r.text[:300]}")
        av = r.json().get("verification", {}) if r.status_code == 200 else {}
        for key in (
            "archive_failure_raised", "failure_reason_reported",
            "weights_unchanged_after_archive_failure",
            "cursors_unchanged_after_archive_failure",
            "step_count_unchanged_after_archive_failure",
            "committed_history_and_archive_index_unchanged",
            "no_partial_archive_file_left", "one_shot_archive_fault_consumed",
            "retry_used_same_pre_step_weights_and_windows",
            "step1_archived_after_retry", "final_status_completed",
            "final_history_complete_order",
        ):
            check(f"归档重试演示 verification.{key} == True", av.get(key) is True,
                  f"value={av.get(key)!r}")

        # 手工长会话：请求级 retention_steps=3（覆盖启动默认 3 同值，这里显式传）
        r = client.post("/sessions", json={
            "manifests": long_manifests, "batch_cap": 4,
            "learning_rate": 1.0, "retention_steps": 3, "name": "http-long-retention",
        })
        check("POST /sessions 带 retention_steps=3 -> 200 且回显",
              r.status_code == 200 and r.json().get("retention", {}).get("retention_steps") == 3,
              f"{r.status_code} {r.text[:300]}")
        asid = r.json()["session_id"]

        r = client.post(f"/sessions/{asid}/run", json={"max_steps": 50})
        check("长会话 POST /run -> 200 completed 且 step=10",
              r.status_code == 200 and r.json().get("completed") is True
              and r.json()["session"]["step"] == 10, f"{r.status_code} {r.text[:300]}")
        run_body = r.json()
        s = run_body["session"]
        check("/run 会话体：K=3 -> resident[8,9,10]=3 / archived[1..7]=7，历史按序带 storage",
              s["retention"]["resident_steps"] == 3
              and s["retention"]["archived_steps"] == 7
              and s["retention"]["resident_step_numbers"] == [8, 9, 10]
              and s["retention"]["archived_step_numbers"] == list(range(1, 8))
              and [h["step"] for h in s["history"]] == list(range(1, 11))
              and [h["storage"] for h in s["history"]] == ["archive"] * 7 + ["memory"] * 3,
              str(s["retention"]))
        prov = run_body["evaluation"].get("sample_provenance", {})
        check("/run 回代：64 样本 = 内存 20（步8-10）+ 归档 44，无重复",
              run_body["evaluation"]["n_readable_samples"] == 64
              and prov.get("resident_in_memory") == 20
              and prov.get("loaded_from_archive") == 44
              and prov.get("duplicate_count") == 0, str(prov))

        r = client.get(f"/sessions/{asid}")
        gs = r.json() if r.status_code == 200 else {}
        check("GET 长会话 -> 200：10 完整步 + 16 条坏图明细（跨归档合并）",
              r.status_code == 200 and len(gs.get("history", [])) == 10
              and len(gs.get("unreadable", [])) == 16
              and gs.get("totals", {}).get("valid_samples") == 64,
              f"{r.status_code} {r.text[:200]}")

        r = client.post(f"/sessions/{asid}/evaluate")
        check("POST /sessions/{id}/evaluate -> 200 且 64 样本",
              r.status_code == 200 and r.json().get("evaluation", {}).get(
                  "n_readable_samples") == 64, f"{r.status_code} {r.text[:200]}")

        # 归档故障 HTTP 409 -> 步前状态 -> 重试 200
        short_manifests = [
            {"name": m["name"], "entries": m["entries"][:12]} for m in long_manifests
        ]
        r = client.post("/sessions", json={
            "manifests": short_manifests, "batch_cap": 4,
            "retention_steps": 2, "name": "http-archive-fail",
        })
        check("创建 3 步短会话（12 条/工位，K=2）-> 200",
              r.status_code == 200, f"{r.status_code} {r.text[:300]}")
        afid = r.json()["session_id"]
        client.post(f"/sessions/{afid}/steps")
        r = client.post(f"/sessions/{afid}/steps")
        check("短会话前两步提交 -> step=2",
              r.status_code == 200 and r.json().get("step") == 2, f"{r.status_code} {r.text[:200]}")

        r = client.post(f"/sessions/{afid}/archive-faults",
                        json={"at_attempt": 3, "reason": "selftest http 归档卷故障"})
        check("POST /archive-faults 武装 attempt=3 -> 200",
              r.status_code == 200 and r.json().get("archive_fault", {}).get(
                  "at_attempt") == 3, f"{r.status_code} {r.text[:300]}")

        r = client.post(f"/sessions/{afid}/steps")
        check("归档故障步 -> 409 archive_write_failed 且带原因/归档路径",
              r.status_code == 409
              and r.json()["detail"].get("error") == "archive_write_failed"
              and bool(r.json()["detail"].get("reason"))
              and r.json()["detail"].get("archive_path", "").endswith("step_000001.json"),
              f"{r.status_code} {r.text[:400]}")
        d409 = r.json()["detail"]
        check("409 session_state 停步前：step=2、游标[8,8]、常驻2/归档0",
              d409["session_state"].get("step") == 2
              and [c["position"] for c in d409["session_state"]["cursors"]] == [8, 8]
              and d409["session_state"]["retention"]["resident_steps"] == 2
              and d409["session_state"]["retention"]["archived_steps"] == 0,
              str(d409.get("session_state", {}).get("retention")))

        r = client.get(f"/sessions/{afid}")
        check("409 后 GET：step=2、status=interrupted",
              r.status_code == 200 and r.json().get("step") == 2
              and r.json().get("status") == "interrupted", r.text[:200])

        r = client.post(f"/sessions/{afid}/steps")
        check("恢复后重试原步 -> 200 step=3 且窗口起点 [8,8]",
              r.status_code == 200 and r.json().get("step") == 3
              and [s["cursor_before"] for s in r.json().get("stations", [])] == [8, 8],
              f"{r.status_code} {r.text[:300]}")

        r = client.get(f"/sessions/{afid}")
        g = r.json() if r.status_code == 200 else {}
        check("重试后：归档 [1]、常驻 [2,3]、会话 completed",
              g.get("retention", {}).get("archived_step_numbers") == [1]
              and g.get("retention", {}).get("resident_step_numbers") == [2, 3]
              and g.get("status") == "completed", str(g.get("retention")))

        r = client.post(f"/sessions/{afid}/evaluate")
        check("重试会话 /evaluate：20 样本 = 内存 12 + 归档 8",
              r.status_code == 200
              and r.json()["evaluation"]["n_readable_samples"] == 20
              and r.json()["evaluation"]["sample_provenance"]["resident_in_memory"] == 12
              and r.json()["evaluation"]["sample_provenance"]["loaded_from_archive"] == 8,
              r.text[:300])

        r = client.delete(f"/sessions/{afid}/archive-faults")
        check("DELETE /archive-faults -> 200 cleared",
              r.status_code == 200 and r.json().get("cleared") is True, r.text[:200])
        r = client.post(f"/sessions/{afid}/archive-faults", json={"at_attempt": 1})
        check("对已完成会话武装归档故障 -> 400", r.status_code == 400, r.text[:200])

        # 默认归档根（自测临时数据目录/archive）应有真实 JSON 落盘
        default_archive_root = Path(_DATA_DIR) / "archive"
        archived_json = list(default_archive_root.rglob("step_*.json"))
        check("默认归档卷目录下确有 step_*.json 落盘（HTTP 链路）",
              len(archived_json) >= 10,
              f"count={len(archived_json)} root={default_archive_root}")

    # ------------------------------------------------------------------
    # 5) 归档留存引擎级：窗口摘除、全精度合并、真实卷故障+恢复、故障注入、/run 协议
    # ------------------------------------------------------------------
    print("\n[5] 归档留存引擎级（独立归档目录 + 真实文件系统故障）")
    engine_arch_root = Path(tempfile.mkdtemp(prefix="sealqc-arch-engine-"))
    engine_store = ArchiveStore(engine_arch_root)
    spec_long_engine = ensure_scenario(_DATA_DIR, "long_archive")
    # Session 构造器接收已校验的 ManifestIn 对象（与 create_session 同一类型）
    long_manifests_engine = SessionCreate(
        manifests=spec_long_engine["manifests"], batch_cap=4
    ).manifests

    sess = Session(
        manifests=long_manifests_engine, batch_cap=4, learning_rate=1.0,
        retention_steps=2, archive_store=engine_store, name="selftest-archive-engine",
    )
    for _ in range(10):
        execute_step(sess)
    check("引擎长会话跑完 10 步且 completed",
          sess.step == 10 and sess.status == "completed",
          f"step={sess.step} status={sess.status}")
    check("内存只常驻最近 2 个完整步 [9,10]（旧步重明细已摘除）",
          [r.step for r in sess.history] == [9, 10]
          and len(sess.sample_log) == 16 and len(sess.unreadable_log) == 0,
          f"history={[r.step for r in sess.history]} sample_log={len(sess.sample_log)} "
          f"unread_log={len(sess.unreadable_log)}")
    check("归档索引为 [1..8] 且含 sha256/字节数",
          [i.step for i in sess.archived_index] == list(range(1, 9))
          and all(i.sha256 and i.bytes > 0 for i in sess.archived_index),
          str([(i.step, i.bytes) for i in sess.archived_index]))
    engine_files = sorted(engine_store.session_dir(sess.id).glob("step_*.json"))
    check("归档目录物理存在 8 个 step_*.json", len(engine_files) == 8,
          f"{len(engine_files)} files under {engine_store.session_dir(sess.id)}")

    sd = sess.to_dict()
    check("Session.to_dict 合并历史 10 条按序，storage=8 archive + 2 memory",
          [h["step"] for h in sd["history"]] == list(range(1, 11))
          and [h["storage"] for h in sd["history"]] == ["archive"] * 8 + ["memory"] * 2,
          str([(h["step"], h["storage"]) for h in sd["history"]]))
    check("累计总数 64 可读 / 16 坏图，常驻 16 / 归档 48",
          sd["totals"]["valid_samples"] == 64
          and sd["totals"]["unreadable_images"] == 16
          and sd["totals"]["valid_samples_resident"] == 16
          and sd["totals"]["valid_samples_archived"] == 48,
          str(sd["totals"]))
    check("合并后的坏图明细 16 条且均为 la_ 长场景文件",
          len(sd["unreadable"]) == 16
          and all(u["filename"].startswith("la_") for u in sd["unreadable"]),
          str([u["filename"] for u in sd["unreadable"]][:6]))

    ev5 = evaluate_session(sess)
    check("引擎回代：64 样本、16 内存 + 48 归档、零重复、准确率 >= 0.9",
          ev5 is not None and ev5["n_readable_samples"] == 64
          and ev5["sample_provenance"]["resident_in_memory"] == 16
          and ev5["sample_provenance"]["loaded_from_archive"] == 48
          and ev5["sample_provenance"]["duplicate_count"] == 0
          and ev5["accuracy"] >= 0.9,
          f"acc={ev5 and ev5['accuracy']} prov={ev5 and ev5['sample_provenance']}")

    rec1 = step_record_from_archive_dict(engine_store.read_step(sess.id, 1))
    check("归档第 1 步可全精度重建：step=1 且两工位共 8 个可读样本",
          rec1.step == 1 and sum(len(st.samples) for st in rec1.stations) == 8
          and all(s.z_mean == (s.gray_mean - 128) / 64 for st in rec1.stations for s in st.samples),
          "")

    # 参照会话：K=1000 全常驻，与归档会话逐位比对权重/概率
    ref_sess = Session(
        manifests=long_manifests_engine, batch_cap=4, learning_rate=1.0,
        retention_steps=1000, archive_store=engine_store, name="selftest-archive-ref",
    )
    for _ in range(10):
        execute_step(ref_sess)
    check("归档会话与全常驻参照权重完全相同",
          weights_to_dict(sess.weights) == weights_to_dict(ref_sess.weights), "")
    sa = sess.all_committed_samples()
    sr = ref_sess.all_committed_samples()
    pa = predict_proba(sess.weights, np.array([[x.z_mean, x.z_var] for x in sa]))
    pr = predict_proba(ref_sess.weights, np.array([[x.z_mean, x.z_var] for x in sr]))
    check("归档+内存样本序列与参照同序，回代概率位级相同（max diff = 0）",
          len(sa) == len(sr) == 64
          and max(abs(float(a) - float(b)) for a, b in zip(pa, pr)) == 0.0, "")

    # 真实文件系统故障：归档根路径被一个普通文件占位（mkdir 报 NotADirectory/Exists）
    block_dir = Path(tempfile.mkdtemp(prefix="sealqc-block-"))
    blocker = block_dir / "blocker_file"
    blocker.write_text("I am a regular file blocking the archive directory.\n", encoding="utf-8")
    bad_store = ArchiveStore(root=blocker / "archive")
    sbad = Session(
        manifests=long_manifests_engine, batch_cap=4, learning_rate=1.0,
        retention_steps=2, archive_store=bad_store, name="selftest-real-fs-failure",
    )
    execute_step(sbad)
    execute_step(sbad)
    w2_snapshot = weights_to_dict(sbad.weights)
    raised_fs: Optional[ArchiveWriteError] = None
    try:
        execute_step(sbad)
    except ArchiveWriteError as exc:
        raised_fs = exc
    check("真实归档卷故障（路径被普通文件占用）抛 ArchiveWriteError 且原因含 OS 错误",
          raised_fs is not None and bool(raised_fs.reason)
          and "blocker_file" in raised_fs.path,
          str(raised_fs))
    check("真实故障后：step=2、游标[8,8]、权重=W2、常驻历史[1,2]、归档索引空",
          sbad.step == 2 and sbad.cursor == [8, 8]
          and weights_to_dict(sbad.weights) == w2_snapshot
          and [r.step for r in sbad.history] == [1, 2]
          and sbad.archived_index == [],
          f"step={sbad.step} cursor={sbad.cursor} hist={[r.step for r in sbad.history]}")
    check("失败后未留下归档目录/临时文件",
          not (blocker / "archive").exists() and list(block_dir.iterdir()) == [blocker],
          str(list(block_dir.iterdir())))

    # 恢复写入：移除占位文件 -> 重试同一原步 -> 成功归档 -> 跑完
    blocker.unlink()
    retry_rec = execute_step(sbad)
    check("卷写入恢复后重试原步成功：step=3、窗口起点[8,8]",
          retry_rec.step == 3
          and [st.cursor_before for st in retry_rec.stations] == [8, 8], "")
    check("恢复重试后第 1 步归档文件落盘且索引=[1]",
          [i.step for i in sbad.archived_index] == [1]
          and bad_store.step_file(sbad.id, 1).is_file(), "")
    while sbad.status != "completed":
        execute_step(sbad)
    check("故障恢复会话跑完全程：10 步 completed、归档 8 步",
          sbad.step == 10 and sbad.status == "completed"
          and len(sbad.archived_index) == 8,
          f"step={sbad.step} status={sbad.status} arch={len(sbad.archived_index)}")

    # 故障注入 + run_until_done 的结构化归档失败/恢复
    srun = Session(
        manifests=long_manifests_engine, batch_cap=4, learning_rate=1.0,
        retention_steps=2, archive_store=engine_store, name="selftest-run-archive-fail",
    )
    arm_archive_fault(srun, at_attempt=3, reason="selftest run 链路归档故障")
    res_fail = run_until_done(srun, max_steps=50)
    check("/run 链路遇归档失败：archive_failed=True、停在 step=2、执行了 2 步",
          res_fail["archive_failed"] is True and res_fail["completed"] is False
          and res_fail["steps_executed"] == 2 and srun.step == 2
          and res_fail["archive_failure"]["error"] == "archive_write_failed",
          json.dumps(res_fail, ensure_ascii=False)[:300])
    res_ok = run_until_done(srun, max_steps=50)
    check("再次 /run（重试原步）跑完全程 10 步",
          res_ok["completed"] is True and srun.step == 10,
          json.dumps(res_ok, ensure_ascii=False)[:200])

    # 引擎级故障注入与武装校验
    sinj = Session(
        manifests=long_manifests_engine, batch_cap=4, learning_rate=1.0,
        retention_steps=2, archive_store=engine_store, name="selftest-archive-inject",
    )
    execute_step(sinj)
    execute_step(sinj)
    fv = arm_archive_fault(sinj, at_attempt=3, reason="selftest 归档注入")
    check("arm_archive_fault 武装 attempt=3 且未触发",
          fv["at_attempt"] == 3 and fv["fired"] is False, str(fv))
    raised_inj: Optional[ArchiveWriteError] = None
    try:
        execute_step(sinj)
    except ArchiveWriteError as exc:
        raised_inj = exc
    check("注入归档故障抛 ArchiveWriteError 且原因上报",
          raised_inj is not None and "注入" in raised_inj.reason, str(raised_inj))
    check("注入故障后状态步前且一次性故障已消耗",
          sinj.step == 2 and sinj.cursor == [8, 8]
          and sinj.archive_fault is not None and sinj.archive_fault["fired"] is True
          and sinj.archived_index == [], "")
    inj_retry = execute_step(sinj)
    check("注入故障重试成功 step=3 且归档 [1]",
          inj_retry.step == 3 and [i.step for i in sinj.archived_index] == [1], "")
    try:
        arm_archive_fault(sinj, at_attempt=1)
        check("对已过去的 at_attempt 武装归档故障 -> ValueError", False, "未抛异常")
    except ValueError:
        check("对已过去的 at_attempt 武装归档故障 -> ValueError", True)

    return _summary(passed, failures)


def _summary(passed: int, failures: list[tuple[str, str]]) -> int:
    print("\n" + "=" * 72)
    if failures:
        print(f"自测未通过：{passed} passed, {len(failures)} failed")
        for name, detail in failures:
            print(f"  - {name} :: {detail}")
        return 1
    print(f"自测全部通过：{passed} 项检查 OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
