"""FastAPI 入口：两份有序本地 PNG 清单 → 双工位并行逻辑回归训练。

启动（本地）：
    PYTHONPATH=/tmp/pylibs python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
或 Docker Compose：
    docker compose up --build
然后打开 http://localhost:8000/docs 试跑内置样例。
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from . import __version__, config
from .demo import (
    run_archive_failure_retry_demo,
    run_bad_images_demo,
    run_interrupt_retry_demo,
    run_retention_archive_demo,
    scenarios_catalog,
)
from .engine import (
    ArchiveWriteError,
    SessionCompleted,
    SessionNotFound,
    StationInterrupted,
    arm_archive_fault,
    arm_fault,
    clear_archive_fault,
    clear_fault,
    create_session,
    evaluate_session,
    execute_step,
    get_session,
    list_sessions,
    run_until_done,
)
from .schemas import (
    ArchiveFaultIn,
    ArmFaultRequest,
    InterruptRequest,
    RunRequest,
    SessionCreate,
)

TAGS = [
    {"name": "系统", "description": "健康检查与元信息"},
    {"name": "内置样例", "description": "在 /docs 一键试跑坏图处理、中断重试与归档留存/归档失败重试"},
    {"name": "训练会话", "description": "接收两份有序 PNG 清单，逐步执行双工位同步训练；查询返回内存+归档的完整步序记录"},
    {"name": "中断注入", "description": "手工注入工位中断，验证步前状态保留与原步重试"},
    {"name": "归档留存", "description": "配置/武装归档写入故障；旧步明细按保留步数落本地卷，失败可重试原步"},
]

app = FastAPI(
    title="封口质检双工位训练服务",
    version=__version__,
    description=(
        "接收**两份有序的本地 PNG 清单**（每张图标为完好/破损），两个 CPU 工位各读一份，"
        "以灰度均值与方差为特征并行训练同一个逻辑回归模型。\n\n"
        "每步两边从同一份权重出发、按相同上限各取一批，梯度按**两批有效样本总数**平均；"
        "两批都没有有效样本时只推进取样位置；任一工位中断时权重与两边游标停在步前，可重试原步。\n\n"
        "**长批归档留存**：每个会话内存只常驻最近 `SEAL_QC_RETENTION_STEPS` 步（启动可配，默认 3）"
        "的样本与坏图明细，更早的已提交步以全精度 JSON 原子归档到本地卷 "
        "`SEAL_QC_ARCHIVE_DIR`（默认 `<DATA_DIR>/archive`，Compose 中为 `/data/archive`）；"
        "`GET /sessions/{id}` 仍按步序返回完整记录并给出常驻/归档步数；`/run` 回代在"
        "“归档 + 内存”全部可读样本上按原 float64 精度计算、每个样本恰计一次。"
        "腾位归档写失败时本步不提交（409 `archive_write_failed`），恢复写入后重试同一原步。\n\n"
        "建议从 `/docs` 下方的 **内置样例** 按钮开始：\n"
        "1. `POST /demo/bad-images` —— 坏图文件名回传 + 各步有效样本数 + 权重；\n"
        "2. `POST /demo/interrupt-retry` —— 中断回滚核对 + 重试成功；\n"
        "3. `POST /demo/retention-archive` —— 10 步长批越过保留上限，归档计数 + 历史 + 原精度回代核对；\n"
        "4. `POST /demo/archive-retry` —— 归档写失败回滚 + 重试成功。"
    ),
    openapi_tags=TAGS,
)


# ---------------------------------------------------------------------------
# 系统
# ---------------------------------------------------------------------------


@app.get("/", tags=["系统"], summary="服务入口信息")
def root() -> Dict[str, Any]:
    return {
        "service": "seal-qc-dual-station-trainer",
        "version": __version__,
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health",
        "scenarios": "/demo/scenarios",
        "data_dir": str(config.DATA_DIR),
        "archive_dir": str(config.ARCHIVE_DIR),
        "retention_steps_default": config.RETENTION_STEPS,
        "default_batch_cap": config.DEFAULT_BATCH_CAP,
        "default_learning_rate": config.DEFAULT_LEARNING_RATE,
    }


@app.get("/health", tags=["系统"], summary="健康检查")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "data_dir": str(config.DATA_DIR),
        "archive_dir": str(config.ARCHIVE_DIR),
        "retention_steps": config.RETENTION_STEPS,
    }


@app.get("/meta", tags=["系统"], summary="模型与标签约定")
def meta() -> Dict[str, Any]:
    return {
        "model": "logistic_regression",
        "features": ["gray_mean", "gray_variance"],
        "weight_order": ["w_mean", "w_var", "bias"],
        "feature_transform": {
            "z_mean": "(gray_mean - 128) / 64",
            "z_var": "gray_variance / 512",
            "note": "固定尺度变换，两个工位与所有步共用同一特征空间",
        },
        "labels": {"0": "intact/完好", "1": "broken/破损"},
        "gradient_rule": "g = (grad_sum_station_a + grad_sum_station_b) / (valid_a + valid_b)",
        "step_atomicity": "任一工位中断或腾位归档写失败 → 权重/步数/两边游标/已提交历史保持步前；重试同一 attempt",
        "retention_archive": {
            "retention_steps_env": "SEAL_QC_RETENTION_STEPS",
            "retention_steps_default": config.RETENTION_STEPS,
            "archive_dir_env": "SEAL_QC_ARCHIVE_DIR",
            "archive_dir": str(config.ARCHIVE_DIR),
            "archive_layout": "<archive_dir>/<session_id>/step_XXXXXX.json",
            "precision": "归档为全精度 JSON（float repr 往返）；回代合并内存+归档样本，每样本恰好一次",
        },
    }


# ---------------------------------------------------------------------------
# 内置样例
# ---------------------------------------------------------------------------


@app.get("/demo/scenarios", tags=["内置样例"], summary="列出内置场景")
def demo_scenarios() -> Dict[str, Any]:
    return {"scenarios": scenarios_catalog()}


@app.post(
    "/demo/bad-images",
    tags=["内置样例"],
    summary="一键试跑：内置坏图样例",
    description=(
        "自动生成（幂等）`bad_images` 场景 PNG 并跑完全部 4 步。"
        "返回所有读不出的图的**文件名与原因**、每步两工位有效样本数、"
        "权重前后变化、零有效步处理与最终回代准确率。无需请求体。"
    ),
)
def demo_bad_images() -> Dict[str, Any]:
    return run_bad_images_demo()


@app.post(
    "/demo/interrupt-retry",
    tags=["内置样例"],
    summary="一键试跑：工位中断 → 回滚 → 重试",
    description=(
        "自动生成 `interrupt_retry` 场景，在第 2 次步尝试对工位 B 注入一次性中断。"
        "报告包含失败尝试、回滚前后权重/游标比对、重试原步的窗口一致性校验与完整时间线。"
        "无需请求体。"
    ),
)
def demo_interrupt_retry() -> Dict[str, Any]:
    return run_interrupt_retry_demo()


@app.post(
    "/demo/retention-archive",
    tags=["内置样例"],
    summary="一键试跑：10 步长批越过保留上限 → 旧步归档本地卷 → 完整历史 + 原精度回代核对",
    description=(
        "自动生成 `long_archive` 场景（两工位各 40 条 PNG、含 16 张坏图，batch_cap=4 共 10 步），"
        "以 `retention_steps=2` 跑完全程：第 1..8 步明细归档到本地卷、第 9..10 步常驻内存；"
        "返回每步腾位时间线、常驻/归档步数、按步序的历史 storage 标记、归档文件清单、"
        "样本计数核对（内存 16 + 归档 48 = 64 张可读，各计一次），"
        "以及与“全常驻参照会话”的权重/逐样本回代概率精度比对。无需请求体。"
    ),
)
def demo_retention_archive() -> Dict[str, Any]:
    return run_retention_archive_demo()


@app.post(
    "/demo/archive-retry",
    tags=["内置样例"],
    summary="一键试跑：归档写失败 → 状态停步前并报原因 → 重试原步成功",
    description=(
        "在长批场景第 3 步腾位归档第 1 步时注入一次性归档写入故障：引擎返回归档失败，"
        "权重、两边游标、步数、常驻历史与归档索引全部停在步前；一次性故障消耗后重试同一原步"
        "（同一权重 W2、同一窗口起点 [8,8]），归档成功并跑完全部 10 步。"
        "报告含 timeline 与 verification 核对块。无需请求体。"
    ),
)
def demo_archive_retry() -> Dict[str, Any]:
    return run_archive_failure_retry_demo()


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------


_CREATE_EXAMPLES = {
    "两份清单（容器内内置样例路径）": {
        "summary": "两份有序 PNG 清单，标签 intact/broken",
        "value": {
            "name": "我的封口质检会话",
            "batch_cap": 4,
            "learning_rate": 1.0,
            "manifests": [
                {
                    "name": "station_a",
                    "entries": [
                        {"path": "/data/samples/bad_images/station_a/a_intact_01.png", "label": "intact"},
                        {"path": "/data/samples/bad_images/station_a/a_broken_01.png", "label": "broken"},
                        {"path": "/data/samples/bad_images/station_a/a_unread_notpng_01.png", "label": "broken"}
                    ],
                },
                {
                    "name": "station_b",
                    "entries": [
                        {"path": "/data/samples/bad_images/station_b/b_intact_01.png", "label": "完好"},
                        {"path": "/data/samples/bad_images/station_b/b_broken_01.png", "label": "破损"},
                        {"path": "/data/samples/bad_images/station_b/b_unread_trunc_01.png", "label": "破损"}
                    ],
                },
            ],
        },
    },
    "创建时预置第2步工位B中断": {
        "summary": "配合 POST /steps 手动演练中断重试",
        "value": {
            "batch_cap": 4,
            "learning_rate": 1.0,
            "fault": {"station": 1, "at_attempt": 2, "reason": "手工演练：工位B第2步中断", "fire_once": True},
            "manifests": [
                {"name": "station_a", "entries": [
                    {"path": "/data/samples/interrupt_retry/station_a/ir_a_intact_01.png", "label": "intact"},
                    {"path": "/data/samples/interrupt_retry/station_a/ir_a_broken_01.png", "label": "broken"}
                ]},
                {"name": "station_b", "entries": [
                    {"path": "/data/samples/interrupt_retry/station_b/ir_b_intact_01.png", "label": "intact"},
                    {"path": "/data/samples/interrupt_retry/station_b/ir_b_broken_01.png", "label": "broken"}
                ]},
            ],
        },
    },
    "长批归档留存（12条/工位=3步，retention=2）": {
        "summary": "超过保留上限：第3步归档第1步；随后 GET 看计数、/evaluate 看合并回代",
        "value": {
            "name": "手工归档演练",
            "batch_cap": 4,
            "learning_rate": 1.0,
            "retention_steps": 2,
            "manifests": [
                {"name": "station_a", "entries": [
                    {"path": "/data/samples/long_archive/station_a/la_a_01_intact.png", "label": "intact"},
                    {"path": "/data/samples/long_archive/station_a/la_a_02_intact.png", "label": "完好"},
                    {"path": "/data/samples/long_archive/station_a/la_a_03_broken.png", "label": "broken"},
                    {"path": "/data/samples/long_archive/station_a/la_a_04_intact.png", "label": "intact"},
                    {"path": "/data/samples/long_archive/station_a/la_a_05_broken.png", "label": "broken"},
                    {"path": "/data/samples/long_archive/station_a/la_a_06_notpng.png", "label": "broken"},
                    {"path": "/data/samples/long_archive/station_a/la_a_07_broken.png", "label": "破损"},
                    {"path": "/data/samples/long_archive/station_a/la_a_08_trunc.png", "label": "intact"},
                    {"path": "/data/samples/long_archive/station_a/la_a_09_intact.png", "label": "完好"},
                    {"path": "/data/samples/long_archive/station_a/la_a_10_broken.png", "label": "broken"},
                    {"path": "/data/samples/long_archive/station_a/la_a_11_intact.png", "label": "intact"},
                    {"path": "/data/samples/long_archive/station_a/la_a_12_broken.png", "label": "破损"}
                ]},
                {"name": "station_b", "entries": [
                    {"path": "/data/samples/long_archive/station_b/la_b_01_intact.png", "label": "intact"},
                    {"path": "/data/samples/long_archive/station_b/la_b_02_intact.png", "label": "完好"},
                    {"path": "/data/samples/long_archive/station_b/la_b_03_broken.png", "label": "broken"},
                    {"path": "/data/samples/long_archive/station_b/la_b_04_intact.png", "label": "intact"},
                    {"path": "/data/samples/long_archive/station_b/la_b_05_broken.png", "label": "broken"},
                    {"path": "/data/samples/long_archive/station_b/la_b_06_notpng.png", "label": "broken"},
                    {"path": "/data/samples/long_archive/station_b/la_b_07_broken.png", "label": "破损"},
                    {"path": "/data/samples/long_archive/station_b/la_b_08_trunc.png", "label": "intact"},
                    {"path": "/data/samples/long_archive/station_b/la_b_09_intact.png", "label": "完好"},
                    {"path": "/data/samples/long_archive/station_b/la_b_10_broken.png", "label": "broken"},
                    {"path": "/data/samples/long_archive/station_b/la_b_11_intact.png", "label": "intact"},
                    {"path": "/data/samples/long_archive/station_b/la_b_12_broken.png", "label": "破损"}
                ]},
            ],
        },
    },
}


@app.post(
    "/sessions",
    tags=["训练会话"],
    summary="创建训练会话（提交两份有序本地 PNG 清单）",
    openapi_extra={"requestBody": {"content": {"application/json": {"examples": _CREATE_EXAMPLES}}}},
)
def create_training_session(req: SessionCreate) -> Dict[str, Any]:
    session = create_session(req)
    return session.to_dict(include_history=False)


@app.get("/sessions", tags=["训练会话"], summary="列出所有会话（摘要）")
def list_training_sessions() -> Dict[str, Any]:
    return {"sessions": list_sessions(), "count": len(list_sessions())}


@app.get("/sessions/{session_id}", tags=["训练会话"], summary="查看会话完整状态（权重/游标/各步记录/坏图）")
def get_training_session(session_id: str) -> Dict[str, Any]:
    try:
        session = get_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail={"error": "session_not_found", "session_id": session_id}) from exc
    return session.to_dict()


@app.post(
    "/sessions/{session_id}/steps",
    tags=["训练会话"],
    summary="执行一个同步训练步（两工位并行各取一批；腾位归档失败同样步前回滚）",
    responses={
        200: {"description": "步已提交，返回权重前后、梯度、各工位有效样本数与坏图明细"},
        409: {"description": "工位中断、归档写入失败或会话已完成；失败时状态停在步前，可重试本接口"},
        404: {"description": "会话不存在"},
    },
)
def run_one_step(session_id: str) -> Dict[str, Any]:
    try:
        session = get_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail={"error": "session_not_found", "session_id": session_id}) from exc

    try:
        record = execute_step(session)
    except StationInterrupted as exc:
        # 步级原子性：引擎已回滚（实际从未修改提交状态），这里返回 409 与步前状态
        raise HTTPException(
            status_code=409,
            detail={
                "error": "station_interrupted",
                "message": str(exc),
                "station": exc.station,
                "attempt_step": exc.attempt,
                "reason": exc.reason,
                "processed_before_interrupt": exc.processed,
                "session_state": session.to_dict(include_history=False),
                "retry": f"状态未提交：直接再次 POST /sessions/{session_id}/steps 即可重试第 {exc.attempt} 步原批次",
            },
        ) from exc
    except ArchiveWriteError as exc:
        # 归档是本步提交的前置阶段：归档失败时引擎未做任何状态切换
        raise HTTPException(
            status_code=409,
            detail={
                "error": "archive_write_failed",
                "message": str(exc),
                "attempt_step": session.step + 1,
                "archiving_step": exc.step,
                "reason": exc.reason,
                "archive_path": exc.path,
                "session_state": session.to_dict(include_history=False),
                "retry": (
                    f"归档卷写入未恢复前本步未提交；恢复写入后直接再次 "
                    f"POST /sessions/{session_id}/steps 重试第 {session.step + 1} 步原批次"
                ),
            },
        ) from exc
    except SessionCompleted as exc:
        raise HTTPException(
            status_code=409,
            detail={"error": "session_completed", "message": str(exc),
                    "session_id": session_id,
                    "hint": "两份清单均已取样完毕；可创建新会话或查看 GET /sessions/{id}"},
        ) from exc

    return record.to_dict()


@app.post("/sessions/{session_id}/run", tags=["训练会话"], summary="连续执行多步直到清单耗尽或达到上限")
def run_steps(session_id: str, req: RunRequest) -> Dict[str, Any]:
    try:
        session = get_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail={"error": "session_not_found", "session_id": session_id}) from exc

    result = run_until_done(session, max_steps=req.max_steps)
    return {
        **result,
        "session": session.to_dict(),
        "evaluation": evaluate_session(session),
    }


@app.post(
    "/sessions/{session_id}/evaluate",
    tags=["训练会话"],
    summary="用当前权重在全部已提交可读样本（内存常驻 + 本地归档）上重新回代",
    description=(
        "不执行训练步；按步序合并内存最近步与归档卷中的旧步样本，"
        "以原始 float64 特征计算准确率/混淆矩阵与误分类明细，"
        "并返回 sample_provenance（内存/归档各多少条、是否重复计数）。"
    ),
)
def evaluate_training_session(session_id: str) -> Dict[str, Any]:
    try:
        session = get_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail={"error": "session_not_found", "session_id": session_id}) from exc
    return {
        "session_id": session_id,
        "step": session.step,
        "weights": session.to_dict(include_history=False)["weights"],
        "retention": session.retention_summary(),
        "evaluation": evaluate_session(session),
    }


# ---------------------------------------------------------------------------
# 中断注入
# ---------------------------------------------------------------------------


@app.post(
    "/sessions/{session_id}/faults",
    tags=["中断注入"],
    summary="为下一次（或指定）步尝试武装一次性工位中断",
    responses={400: {"description": "参数/状态不允许注入"}, 404: {"description": "会话不存在"}},
)
def arm_session_fault(session_id: str, req: ArmFaultRequest) -> Dict[str, Any]:
    try:
        session = get_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail={"error": "session_not_found", "session_id": session_id}) from exc
    try:
        fault = arm_fault(
            session,
            station=req.station,
            at_attempt=req.at_attempt,
            reason=req.reason,
            fire_once=req.fire_once,
        )
    except (ValueError, SessionCompleted) as exc:
        raise HTTPException(status_code=400, detail={"error": "cannot_arm_fault", "message": str(exc)}) from exc
    return {"armed": True, "fault": fault, "session": session.to_dict(include_history=False)}


@app.delete("/sessions/{session_id}/faults", tags=["中断注入"], summary="清除已武装的中断")
def disarm_session_fault(session_id: str) -> Dict[str, Any]:
    try:
        session = get_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail={"error": "session_not_found", "session_id": session_id}) from exc
    clear_fault(session)
    return {"cleared": True, "session_id": session_id}


@app.post(
    "/sessions/{session_id}/interrupt",
    tags=["中断注入"],
    summary="模拟某工位在下一次步尝试中中断（便捷接口，等价于武装下一步故障）",
)
def interrupt_session(session_id: str, req: InterruptRequest | None = None) -> Dict[str, Any]:
    req = req or InterruptRequest()
    try:
        session = get_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail={"error": "session_not_found", "session_id": session_id}) from exc
    try:
        fault = arm_fault(
            session,
            station=req.station if req.station is not None else 1,
            at_attempt=None,
            reason=req.reason,
            fire_once=True,
        )
    except (ValueError, SessionCompleted) as exc:
        raise HTTPException(status_code=400, detail={"error": "cannot_interrupt", "message": str(exc)}) from exc
    return {"interrupt_armed": True, "fault": fault,
            "next_hint": f"现在调用 POST /sessions/{session_id}/steps 会在工位 {fault['station']} 中断；"
                         f"返回 409 后再次调用同一接口即可重试原步"}


# ---------------------------------------------------------------------------
# 归档留存故障注入（归档写失败 → 步前回滚 → 重试）
# ---------------------------------------------------------------------------


@app.post(
    "/sessions/{session_id}/archive-faults",
    tags=["归档留存"],
    summary="武装一次归档写入故障（在指定步尝试的腾位归档阶段触发）",
    responses={400: {"description": "参数/状态不允许注入"}, 404: {"description": "会话不存在"}},
)
def arm_archive_fault_route(session_id: str, req: ArchiveFaultIn) -> Dict[str, Any]:
    try:
        session = get_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail={"error": "session_not_found", "session_id": session_id}) from exc
    try:
        fault = arm_archive_fault(
            session,
            at_attempt=req.at_attempt,
            reason=req.reason,
            fire_once=req.fire_once,
        )
    except (ValueError, SessionCompleted) as exc:
        raise HTTPException(status_code=400, detail={"error": "cannot_arm_archive_fault", "message": str(exc)}) from exc
    return {
        "armed": True,
        "archive_fault": fault,
        "hint": (
            f"故障将在第 {fault['at_attempt']} 次步尝试的腾位归档阶段触发（该步需归档旧步时）；"
            "触发后 POST /steps 返回 409 archive_write_failed，状态停步前；"
            "一次性故障消耗后再次 POST /steps 重试同一原步即可"
        ),
        "session": session.to_dict(include_history=False),
    }


@app.delete(
    "/sessions/{session_id}/archive-faults",
    tags=["归档留存"],
    summary="清除已武装的归档写入故障",
)
def disarm_archive_fault_route(session_id: str) -> Dict[str, Any]:
    try:
        session = get_session(session_id)
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail={"error": "session_not_found", "session_id": session_id}) from exc
    clear_archive_fault(session)
    return {"cleared": True, "session_id": session_id}


# 统一的 500 兜底，避免异常细节之外的裸连接错误
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Any, exc: Exception) -> JSONResponse:  # pragma: no cover
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "type": type(exc).__name__, "message": str(exc)},
    )
