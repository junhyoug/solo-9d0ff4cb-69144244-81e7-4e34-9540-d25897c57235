"""训练引擎：双工位同步并行步 + 步级原子性 + 中断回滚/重试 + 旧步归档留存。

关键协议（与需求逐条对应）：

1. 一个会话持有两份有序清单，分别绑定工位 0/1（两个 CPU 工位）。
2. 每一步开始时拍摄同一份权重 ``W0`` 与两边取样位置 ``cursor``；
   两个工位在线程池中**并行**读取各自清单、各取不超过 ``batch_cap`` 条。
3. 每个工位只在本地计算“在 W0 下的梯度求和 + 有效样本数”；
   协调器把两边梯度和相加后除以**两批有效样本总数**，得到平均梯度并更新一次权重。
4. 某一步两批有效样本总数为 0 时，权重不变，仅把两边游标推进到本窗口末尾。
5. 任一一工位抛出 ``StationInterrupted``（故障注入或外部中断）时，本步不提交：
   权重、步数、两边游标全部保持在步前；故障为一次性时重试同一原步即可成功。
6. **内存留存与归档**：每个会话只在内存常驻最近 ``retention_steps`` 个已提交步的
   样本/坏图明细（启动配置 ``SEAL_QC_RETENTION_STEPS``，请求也可按会话覆盖）；
   更早的步在新步提交前先以全精度 JSON 原子写入本地卷（``ArchiveStore``），
   随后才从内存历史/累计明细中摘除，仅保留轻量归档索引。
7. **归档失败同样走步级原子协议**：腾位归档是提交的第一阶段，归档写失败抛
   ``ArchiveWriteError`` 时权重、两边游标、步数与已提交历史（含归档索引）全部
   停在步前，并上报原因与路径；恢复卷写入后重试同一原步，归档按步号幂等重写。
8. 查询（``Session.to_dict``）按步序合并磁盘归档与内存常驻记录，返回完整明细，
   并给出常驻/归档步数；回代评估（``evaluate_session``）在“内存样本 + 归档样本”
   的并集上按原 float64 精度计算，归档步与常驻步互不重叠，每个可读样本恰好计一次。
"""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from . import config
from .archive import (
    ArchiveStore,
    ArchiveWriteError,
    ArchivedStepInfo,
    get_default_archive_store,
)
from .labels import label_name, label_name_zh
from .model import (
    INITIAL_WEIGHTS,
    bce_loss,
    gradient_sum,
    predict_proba,
    transform_features,
    weights_to_dict,
)
from .imaging import UnreadableImageError, read_gray_features
from .schemas import ArchiveFaultIn, FaultIn, SessionCreate

# ---------------------------------------------------------------------------
# 异常与记录
# ---------------------------------------------------------------------------


class StationInterrupted(Exception):
    """某个工位在步处理过程中中断（故障注入 / 外部信号）。"""

    def __init__(self, station: int, attempt: int, reason: str, processed: int = 0):
        self.station = station
        self.attempt = attempt
        self.reason = reason
        self.processed = processed
        super().__init__(
            f"工位 {station} 在第 {attempt} 次步尝试中断：{reason}（已处理 {processed} 条，"
            f"本步未提交，权重与取样位置停在步前，可重试原步）"
        )


class SessionNotFound(KeyError):
    pass


class SessionCompleted(RuntimeError):
    pass


@dataclass
class UnreadableRecord:
    station: int
    path: str
    reason: str
    label: int
    step: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "station": self.station,
            "path": self.path,
            "filename": self.path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1],
            "reason": self.reason,
            "label": self.label,
            "label_name": label_name(self.label),
            "label_name_zh": label_name_zh(self.label),
            "step": self.step,
        }


@dataclass
class SampleRecord:
    station: int
    path: str
    label: int
    gray_mean: float
    gray_variance: float
    z_mean: float
    z_var: float
    step: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "station": self.station,
            "path": self.path,
            "filename": self.path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1],
            "label": self.label,
            "label_name": label_name(self.label),
            "label_name_zh": label_name_zh(self.label),
            "gray_mean": round(self.gray_mean, 6),
            "gray_variance": round(self.gray_variance, 6),
            "feature_z_mean": round(self.z_mean, 6),
            "feature_z_var": round(self.z_var, 6),
            "step": self.step,
        }


@dataclass
class StationStepResult:
    station: int
    name: str
    cursor_before: int
    cursor_after: int
    scanned: int
    valid: int
    unreadable: List[UnreadableRecord] = field(default_factory=list)
    samples: List[SampleRecord] = field(default_factory=list)
    grad_sum: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "station": self.station,
            "name": self.name,
            "cursor_before": self.cursor_before,
            "cursor_after": self.cursor_after,
            "scanned_entries": self.scanned,
            "valid_samples": self.valid,
            "unreadable_count": len(self.unreadable),
            "unreadable": [u.to_dict() for u in self.unreadable],
            "valid_sample_details": [s.to_dict() for s in self.samples],
        }


@dataclass
class StepRecord:
    step: int
    batch_cap: int
    learning_rate: float
    weights_before: Dict[str, float]
    weights_after: Dict[str, float]
    total_valid: int
    total_unreadable: int
    skipped_update: bool
    loss_before: Optional[float]
    gradient_averaged: Optional[Dict[str, float]]
    stations: List[StationStepResult]
    committed_at: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "committed": True,
            "batch_cap": self.batch_cap,
            "learning_rate": self.learning_rate,
            "weights_before": self.weights_before,
            "weights_after": self.weights_after,
            "gradient_averaged_by_total_valid": self.gradient_averaged,
            "loss_before": None if self.loss_before is None else round(self.loss_before, 8),
            "total_valid": self.total_valid,
            "total_unreadable": self.total_unreadable,
            "skipped_update": self.skipped_update,
            "stations": [s.to_dict() for s in self.stations],
            "committed_at": self.committed_at,
        }


# ---------------------------------------------------------------------------
# 归档序列化（全精度；与 API 展示用的 round(..., 6) 不同）
# ---------------------------------------------------------------------------


def sample_to_archive_dict(s: SampleRecord) -> Dict[str, Any]:
    """样本明细 -> 归档 JSON 安全 dict。

    数值字段保持原始 Python float（``json`` 序列化时用 repr，可位级往返），
    不做 6 位小数舍入，保证归档样本回代与内存样本计算精度完全一致。
    """
    return {
        "station": s.station,
        "path": s.path,
        "label": s.label,
        "gray_mean": s.gray_mean,
        "gray_variance": s.gray_variance,
        "z_mean": s.z_mean,
        "z_var": s.z_var,
        "step": s.step,
    }


def unreadable_to_archive_dict(u: UnreadableRecord) -> Dict[str, Any]:
    return {
        "station": u.station,
        "path": u.path,
        "reason": u.reason,
        "label": u.label,
        "step": u.step,
    }


def step_record_to_archive_dict(record: StepRecord) -> Dict[str, Any]:
    """把完整步记录转成归档载荷（不含只在步内使用的梯度求和 ndarray）。"""
    return {
        "step": record.step,
        "batch_cap": record.batch_cap,
        "learning_rate": record.learning_rate,
        "weights_before": dict(record.weights_before),
        "weights_after": dict(record.weights_after),
        "total_valid": record.total_valid,
        "total_unreadable": record.total_unreadable,
        "skipped_update": record.skipped_update,
        "loss_before": record.loss_before,
        "gradient_averaged": (
            dict(record.gradient_averaged) if record.gradient_averaged is not None else None
        ),
        "committed_at": record.committed_at,
        "stations": [
            {
                "station": st.station,
                "name": st.name,
                "cursor_before": st.cursor_before,
                "cursor_after": st.cursor_after,
                "scanned_entries": st.scanned,
                "valid": st.valid,
                "unreadable": [unreadable_to_archive_dict(u) for u in st.unreadable],
                "samples": [sample_to_archive_dict(s) for s in st.samples],
            }
            for st in record.stations
        ],
    }


def step_record_from_archive_dict(data: Dict[str, Any]) -> StepRecord:
    """从归档载荷重建 StepRecord（数值为全精度 float）。"""
    stations: List[StationStepResult] = []
    for sd in data.get("stations", []):
        unreadable = [
            UnreadableRecord(
                station=int(u["station"]),
                path=str(u["path"]),
                reason=str(u["reason"]),
                label=int(u["label"]),
                step=int(u["step"]),
            )
            for u in sd.get("unreadable", [])
        ]
        samples = [
            SampleRecord(
                station=int(s["station"]),
                path=str(s["path"]),
                label=int(s["label"]),
                gray_mean=float(s["gray_mean"]),
                gray_variance=float(s["gray_variance"]),
                z_mean=float(s["z_mean"]),
                z_var=float(s["z_var"]),
                step=int(s["step"]),
            )
            for s in sd.get("samples", [])
        ]
        stations.append(
            StationStepResult(
                station=int(sd["station"]),
                name=str(sd.get("name") or f"station_{sd['station']}"),
                cursor_before=int(sd["cursor_before"]),
                cursor_after=int(sd["cursor_after"]),
                scanned=int(sd.get("scanned_entries", sd.get("scanned", 0))),
                valid=int(sd["valid"]),
                unreadable=unreadable,
                samples=samples,
            )
        )
    gradient = data.get("gradient_averaged")
    return StepRecord(
        step=int(data["step"]),
        batch_cap=int(data["batch_cap"]),
        learning_rate=float(data["learning_rate"]),
        weights_before={k: float(v) for k, v in data["weights_before"].items()},
        weights_after={k: float(v) for k, v in data["weights_after"].items()},
        total_valid=int(data["total_valid"]),
        total_unreadable=int(data["total_unreadable"]),
        skipped_update=bool(data["skipped_update"]),
        loss_before=(float(data["loss_before"]) if data.get("loss_before") is not None else None),
        gradient_averaged=(
            {k: float(v) for k, v in gradient.items()} if gradient else None
        ),
        stations=stations,
        committed_at=float(data["committed_at"]),
    )


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------


class Session:
    """一个训练会话：两份清单、一份共享权重、两边游标、步历史。"""

    def __init__(
        self,
        manifests: List[Any],
        batch_cap: int,
        learning_rate: float,
        fault: Optional[FaultIn] = None,
        name: Optional[str] = None,
        retention_steps: Optional[int] = None,
        archive_store: Optional[ArchiveStore] = None,
        archive_fault: Optional[ArchiveFaultIn] = None,
    ):
        if len(manifests) != 2:
            raise ValueError("一个会话必须恰好包含两份清单")
        self.id = uuid.uuid4().hex[:12]
        self.name = name or f"seal-qc-{self.id[:8]}"
        self.created_at = time.time()
        self.batch_cap = int(batch_cap)
        self.learning_rate = float(learning_rate)

        self.manifests: List[Dict[str, Any]] = [m.model_dump() for m in manifests]
        self.station_names: List[str] = [m.name for m in manifests]
        # entries[station] = [(path, label_code), ...]，顺序即取样顺序
        self.entries: List[List[tuple]] = [
            [(e.path, int(e.label)) for e in m.entries] for m in manifests
        ]

        # 共享的同一份逻辑回归权重 [w_mean, w_var, bias]，初始全 0
        self.weights: np.ndarray = INITIAL_WEIGHTS.copy()
        # 两边各自的取样位置（下一条待取条目下标）
        self.cursor: List[int] = [0, 0]
        # 已成功提交的步数（中断/归档失败的尝试不计数）
        self.step: int = 0
        # ready | running | interrupted | completed
        self.status: str = "ready"

        # history 只保留最近 retention_steps 个**完整**步记录（含样本/坏图明细）；
        # 更早的步已归档到本地卷，仅在 archived_index 中保留轻量索引。
        self.retention_steps: int = max(
            1, int(retention_steps if retention_steps is not None else config.RETENTION_STEPS)
        )
        self.archive: ArchiveStore = archive_store or get_default_archive_store()
        self.archived_index: List[ArchivedStepInfo] = []

        # 累计已提交计数（不随腾位摘除，供摘要/总数使用）
        self.total_valid_committed: int = 0
        self.total_unreadable_committed: int = 0

        # 以下两个日志在腾位后只保留常驻步的明细（与 self.history 对应）；
        # 全量明细通过 merged_history_records() / all_committed_*() 合并归档得到。
        self.history: List[StepRecord] = []
        self.unreadable_log: List[UnreadableRecord] = []
        self.sample_log: List[SampleRecord] = []

        self.fault: Optional[Dict[str, Any]] = self._fault_to_dict(fault)
        self.archive_fault: Optional[Dict[str, Any]] = self._archive_fault_to_dict(archive_fault)
        self.last_error: Optional[Dict[str, Any]] = None

        # 串行化同一会话的步执行；两个工位在步内用线程池并行
        self.lock = threading.RLock()

    @staticmethod
    def _fault_to_dict(fault: Optional[FaultIn]) -> Optional[Dict[str, Any]]:
        if fault is None:
            return None
        return {
            "station": fault.station,
            "at_attempt": fault.at_attempt,  # None 表示创建时按下一步解释
            "reason": fault.reason or "工位中断故障注入",
            "fire_once": fault.fire_once,
            "fired": False,
        }

    @staticmethod
    def _archive_fault_to_dict(fault: Optional[ArchiveFaultIn]) -> Optional[Dict[str, Any]]:
        if fault is None:
            return None
        return {
            "at_attempt": fault.at_attempt,  # None 时由 create_session/arm 按首次腾位解释
            "reason": fault.reason or "归档写入故障注入",
            "fire_once": fault.fire_once,
            "fired": False,
        }

    def archive_fault_view(self) -> Optional[Dict[str, Any]]:
        return dict(self.archive_fault) if self.archive_fault else None

    # -- 留存/归档视图 -------------------------------------------------------

    def retention_summary(self) -> Dict[str, Any]:
        return {
            "retention_steps": self.retention_steps,
            "archive_backend": "local_filesystem_json_full_precision_v1",
            "archive_dir": str(self.archive.root / self.id),
            "resident_steps": len(self.history),
            "archived_steps": len(self.archived_index),
            "resident_step_numbers": [r.step for r in self.history],
            "archived_step_numbers": [i.step for i in sorted(self.archived_index, key=lambda x: x.step)],
            "archived_files": [i.file_name for i in sorted(self.archived_index, key=lambda x: x.step)],
            "archive_bytes": sum(i.bytes for i in self.archived_index),
            "policy": (
                f"内存仅常驻最近 {self.retention_steps} 个已提交步的样本与坏图明细；"
                "更早的完整步以全精度 JSON 存于本地卷，查询/回代时按步序合并"
            ),
        }

    def merged_history_records(self) -> List[StepRecord]:
        """按步序返回完整历史：磁盘归档步（全精度重建）+ 内存常驻步。"""
        records: List[StepRecord] = list(self.history)
        for info in sorted(self.archived_index, key=lambda i: i.step):
            records.append(
                step_record_from_archive_dict(self.archive.read_step(self.id, info.step))
            )
        records.sort(key=lambda r: r.step)
        return records

    def all_committed_samples(self) -> List[SampleRecord]:
        """全部已提交可读样本（归档 + 常驻），按步序/工位/窗口顺序，互不重叠。"""
        samples: List[SampleRecord] = []
        for record in self.merged_history_records():
            for station_result in record.stations:
                samples.extend(station_result.samples)
        return samples

    def all_committed_unreadable(self) -> List[UnreadableRecord]:
        """全部已提交坏图明细（归档 + 常驻），按步序合并。"""
        records: List[UnreadableRecord] = []
        for record in self.merged_history_records():
            for station_result in record.stations:
                records.extend(station_result.unreadable)
        return records

    # -- 状态快照 -----------------------------------------------------------

    def core_state(self) -> Dict[str, Any]:
        """回滚核对用的核心状态：步数、权重、两边游标。"""
        return {
            "step": self.step,
            "weights": weights_to_dict(self.weights),
            "cursors": [
                {"station": i, "name": self.station_names[i], "position": self.cursor[i]}
                for i in range(2)
            ],
        }

    def fault_view(self) -> Optional[Dict[str, Any]]:
        return dict(self.fault) if self.fault else None

    def to_dict(self, include_history: bool = True) -> Dict[str, Any]:
        with self.lock:
            cursors = []
            for i in range(2):
                total = len(self.entries[i])
                pos = self.cursor[i]
                cursors.append(
                    {
                        "station": i,
                        "name": self.station_names[i],
                        "position": pos,
                        "total_entries": total,
                        "remaining": max(0, total - pos),
                    }
                )

            retention = self.retention_summary()
            if include_history:
                # 查询始终返回按步序排列的完整记录：归档步从本地卷全精度重建，
                # 常驻步直接用内存对象；每条记录标注 storage=archive/memory。
                merged = self.merged_history_records()
                resident_steps = {r.step for r in self.history}
                history_out: List[Dict[str, Any]] = []
                for record in merged:
                    item = record.to_dict()
                    item["storage"] = "memory" if record.step in resident_steps else "archive"
                    history_out.append(item)
                unreadable_out = [u.to_dict() for u in self.all_committed_unreadable()]
            else:
                history_out = []
                # 错误响应/摘要用快照时，坏图明细只含当前常驻窗口（全量以 GET 合并为准）
                unreadable_out = [u.to_dict() for u in self.unreadable_log]

            resident_valid = len(self.sample_log)
            return {
                "session_id": self.id,
                "name": self.name,
                "created_at": self.created_at,
                "status": self.status,
                "step": self.step,
                "batch_cap": self.batch_cap,
                "learning_rate": self.learning_rate,
                "weights": weights_to_dict(self.weights),
                "cursors": cursors,
                "totals": {
                    "valid_samples": self.total_valid_committed,
                    "unreadable_images": self.total_unreadable_committed,
                    "steps_committed": self.step,
                    "valid_samples_resident": resident_valid,
                    "valid_samples_archived": max(
                        0, self.total_valid_committed - resident_valid
                    ),
                },
                "retention": retention,
                "manifests": self.manifests,
                "fault": self.fault_view(),
                "archive_fault": self.archive_fault_view(),
                "last_error": self.last_error,
                "unreadable": unreadable_out,
                "history": history_out,
            }


# 进程内会话注册表（演示/单机足够；重启丢失属于已知边界）
_SESSIONS: Dict[str, Session] = {}
_REGISTRY_LOCK = threading.Lock()


def create_session(req: SessionCreate) -> Session:
    assert req.manifests is not None
    fault = req.fault
    if fault is not None and fault.at_attempt is None:
        # 创建时预置的故障默认在第 1 次步尝试触发
        fault = fault.model_copy(update={"at_attempt": 1})
    archive_fault = req.archive_fault
    if archive_fault is not None and archive_fault.at_attempt is None:
        # 归档故障只有在“需要腾位”的步才会触发：第 K+1 次尝试首次归档第 1 步
        first_eviction_attempt = (req.retention_steps or config.RETENTION_STEPS) + 1
        archive_fault = archive_fault.model_copy(
            update={"at_attempt": first_eviction_attempt}
        )
    session = Session(
        manifests=req.manifests,
        batch_cap=req.batch_cap,
        learning_rate=req.learning_rate,
        fault=fault,
        name=req.name,
        retention_steps=req.retention_steps,
        archive_fault=archive_fault,
    )
    with _REGISTRY_LOCK:
        _SESSIONS[session.id] = session
    return session


def get_session(session_id: str) -> Session:
    session = _SESSIONS.get(session_id)
    if session is None:
        raise SessionNotFound(session_id)
    return session


def list_sessions() -> List[Dict[str, Any]]:
    with _REGISTRY_LOCK:
        sessions = list(_SESSIONS.values())
    return [
        {
            "session_id": s.id,
            "name": s.name,
            "status": s.status,
            "step": s.step,
            "weights": weights_to_dict(s.weights),
            "cursors": [s.cursor[i] for i in range(2)],
            "totals": {
                "valid_samples": s.total_valid_committed,
                "unreadable_images": s.total_unreadable_committed,
                "steps_committed": s.step,
            },
            "retention": {
                "retention_steps": s.retention_steps,
                "resident_steps": len(s.history),
                "archived_steps": len(s.archived_index),
            },
            "fault": s.fault_view(),
            "archive_fault": s.archive_fault_view(),
        }
        for s in sessions
    ]


def arm_fault(
    session: Session,
    station: int,
    at_attempt: Optional[int] = None,
    reason: Optional[str] = None,
    fire_once: bool = True,
) -> Dict[str, Any]:
    if station not in (0, 1):
        raise ValueError("station 只能是 0 或 1")
    if session.status == "completed":
        raise SessionCompleted(session.id)
    if at_attempt is None:
        at_attempt = session.step + 1
    if at_attempt < session.step + 1:
        raise ValueError(
            f"at_attempt={at_attempt} 已过去：当前已提交 {session.step} 步，"
            f"最早只能在第 {session.step + 1} 次尝试触发"
        )
    # 目标工位当前必须还有条目（故障触发的窗口非空才有演示意义）
    if session.cursor[station] >= len(session.entries[station]):
        raise ValueError(f"工位 {station} 的清单已取样完毕，无法再注入中断")
    session.fault = {
        "station": station,
        "at_attempt": int(at_attempt),
        "reason": reason or f"工位 {station} 中断（API 注入）",
        "fire_once": bool(fire_once),
        "fired": False,
    }
    return session.fault_view()  # type: ignore[return-value]


def clear_fault(session: Session) -> None:
    session.fault = None


def arm_archive_fault(
    session: Session,
    at_attempt: Optional[int] = None,
    reason: Optional[str] = None,
    fire_once: bool = True,
) -> Dict[str, Any]:
    """武装一次归档写入故障（在指定步尝试的腾位归档阶段触发）。"""
    if session.status == "completed":
        raise SessionCompleted(session.id)
    if at_attempt is None:
        at_attempt = session.step + 1
    if at_attempt < session.step + 1:
        raise ValueError(
            f"at_attempt={at_attempt} 已过去：当前已提交 {session.step} 步，"
            f"最早只能在第 {session.step + 1} 次尝试触发归档故障"
        )
    session.archive_fault = {
        "at_attempt": int(at_attempt),
        "reason": reason or "归档写入故障（API 注入）",
        "fire_once": bool(fire_once),
        "fired": False,
    }
    return session.archive_fault_view()  # type: ignore[return-value]


def clear_archive_fault(session: Session) -> None:
    session.archive_fault = None


# ---------------------------------------------------------------------------
# 工位任务（线程池中并行执行）
# ---------------------------------------------------------------------------


def _run_station(session: Session, station: int, attempt: int, w0: np.ndarray) -> StationStepResult:
    """单个工位的一个步批次：取窗口 → 逐张读图提特征 → 本地梯度求和。

    本函数**不修改**会话的权重、游标、历史等提交状态；只返回结果。
    """
    name = session.station_names[station]
    entries = session.entries[station]
    cursor_before = session.cursor[station]
    cursor_after = min(len(entries), cursor_before + session.batch_cap)
    window = entries[cursor_before:cursor_after]

    unreadable: List[UnreadableRecord] = []
    samples: List[SampleRecord] = []
    grad_sum = np.zeros(3, dtype=np.float64)

    for processed, (path, label_code) in enumerate(window):
        # 故障注入：在该工位批次处理过程中触发中断
        fault = session.fault
        if (
            fault is not None
            and fault["station"] == station
            and fault["at_attempt"] == attempt
            and (not fault["fire_once"] or not fault["fired"])
        ):
            if fault["fire_once"]:
                fault["fired"] = True  # 一次性：中断事件已发生，重试不再触发
            raise StationInterrupted(
                station=station,
                attempt=attempt,
                reason=str(fault.get("reason") or "工位中断"),
                processed=processed,
            )

        try:
            feat = read_gray_features(path)
        except UnreadableImageError as exc:
            # 读不出的图：记录文件名与原因，继续处理同批其余照片
            unreadable.append(
                UnreadableRecord(
                    station=station,
                    path=exc.path,
                    reason=exc.reason,
                    label=label_code,
                    step=attempt,
                )
            )
            continue

        z = transform_features(feat.gray_mean, feat.gray_variance)
        x_row = np.array([z[0], z[1]], dtype=np.float64)
        # 两边都从同一份快照权重 W0 出发计算
        p = float(predict_proba(w0, x_row.reshape(1, 2))[0])
        error = p - float(label_code)
        grad_sum += error * np.array([z[0], z[1], 1.0], dtype=np.float64)

        samples.append(
            SampleRecord(
                station=station,
                path=feat.path,
                label=label_code,
                gray_mean=feat.gray_mean,
                gray_variance=feat.gray_variance,
                z_mean=float(z[0]),
                z_var=float(z[1]),
                step=attempt,
            )
        )

    return StationStepResult(
        station=station,
        name=name,
        cursor_before=cursor_before,
        cursor_after=cursor_after,
        scanned=len(window),
        valid=len(samples),
        unreadable=unreadable,
        samples=samples,
        grad_sum=grad_sum,
    )


def _step_loss_before(w0: np.ndarray, results: List[StationStepResult]) -> Optional[float]:
    xs: List[np.ndarray] = []
    ys: List[int] = []
    for r in results:
        for s in r.samples:
            xs.append([s.z_mean, s.z_var])
            ys.append(s.label)
    if not xs:
        return None
    return bce_loss(w0, np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64))


# ---------------------------------------------------------------------------
# 步协调器（原子提交）
# ---------------------------------------------------------------------------


def execute_step(session: Session) -> StepRecord:
    """执行一个同步步：两边并行各取一批 → 汇总梯度 → 归档腾位 → 一次提交。

    成功返回 StepRecord。以下两种情况本步都**不提交**，会话权重/步数/两边游标
    保持在步前，可重试同一原步：

    - 任一工位抛出 :class:`StationInterrupted`（读图/计算阶段中断）；
    - 腾位归档时本地卷写入失败抛 :class:`ArchiveWriteError`（归档是提交前置动作）。
    """
    with session.lock:
        if session.status == "completed":
            raise SessionCompleted(session.id)

        attempt = session.step + 1
        session.status = "running"
        w0 = session.weights.copy()  # 两边共同的步前权重快照
        cursors_before = list(session.cursor)

        # 两个 CPU 工位并行各读一份清单、各取一个相同上限的批次
        try:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="station") as pool:
                futures = [
                    pool.submit(_run_station, session, station, attempt, w0)
                    for station in range(2)
                ]
                # 按工位顺序收集；任一工位抛错都会在 shutdown(wait=True) 后传播
                results = [fut.result() for fut in futures]
        except StationInterrupted as exc:
            # —— 中断：不提交任何训练/取样状态，完整保留步前快照 ——
            session.status = "interrupted"
            session.last_error = {
                "type": "station_interrupted",
                "station": exc.station,
                "attempt_step": exc.attempt,
                "reason": exc.reason,
                "processed_before_interrupt": exc.processed,
                "state_before_step": {
                    "step": session.step,
                    "weights": weights_to_dict(w0),
                    "cursors": [
                        {"station": i, "position": cursors_before[i]} for i in range(2)
                    ],
                },
                "retry": f"POST /sessions/{session.id}/steps 重试第 {attempt} 步原批次",
            }
            raise

        # —— 两边都成功：汇总并提交 ——
        total_valid = sum(r.valid for r in results)
        total_unreadable = sum(len(r.unreadable) for r in results)
        loss_before = _step_loss_before(w0, results)

        if total_valid > 0:
            # 梯度按两批有效样本总数求平均（而非各批先平均）
            grad_sum_total = sum((r.grad_sum for r in results), start=np.zeros(3))
            grad_avg = grad_sum_total / float(total_valid)
            w1 = w0 - session.learning_rate * grad_avg
            gradient_dict = weights_to_dict(grad_avg)
            skipped_update = False
        else:
            # 两批都没有有效样本：权重不动，只推进取样位置
            w1 = w0.copy()
            grad_avg = None
            gradient_dict = None
            skipped_update = True

        # —— 腾位归档（提交事务第一阶段：先持久化将要被摘除的旧步）——
        # 本次步提交后，内存只保留最近 retention_steps 个完整步；
        # 满足 step <= attempt - K 的旧步需要先写入本地卷。
        # 归档失败（真实卷错误或故障注入）时直接抛出 ArchiveWriteError：
        # 此刻尚未修改权重/游标/步数/历史/索引，会话严格停在步前。
        evictable = [
            r for r in session.history if r.step <= attempt - session.retention_steps
        ]
        archived_now: List[ArchivedStepInfo] = []
        try:
            for old_record in evictable:
                archive_fault = session.archive_fault
                if (
                    archive_fault is not None
                    and archive_fault["at_attempt"] == attempt
                    and (
                        not archive_fault["fire_once"]
                        or not archive_fault["fired"]
                    )
                ):
                    if archive_fault["fire_once"]:
                        archive_fault["fired"] = True  # 一次性故障已消耗
                    raise ArchiveWriteError(
                        session.id,
                        old_record.step,
                        str(session.archive.step_file(session.id, old_record.step)),
                        str(archive_fault.get("reason") or "归档写入故障注入"),
                    )
                payload = step_record_to_archive_dict(old_record)
                info = session.archive.write_step(
                    session.id,
                    old_record.step,
                    payload,
                    committed_at=old_record.committed_at,
                    total_valid=old_record.total_valid,
                    total_unreadable=old_record.total_unreadable,
                )
                archived_now.append(info)
        except ArchiveWriteError as exc:
            # —— 归档失败：本步整体不提交，完整保留步前状态 ——
            session.status = "interrupted"
            session.last_error = {
                "type": "archive_write_failed",
                "attempt_step": attempt,
                "archiving_step": exc.step,
                "reason": exc.reason,
                "archive_path": exc.path,
                "state_before_step": {
                    "step": session.step,
                    "weights": weights_to_dict(w0),
                    "cursors": [
                        {"station": i, "position": cursors_before[i]} for i in range(2)
                    ],
                    "resident_history_steps": [r.step for r in session.history],
                    "archived_steps": [i.step for i in session.archived_index],
                },
                "retry": (
                    f"恢复归档卷写入后，再次 POST /sessions/{session.id}/steps "
                    f"重试第 {attempt} 步原批次（第 {exc.step} 步归档按步号幂等重写）"
                ),
            }
            raise

        # —— 构造本步记录（纯数据；stations 内的 grad_sum 不进归档/API）——
        record = StepRecord(
            step=attempt,
            batch_cap=session.batch_cap,
            learning_rate=session.learning_rate,
            weights_before=weights_to_dict(w0),
            weights_after=weights_to_dict(w1),
            total_valid=total_valid,
            total_unreadable=total_unreadable,
            skipped_update=skipped_update,
            loss_before=loss_before,
            gradient_averaged=gradient_dict,
            stations=results,
            committed_at=time.time(),
        )

        # —— 唯一的内存状态提交点：权重、两边游标、步数、累计明细一次性切换 ——
        session.weights = w1
        for i, result in enumerate(results):
            session.cursor[i] = result.cursor_after
        session.step = attempt
        for result in results:
            session.unreadable_log.extend(result.unreadable)
            session.sample_log.extend(result.samples)
        session.total_valid_committed += total_valid
        session.total_unreadable_committed += total_unreadable

        # 归档已 durable：把旧步的重明细从内存摘除，只留轻量索引
        archived_step_nos = {info.step for info in archived_now}
        if archived_step_nos:
            session.history = [
                r for r in session.history if r.step not in archived_step_nos
            ]
            session.sample_log = [
                s for s in session.sample_log if s.step not in archived_step_nos
            ]
            session.unreadable_log = [
                u for u in session.unreadable_log if u.step not in archived_step_nos
            ]
            session.archived_index.extend(archived_now)
            session.archived_index.sort(key=lambda i: i.step)

        session.history.append(record)

        remaining = any(
            session.cursor[i] < len(session.entries[i]) for i in range(2)
        )
        session.status = "ready" if remaining else "completed"
        session.last_error = None
        return record


def run_until_done(session: Session, max_steps: int = 1000) -> Dict[str, Any]:
    """连续执行步直到两份清单都取样完或达到上限。

    工位中断或归档写入失败都会立即停止并上报（对应步未提交，可重试原步）。
    """
    executed = 0
    interrupted: Optional[Dict[str, Any]] = None
    archive_failure: Optional[Dict[str, Any]] = None
    while session.status != "completed" and executed < max_steps:
        try:
            execute_step(session)
        except StationInterrupted as exc:
            interrupted = {
                "station": exc.station,
                "attempt_step": exc.attempt,
                "reason": exc.reason,
            }
            break
        except ArchiveWriteError as exc:
            archive_failure = {
                "error": "archive_write_failed",
                "attempt_step": session.step + 1,
                "archiving_step": exc.step,
                "reason": exc.reason,
                "archive_path": exc.path,
                "retry": f"恢复归档卷写入后再次 POST /sessions/{session.id}/run 或 /steps 重试原步",
            }
            break
        executed += 1
    return {
        "steps_executed": executed,
        "completed": session.status == "completed",
        "interrupted": interrupted is not None,
        "interruption": interrupted,
        "archive_failed": archive_failure is not None,
        "archive_failure": archive_failure,
        "max_steps_reached": executed >= max_steps and session.status != "completed",
    }


def evaluate_session(session: Session) -> Optional[Dict[str, Any]]:
    """用最终权重在**全部已提交可读样本**上做回代评估。

    样本集合 = 内存常驻步样本 + 本地卷归档步样本（按步序合并，两个集合的步号
    互不重叠，每个已提交可读样本恰好计一次）。特征始终是 float64 原始变换值：
    归档 JSON 以全精度保存并可位级往返，因此归档样本与内存样本走完全相同的
    计算路径，结果与“不做归档、全部常驻”的基线一致。
    """
    with session.lock:
        samples = session.all_committed_samples()
        if not samples:
            return None

        resident_samples = [
            s for record in session.history for st in record.stations for s in st.samples
        ]
        resident_keys = {(s.step, s.station, s.path) for s in resident_samples}
        # 防御性去重核对：归档步与常驻步按步号互斥，不应出现同一样本两次
        seen = set()
        for s in samples:
            key = (s.step, s.station, s.path)
            if key in seen:
                raise RuntimeError(f"回代样本重复计数: {key}")
            seen.add(key)

        x = np.array([[s.z_mean, s.z_var] for s in samples], dtype=np.float64)
        y = np.array([s.label for s in samples], dtype=np.int64)
        p = predict_proba(session.weights, x)
        pred = (p >= 0.5).astype(int)
        tp = int(np.sum((pred == 1) & (y == 1)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        errors = [
            {
                "path": s.path,
                "filename": s.path.rsplit("/", 1)[-1],
                "step": int(s.step),
                "storage": "memory" if (s.step, s.station, s.path) in resident_keys else "archive",
                "label": int(s.label),
                "predicted": int(pred[i]),
                "probability_broken": round(float(p[i]), 6),
            }
            for i, s in enumerate(samples)
            if int(pred[i]) != int(y[i])
        ]
        archived_n = len(samples) - len(resident_samples)
        return {
            "n_readable_samples": int(len(y)),
            "accuracy": round(float((pred == y).mean()), 6),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "misclassified": errors,
            "sample_provenance": {
                "counting_rule": (
                    "内存常驻步与归档步按步号互斥合并；每个已提交可读样本恰好计一次；"
                    "特征为 float64 全精度（归档 JSON repr 往返），权重为当前 float64"
                ),
                "resident_in_memory": int(len(resident_samples)),
                "loaded_from_archive": int(archived_n),
                "total_readable_samples": int(len(samples)),
                "duplicate_count": 0,
            },
        }
