"""本地卷归档存储：超出内存保留窗口的已提交步明细落盘。

目录布局（每个会话一个子目录，步号定长文件名，便于按步序检索）::

    <ARCHIVE_DIR>/<session_id>/step_000001.json
    <ARCHIVE_DIR>/<session_id>/step_000002.json
    ...

写入协议（与引擎的步提交事务配合）：

1. 先在同目录写 ``.<name>.<uuid>.tmp`` 临时文件，``flush + fsync``；
2. ``os.replace`` 原子替换为最终文件（同目录，rename 原子）；
3. fsync 目录，保证目录项落盘；
4. 任一步出现 ``OSError``（卷只读/满/路径被普通文件占用等）都清理临时文件并抛
   :class:`ArchiveWriteError`。引擎在**修改任何会话状态之前**调用归档，因此
   归档失败时权重、两边游标、步数与已提交历史全部停在步前；恢复卷写入后
   重试同一原步即可（归档文件名按步号固定，重写幂等）。

归档内容是**全精度** JSON：样本的 gray_mean/gray_variance/z_mean/z_var 与权重
都按 Python float 原样序列化（``json`` 的 float repr 可位级往返），因此回代
评估读取归档样本与读取内存样本走同一套 float64 计算，精度不变。
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from . import config

PathLike = Union[str, Path]


class ArchiveWriteError(Exception):
    """归档写入失败（本地卷不可写、空间不足、路径冲突、序列化失败等）。

    引擎把它当作“本步未提交”的信号：会话核心状态保持步前，可在恢复写入后重试。
    """

    def __init__(self, session_id: str, step: int, path: str, reason: str):
        self.session_id = session_id
        self.step = step
        self.path = path
        self.reason = reason
        super().__init__(
            f"归档写入失败（session={session_id}，归档步={step}，path={path}）：{reason}。"
            f"腾位归档是本步提交的前置动作，本步权重/两边游标/已提交历史均停在步前；"
            f"恢复归档卷写入后，重新 POST /sessions/{{id}}/steps 即可重试同一原步。"
        )


class ArchiveReadError(Exception):
    """归档文件缺失、损坏或格式版本不识别（查询合并历史时暴露）。"""

    def __init__(self, path: str, reason: str):
        self.path = path
        self.reason = reason
        super().__init__(f"读取归档记录失败（path={path}）：{reason}")


@dataclass
class ArchivedStepInfo:
    """一条已归档步的轻量索引（常驻内存的只有这些小字段，不含样本明细）。"""

    step: int
    file_name: str
    path: str
    bytes: int
    sha256: str
    committed_at: float
    archived_at: float
    total_valid: int
    total_unreadable: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "file": self.file_name,
            "path": self.path,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "committed_at": self.committed_at,
            "archived_at": self.archived_at,
            "total_valid": self.total_valid,
            "total_unreadable": self.total_unreadable,
        }


def _fsync_directory(path: Path) -> None:
    """尽力 fsync 目录（某些文件系统不支持时忽略）。"""
    try:
        flags = os.O_RDONLY
        if hasattr(os, "O_DIRECTORY"):
            flags |= os.O_DIRECTORY
        fd = os.open(str(path), flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class ArchiveStore:
    """本地文件系统归档存储；线程安全（每会话步执行另有会话锁串行化）。"""

    def __init__(self, root: PathLike):
        self.root = Path(root)

    # -- 路径 ---------------------------------------------------------------

    def session_dir(self, session_id: str) -> Path:
        # session id 由服务端生成（uuid hex）；仍校验，避免任何路径穿越
        if (
            not isinstance(session_id, str)
            or not session_id
            or "/" in session_id
            or "\\" in session_id
            or session_id in (".", "..")
            or ".." in session_id
        ):
            raise ValueError(f"非法 session_id: {session_id!r}")
        return self.root / session_id

    def step_file(self, session_id: str, step: int) -> Path:
        return self.session_dir(session_id) / f"step_{int(step):06d}.json"

    # -- 写 -----------------------------------------------------------------

    def write_step(
        self,
        session_id: str,
        step: int,
        record_payload: Dict[str, Any],
        *,
        committed_at: float = 0.0,
        total_valid: int = 0,
        total_unreadable: int = 0,
    ) -> ArchivedStepInfo:
        """把一个步的完整记录信封原子写入归档卷，返回轻量索引。

        失败时抛 :class:`ArchiveWriteError`（已清理临时文件）。
        """
        sdir = self.session_dir(session_id)
        final_path = self.step_file(session_id, step)
        tmp_path = sdir / f".step_{int(step):06d}.{uuid.uuid4().hex[:10]}.tmp"
        envelope = {
            "archive_format": config.ARCHIVE_FORMAT_VERSION,
            "session_id": session_id,
            "step": int(step),
            "archived_at": time.time(),
            "record": record_payload,
        }
        try:
            # allow_nan=False：训练特征/权重必须是有限数，NaN 不应进入归档
            data = json.dumps(
                envelope, ensure_ascii=False, allow_nan=False, indent=2
            ).encode("utf-8")
            sdir.mkdir(parents=True, exist_ok=True)
            with open(tmp_path, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, final_path)
            _fsync_directory(sdir)
        except OSError as exc:
            self._safe_unlink(tmp_path)
            raise ArchiveWriteError(
                session_id, int(step), str(final_path),
                f"{type(exc).__name__}: {exc}",
            ) from exc
        except (TypeError, ValueError) as exc:
            self._safe_unlink(tmp_path)
            raise ArchiveWriteError(
                session_id, int(step), str(final_path),
                f"归档记录 JSON 序列化失败: {type(exc).__name__}: {exc}",
            ) from exc

        digest = hashlib.sha256(data).hexdigest()
        return ArchivedStepInfo(
            step=int(step),
            file_name=final_path.name,
            path=str(final_path),
            bytes=len(data),
            sha256=digest,
            committed_at=float(committed_at or record_payload.get("committed_at", 0.0)),
            archived_at=envelope["archived_at"],
            total_valid=int(total_valid),
            total_unreadable=int(total_unreadable),
        )

    @staticmethod
    def _safe_unlink(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    # -- 读 -----------------------------------------------------------------

    def read_step(self, session_id: str, step: int) -> Dict[str, Any]:
        """读取并校验一个归档步，返回其中的 ``record`` 字典（全精度）。"""
        path = self.step_file(session_id, step)
        try:
            raw = path.read_bytes()
            envelope = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArchiveReadError(str(path), f"{type(exc).__name__}: {exc}") from exc
        if not isinstance(envelope, dict) or envelope.get("archive_format") != config.ARCHIVE_FORMAT_VERSION:
            raise ArchiveReadError(
                str(path),
                f"归档格式版本不识别: {envelope.get('archive_format') if isinstance(envelope, dict) else type(envelope).__name__}",
            )
        record = envelope.get("record")
        if not isinstance(record, dict) or int(record.get("step", -1)) != int(step):
            raise ArchiveReadError(str(path), "归档信封中的 record.step 与文件名不一致")
        return record

    def list_step_files(self, session_id: str) -> List[Path]:
        sdir = self.session_dir(session_id)
        if not sdir.is_dir():
            return []
        return sorted(sdir.glob("step_*.json"))

    def archive_bytes(self, session_id: Optional[str] = None) -> int:
        """统计归档占用字节（不传 session_id 时统计整个根目录）。"""
        root = self.session_dir(session_id) if session_id else self.root
        if not root.exists():
            return 0
        total = 0
        for p in root.rglob("*.json"):
            try:
                total += p.stat().st_size
            except OSError:
                continue
        return total


# ---------------------------------------------------------------------------
# 进程级默认存储（根目录来自 config.ARCHIVE_DIR，启动环境变量可配）
# ---------------------------------------------------------------------------

_DEFAULT_STORE: Optional[ArchiveStore] = None
_DEFAULT_STORE_LOCK = threading.Lock()


def get_default_archive_store() -> ArchiveStore:
    global _DEFAULT_STORE
    with _DEFAULT_STORE_LOCK:
        if _DEFAULT_STORE is None:
            _DEFAULT_STORE = ArchiveStore(config.ARCHIVE_DIR)
        return _DEFAULT_STORE


def reset_default_archive_store(root: Optional[PathLike] = None) -> ArchiveStore:
    """测试辅助：重置进程级默认存储（自测隔离归档目录时使用）。"""
    global _DEFAULT_STORE
    with _DEFAULT_STORE_LOCK:
        _DEFAULT_STORE = ArchiveStore(root if root is not None else config.ARCHIVE_DIR)
        return _DEFAULT_STORE
