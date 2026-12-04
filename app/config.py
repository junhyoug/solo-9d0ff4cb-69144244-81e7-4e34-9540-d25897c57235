"""运行配置：全部可通过环境变量覆盖（Docker Compose 已注入）。"""

from __future__ import annotations

import os
from pathlib import Path


def _env_str(key: str, default: str) -> str:
    value = os.environ.get(key)
    return value if value not in (None, "") else default


def _env_int(key: str, default: int) -> int:
    try:
        return int(_env_str(key, str(default)))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(_env_str(key, str(default)))
    except ValueError:
        return default


# 内置样例与运行期生成 PNG 的根目录（容器内为 /data，本地默认为仓库 ./data）
DATA_DIR: Path = Path(_env_str("SEAL_QC_DATA_DIR", str(Path.cwd() / "data")))

HOST: str = _env_str("SEAL_QC_HOST", "0.0.0.0")
PORT: int = _env_int("SEAL_QC_PORT", 8000)

# 每个工位每步默认最多读取的清单条目数（坏图也占一个取样位置）
DEFAULT_BATCH_CAP: int = _env_int("SEAL_QC_BATCH_CAP", 4)
# 默认学习率（特征已做固定尺度变换，1.0 适合内置样例的少量更新步）
DEFAULT_LEARNING_RATE: float = _env_float("SEAL_QC_LR", 1.0)
# run 接口的安全上限，防止清单异常导致死循环
DEFAULT_MAX_STEPS: int = _env_int("SEAL_QC_MAX_STEPS", 1000)

# 内置场景使用的学习率 / 批次上限（保证少量步数内收敛、结果可复现）
DEMO_BATCH_CAP = 4
DEMO_LEARNING_RATE = 1.0

# 每个会话在进程内存里只常驻“最近 N 个已提交步”的样本与坏图明细；
# 更早的完整步记录在腾位时原子写入本地卷（ARCHIVE_DIR），查询/回代时再按步序合并。
# 启动时通过环境变量配置（Docker Compose 已注入 SEAL_QC_RETENTION_STEPS）。
RETENTION_STEPS: int = max(1, _env_int("SEAL_QC_RETENTION_STEPS", 3))

# 旧步明细的归档根目录（本地卷）。默认放在数据目录下的 archive/：
# Compose 中 ./data  bind 挂载到 /data，故容器内默认即 /data/archive，
# 也可用 SEAL_QC_ARCHIVE_DIR 指向独立命名卷（如 /var/lib/sealqc/archive）。
ARCHIVE_DIR: Path = Path(
    _env_str("SEAL_QC_ARCHIVE_DIR", str(DATA_DIR / "archive"))
)

# 归档文件格式版本（全精度 JSON，float 经 repr 往返，保证回代精度不损失）
ARCHIVE_FORMAT_VERSION = "sealqc-step-archive/v1"
