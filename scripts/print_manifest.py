#!/usr/bin/env python3
"""打印某个内置场景的 SessionCreate 请求体（路径前缀按服务运行环境替换）。

归档演练 scripts/archive_walkthrough.sh 与 /docs 手工演练用它生成清单 JSON，
保证文件名/标签与 app/samples.py 中的确定性计划一致。

用法：
    python scripts/print_manifest.py long_archive --prefix /data
    python scripts/print_manifest.py long_archive --prefix "$PWD/data" \
        --limit-per-station 12 --retention-steps 2 --out /tmp/manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 允许从仓库根目录或任意 cwd 直接运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.samples import SCENARIO_PLANS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="打印内置场景的 SessionCreate 请求体")
    parser.add_argument("scenario", choices=sorted(SCENARIO_PLANS.keys()))
    parser.add_argument(
        "--prefix",
        default="/data",
        help="服务进程可见的数据根前缀：Docker 内为 /data；本机 uvicorn 为仓库 ./data 的绝对路径",
    )
    parser.add_argument("--cap", type=int, default=4, help="batch_cap（默认 4）")
    parser.add_argument("--lr", type=float, default=1.0, help="learning_rate（默认 1.0）")
    parser.add_argument(
        "--retention-steps",
        type=int,
        default=None,
        help="按会话覆盖内存保留步数；省略则用服务启动配置 SEAL_QC_RETENTION_STEPS",
    )
    parser.add_argument(
        "--limit-per-station",
        type=int,
        default=None,
        help="每工位只取计划前 N 条（缩短失败重试运行）",
    )
    parser.add_argument("--name", default=None, help="会话备注名")
    parser.add_argument("--out", default=None, help="写入文件；默认打印到 stdout")
    args = parser.parse_args()

    manifests = []
    for station_key in ("station_a", "station_b"):
        plan = SCENARIO_PLANS[args.scenario][station_key]
        if args.limit_per_station is not None:
            plan = plan[: max(1, args.limit_per_station)]
        entries = [
            {
                "path": f"{args.prefix.rstrip('/')}/samples/{args.scenario}/{station_key}/{filename}",
                "label": label,
            }
            for filename, _kind, label in plan
        ]
        manifests.append(
            {"name": f"{args.scenario}-{station_key}", "entries": entries}
        )

    body = {
        "name": args.name or f"{args.scenario}-manifest",
        "batch_cap": args.cap,
        "learning_rate": args.lr,
        "manifests": manifests,
    }
    if args.retention_steps is not None:
        body["retention_steps"] = args.retention_steps

    text = json.dumps(body, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        per_station = len(manifests[0]["entries"])
        print(
            f"[print_manifest] scenario={args.scenario} prefix={args.prefix} "
            f"entries/station={per_station} -> {args.out}",
            file=sys.stderr,
        )
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
