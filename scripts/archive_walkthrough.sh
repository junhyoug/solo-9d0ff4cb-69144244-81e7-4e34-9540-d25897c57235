#!/usr/bin/env bash
# 归档留存端到端演练（对任意正在运行的服务：Docker Compose 或本机 uvicorn）。
#
# 流程：
#   1) POST /demo/retention-archive          一键 10 步长批：归档/常驻计数、完整历史、原精度回代核对
#   1b) 列出宿主机归档卷上的 step_*.json      （可选 ARCHIVE_HOST_DIR）
#   2) print_manifest 生成 10 步长清单（不覆盖保留步数 -> 用服务启动配置）
#      POST /sessions -> POST /run -> GET 历史/计数 -> POST /evaluate
#   3) 12 条/工位的 3 步短会话 + retention_steps=2：
#      武装第 3 步归档故障 -> POST /steps 期望 409 archive_write_failed
#      -> GET 确认状态停步前 -> 再 POST /steps 重试原步 200 -> 归档计数/回代
#
# 用法（Docker Compose，容器内数据前缀 /data，宿主机归档目录 ./data/archive）：
#   BASE_URL=http://localhost:8000 DATA_PREFIX=/data \
#   ARCHIVE_HOST_DIR=./data/archive bash scripts/archive_walkthrough.sh
#
# 本机直接跑 uvicorn 时：
#   PYTHONPATH=/tmp/sealqc-pylibs \
#   BASE_URL=http://127.0.0.1:8000 DATA_PREFIX=$PWD/data \
#   ARCHIVE_HOST_DIR=$PWD/data/archive bash scripts/archive_walkthrough.sh
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
DATA_PREFIX="${DATA_PREFIX:-/data}"
ARCHIVE_HOST_DIR="${ARCHIVE_HOST_DIR:-}"
PY="${PYTHON:-python3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

say() { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }

say "0) 健康检查与启动配置"
curl -fsS "$BASE_URL/health" | "$PY" -m json.tool

say "1) 一键长批归档演示 POST /demo/retention-archive"
curl -fsS -X POST "$BASE_URL/demo/retention-archive" -o /tmp/sealqc_arch_demo.json
"$PY" - <<'PYEOF'
import json
d = json.load(open("/tmp/sealqc_arch_demo.json"))
print("session:", d["session_id"], "| reference:", d["reference_session_id"])
print("config:", json.dumps(d["config"], ensure_ascii=False))
print("腾位时间线（仅打印发生归档的步）:")
for t in d["run_timeline"]:
    if t["newly_archived_steps"]:
        print("  step", t["step"], "-> archived", t["newly_archived_steps"],
              t["new_archive_files"], "| resident/archived =",
              t["resident_steps_after_commit"], "/", t["archived_steps_after_commit"])
r = d["retention"]
print("retention:", {k: r[k] for k in (
    "retention_steps", "resident_steps", "archived_steps",
    "resident_step_numbers", "archived_step_numbers", "archive_bytes")})
print("history storage:", [(h["step"], h["storage"], h["total_valid"]) for h in d["history_order"]])
print("reconciliation:", json.dumps(d["reconciliation"], ensure_ascii=False, indent=2))
pc = d["precision_check"]
print("precision_check:", json.dumps(pc, ensure_ascii=False, indent=2))
ev = d["evaluation"]
print("evaluation:", ev["n_readable_samples"], "acc=", ev["accuracy"],
      ev["confusion"], ev["sample_provenance"])
assert d["reconciliation"]["step_order_complete"] is True
assert d["reconciliation"]["counts_consistent"] is True
assert pc["weights_identical"] is True, pc
assert pc["probabilities_identical_within_float64"] is True, pc
assert pc["archived_feature_full_precision_roundtrip_exact"] is True, pc
assert ev["sample_provenance"]["total_readable_samples"] == 64
print(">>> 归档演示核对全部通过：计数一致、权重/概率与全常驻参照一致")
PYEOF

if [ -n "$ARCHIVE_HOST_DIR" ] && [ -d "$ARCHIVE_HOST_DIR" ]; then
  say "1b) 宿主机归档卷文件核对：$ARCHIVE_HOST_DIR"
  echo "step_*.json 文件总数（所有会话）: $(find "$ARCHIVE_HOST_DIR" -name 'step_*.json' | wc -l)"
  find "$ARCHIVE_HOST_DIR" -name 'step_*.json' | sort | head -12
else
  echo "（跳过宿主机归档目录核对：ARCHIVE_HOST_DIR 未设置或不存在）"
fi

say "2) 手工长会话：生成 10 步清单（前缀=$DATA_PREFIX，保留步数跟随服务启动配置）"
"$PY" "$REPO_ROOT/scripts/print_manifest.py" long_archive \
  --prefix "$DATA_PREFIX" --cap 4 --out /tmp/sealqc_long_manifest.json
curl -fsS -X POST "$BASE_URL/sessions" -H 'Content-Type: application/json' \
  --data @/tmp/sealqc_long_manifest.json -o /tmp/sealqc_long_created.json
SID=$("$PY" -c 'import json;print(json.load(open("/tmp/sealqc_long_created.json"))["session_id"])')
K=$("$PY" -c 'import json;print(json.load(open("/tmp/sealqc_long_created.json"))["retention"]["retention_steps"])')
echo "session_id=$SID 服务端生效保留步数 K=$K"

say "2b) POST /run 连续执行到完成（10 步）"
curl -fsS -X POST "$BASE_URL/sessions/$SID/run" -H 'Content-Type: application/json' \
  -d '{"max_steps": 50}' -o /tmp/sealqc_long_run.json
"$PY" - <<'PYEOF'
import json
d = json.load(open("/tmp/sealqc_long_run.json"))
print("completed:", d["completed"], "| steps_executed:", d["steps_executed"],
      "| archive_failed:", d.get("archive_failed"))
s = d["session"]
print("step:", s["step"], "status:", s["status"])
print("retention:", {k: s["retention"][k] for k in (
    "retention_steps", "resident_steps", "archived_steps")})
print("history:", [(h["step"], h["storage"], h["total_valid"]) for h in s["history"]])
ev = d["evaluation"]
print("evaluation:", ev["n_readable_samples"], "acc=", ev["accuracy"],
      ev["confusion"], ev["sample_provenance"])
assert d["completed"] is True
assert s["step"] == 10 and len(s["history"]) == 10
assert [h["step"] for h in s["history"]] == list(range(1, 11))
assert ev["sample_provenance"]["total_readable_samples"] == 64
assert ev["sample_provenance"]["resident_in_memory"] + ev["sample_provenance"]["loaded_from_archive"] == 64
print(">>> /run 回代：归档+内存 64 张可读样本各计一次")
PYEOF

say "2c) GET /sessions/$SID （完整步序记录 + 常驻/归档步数）"
curl -fsS "$BASE_URL/sessions/$SID" -o /tmp/sealqc_long_get.json
"$PY" - <<'PYEOF'
import json
d = json.load(open("/tmp/sealqc_long_get.json"))
r = d["retention"]
print("resident:", r["resident_steps"], r["resident_step_numbers"])
print("archived:", r["archived_steps"], r["archived_step_numbers"])
print("archived files:", r["archived_files"])
print("top-level unreadable details:", len(d["unreadable"]))
assert len(d["history"]) == 10 and len(d["unreadable"]) == 16
print(">>> GET 返回 10 个完整步记录与 16 条坏图明细（跨内存+归档合并）")
PYEOF

say "2d) POST /sessions/$SID/evaluate （事后重新回代）"
curl -fsS -X POST "$BASE_URL/sessions/$SID/evaluate" -o /tmp/sealqc_long_eval.json
"$PY" -c 'import json;d=json.load(open("/tmp/sealqc_long_eval.json"));e=d["evaluation"];print("n=",e["n_readable_samples"],"acc=",e["accuracy"],"confusion=",e["confusion"]);print("provenance=",e["sample_provenance"])'

say "3) 归档失败 -> 409 -> 状态停步前 -> 重试原步（12 条/工位 = 3 步，K=2）"
"$PY" "$REPO_ROOT/scripts/print_manifest.py" long_archive \
  --prefix "$DATA_PREFIX" --cap 4 --limit-per-station 12 --retention-steps 2 \
  --out /tmp/sealqc_archfail_manifest.json
curl -fsS -X POST "$BASE_URL/sessions" -H 'Content-Type: application/json' \
  --data @/tmp/sealqc_archfail_manifest.json -o /tmp/sealqc_af_created.json
AF_SID=$("$PY" -c 'import json;print(json.load(open("/tmp/sealqc_af_created.json"))["session_id"])')
echo "archive-fail session=$AF_SID"

curl -fsS -X POST "$BASE_URL/sessions/$AF_SID/steps" -o /dev/null
curl -fsS -X POST "$BASE_URL/sessions/$AF_SID/steps" -o /tmp/sealqc_af_step2.json
"$PY" -c 'import json;d=json.load(open("/tmp/sealqc_af_step2.json"));print("step2 committed:",d["step"],"cursors after=",[s["cursor_after"] for s in d["stations"]])'

curl -fsS -X POST "$BASE_URL/sessions/$AF_SID/archive-faults" \
  -H 'Content-Type: application/json' \
  -d '{"at_attempt":3,"reason":"archive_walkthrough 注入：模拟本地卷写入失败","fire_once":true}' \
  | "$PY" -m json.tool

say "3b) 第 3 步尝试（腾位归档第 1 步）-> 期望 HTTP 409 archive_write_failed"
set +e
curl -sS -o /tmp/sealqc_af_409.json -w "HTTP %{http_code}\n" \
  -X POST "$BASE_URL/sessions/$AF_SID/steps"
set -e
"$PY" - <<'PYEOF'
import json
d = json.load(open("/tmp/sealqc_af_409.json"))["detail"]
print("error:", d["error"], "| archiving_step:", d.get("archiving_step"))
print("reason:", d.get("reason"))
print("archive_path:", d.get("archive_path"))
st = d["session_state"]
r = st["retention"]
print("步前状态 -> step:", st["step"],
      "cursors:", [c["position"] for c in st["cursors"]],
      "| resident:", r["resident_steps"], r["resident_step_numbers"],
      "| archived:", r["archived_steps"])
assert d["error"] == "archive_write_failed"
assert st["step"] == 2
assert [c["position"] for c in st["cursors"]] == [8, 8]
assert r["resident_steps"] == 2 and r["archived_steps"] == 0
print(">>> 归档失败响应包含原因/路径，权重、游标、步数与历史停在步前")
PYEOF

say "3c) GET 再确认会话仍停在步前"
curl -fsS "$BASE_URL/sessions/$AF_SID" -o /tmp/sealqc_af_get_before.json
"$PY" -c 'import json;d=json.load(open("/tmp/sealqc_af_get_before.json"));r=d["retention"];print("step=",d["step"],"status=",d["status"],"resident/archived=",r["resident_steps"],"/",r["archived_steps"])'

say "3d) 故障一次性已消耗（=写入已恢复），重试同一原步 -> 期望 200 step=3"
curl -fsS -X POST "$BASE_URL/sessions/$AF_SID/steps" -o /tmp/sealqc_af_retry.json
"$PY" - <<'PYEOF'
import json
d = json.load(open("/tmp/sealqc_af_retry.json"))
print("retry committed step:", d["step"],
      "weights_before:", {k: round(v, 6) for k, v in d["weights_before"].items()})
print("windows before:", [s["cursor_before"] for s in d["stations"]],
      "after:", [s["cursor_after"] for s in d["stations"]])
assert d["step"] == 3
assert [s["cursor_before"] for s in d["stations"]] == [8, 8]
print(">>> 重试从同一权重 W2 与同一窗口 [8:12] 出发并提交")
PYEOF
curl -fsS "$BASE_URL/sessions/$AF_SID" -o /tmp/sealqc_af_get_after.json
"$PY" - <<'PYEOF'
import json
d = json.load(open("/tmp/sealqc_af_get_after.json"))
r = d["retention"]
print("after retry -> step=", d["step"], "status=", d["status"])
print("resident:", r["resident_steps"], r["resident_step_numbers"])
print("archived:", r["archived_steps"], r["archived_step_numbers"], r["archived_files"])
assert r["archived_step_numbers"] == [1] and r["resident_step_numbers"] == [2, 3]
PYEOF
curl -fsS -X POST "$BASE_URL/sessions/$AF_SID/evaluate" -o /tmp/sealqc_af_eval.json
"$PY" -c 'import json;d=json.load(open("/tmp/sealqc_af_eval.json"));e=d["evaluation"];print("retry session evaluate:",e["n_readable_samples"],"samples, acc=",e["accuracy"],"provenance=",e["sample_provenance"])'

say "归档演练全部通过。Swagger UI: $BASE_URL/docs （标签：内置样例 / 训练会话 / 归档留存）"
