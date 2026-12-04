# 封口质检双工位并行训练服务（FastAPI + Docker Compose）

训练一个**封口质量二分类逻辑回归模型**：接收两份**有序的本地 PNG 清单**（每张图标为
`完好 intact` 或 `破损 broken`），两个 CPU 工位各读一份清单，以 PNG 的**灰度均值与方差**
为特征，**并行训练同一个模型**。读不出来的图会把**文件名与原因**返回，同批其余照片继续训练；
任一步任一工位中断时，权重与两边取样位置都停在步前，可原样重试该步。

**长批内存留存与本地卷归档（本次新增）**：长时间跑批时，每个会话在进程内存里只常驻
**最近 N 个已提交步**的样本与坏图明细（`SEAL_QC_RETENTION_STEPS` 启动时配置，默认 3，
Compose 注入 3；创建会话也可用 `retention_steps` 按会话覆盖）；更早的完整步记录在新步提交前
以**全精度 JSON** 原子写入本地卷 `SEAL_QC_ARCHIVE_DIR`（默认 `<DATA_DIR>/archive`，
Compose 中为 `/data/archive`，随 `./data` bind 卷落到宿主机 `./data/archive`）。
`GET /sessions/{id}` 仍按步序返回**完整**记录，并给出 `retention` 常驻/归档步数与每条记录的
`storage=memory|archive` 标记；`/run` 回代在“内存样本 + 归档样本”的并集上按原 float64
精度计算，归档步与常驻步互不重叠、每个已提交可读样本**恰好计一次**。腾位归档写失败时
本步**不提交**（HTTP 409 `archive_write_failed`），原因/路径随响应返回，权重、两边游标、
步数与已提交历史（含归档索引）停在步前；恢复写入后重试同一原步即可（归档文件按步号固定、
原子替换，重写幂等）。

---

## 1. 需求 → 实现对照

| 需求 | 实现 |
| --- | --- |
| FastAPI 接收两份有序本地 PNG 清单，每张图标完好/破损 | `POST /sessions`，body 为 `manifests: [清单A, 清单B]`，条目 `{path, label}`，标签支持 `intact/broken`、`完好/破损`、`0/1` 等写法（`app/schemas.py`、`app/labels.py`） |
| 两个 CPU 工位各读一份 | 一个会话绑定两个工位；每步用 `ThreadPoolExecutor(max_workers=2)` 让两个工位**并行**读取各自清单（`app/engine.py::_run_station`） |
| 用灰度均值和方差训练同一个逻辑回归模型 | `app/imaging.py`（Pillow 转灰度 + numpy 算均值/总体方差）；`app/model.py`（2 特征 + 偏置的逻辑回归，共享一份权重 `[w_mean, w_var, bias]`） |
| 每步两边从同一份权重出发 | 步开始时拍 `W0 = session.weights.copy()`，两个工位都只在 `W0` 上算梯度 |
| 按相同上限各取一批 | 会话级 `batch_cap`（默认 4），每工位每步取 `min(cap, 剩余条目)` 条，坏图也占一个取样位置 |
| 梯度按有效样本总数平均 | 两工位各自返回梯度**求和** `g_sum_i` 与有效数 `n_i`；协调器 `g = (g_sum_A + g_sum_B) / (n_A + n_B)`，再 `W ← W - lr·g` |
| 两批都没有有效样本就只推进取样位置 | `total_valid == 0` 时权重不变、梯度为 null，两边游标仍推进到本窗口末尾，步报告 `skipped_update=true` |
| 读不出的图返回文件名，其余继续 | 单图读取异常被工位捕获，写入 `unreadable[{station,path,filename,reason,...}]`，同窗口继续；会话级累计 + 每步明细 |
| 任一工位中断，权重和两边位置停在步前，可重试原步 | 步的所有状态变更只在两工位都成功后于唯一提交点发生；`StationInterrupted` 抛出时不提交，返回 `409` + 步前状态；一次性故障自动解除，再次 `POST /sessions/{id}/steps` 重试同一 `attempt`、同一窗口 |
| Docker Compose 启动，从 /docs 试跑内置坏图和中断样例 | `Dockerfile` + `docker-compose.yml`；`POST /demo/bad-images`、`POST /demo/interrupt-retry` 一键编排；`http://localhost:8000/docs` |
| 查看权重与各步有效样本数 | 每个步报告含 `weights_before/after`、`gradient_averaged_by_total_valid`、`total_valid`、`station_valid_counts`；`GET /sessions/{id}` 含完整历史 |
| **内存只常驻最近 N 步的样本/坏图明细，N 启动可配** | `app/config.py` 读 `SEAL_QC_RETENTION_STEPS`（默认 3，≥1 兜底）；`Session.retention_steps`；腾位后旧步的 `StepRecord`/`sample_log`/`unreadable_log` 重明细从内存摘除，只留 `ArchivedStepInfo` 轻索引（`app/engine.py`、`app/archive.py`） |
| **更早的已提交明细存到本地卷** | `app/archive.py::ArchiveStore`：`<ARCHIVE_DIR>/<session_id>/step_XXXXXX.json`，临时文件+`fsync`+`os.replace`+目录 fsync 原子写，信封带格式版本/sha256/字节数；Compose 设 `SEAL_QC_ARCHIVE_DIR=/data/archive`（在 `./data` bind 卷内） |
| **查询仍按步序返回完整记录，并显示常驻/归档步数** | `Session.to_dict()` 合并磁盘归档（全精度重建）与内存常驻记录、按步排序，每条加 `storage`；`retention` 块含 `resident_steps/archived_steps/resident_step_numbers/archived_step_numbers/archived_files/archive_dir`；`GET /sessions` 摘要也带计数 |
| **/run 回代用原精度，归档与内存可读样本各计一次** | 归档 JSON 不做 6 位舍入（float `repr` 往返）；`evaluate_session` 在 `all_committed_samples()`（归档+常驻）上用原 float64 特征/权重计算，带 `sample_provenance`（内存数/归档数/重复计数=0）与重复键防御；新演示与全常驻参照会话逐位比对权重与概率（实测 max diff = 0） |
| **腾位归档写失败 → 报因、状态停步前、恢复后重试原步** | 归档是步提交事务的第一阶段：`execute_step` 在任何状态变更前归档旧步；`ArchiveWriteError`（真实 OSError 或 `POST /sessions/{id}/archive-faults` 一次性注入）→ 路由 409 `archive_write_failed` 含 `reason/archive_path/session_state`；`/run` 结果带 `archive_failed`；故障一次性消耗/卷恢复后再调 `/steps` 或 `/run` 重试同一 attempt、同一窗口，归档幂等重写 |
| **/docs 试跑超过保留上限并查看历史与回代** | 新增长场景 `long_archive`（两工位各 40 条、10 步、16 张坏图）与两个一键端点 `POST /demo/retention-archive`、`POST /demo/archive-retry`；命令行 `scripts/archive_walkthrough.sh`；辅助 `scripts/print_manifest.py` |

## 2. 快速开始（Docker Compose，推荐）

```bash
docker compose up --build
```

容器启动时入口脚本会幂等生成内置 PNG 样例到 `/data/samples/`（compose 把宿主机
`./data` 挂载到 `/data`，生成的图片在宿主机 `./data/samples` 下也能直接查看）。

然后打开：

- **Swagger UI（试跑主入口）**：http://localhost:8000/docs
- ReDoc：http://localhost:8000/redoc
- 健康检查：http://localhost:8000/health

停止：`docker compose down`（样例与镜像保留；加 `-v` 删命名卷，本项目用的是 bind 挂载）。

> 留存策略已在 compose 中配置：`SEAL_QC_RETENTION_STEPS=3`（每会话内存常驻最近 3 步）、
> `SEAL_QC_ARCHIVE_DIR=/data/archive`（旧步全精度 JSON 归档到宿主机 `./data/archive`）。
> 想在 `/docs` 立刻看到“超过上限”的效果，直接点 `POST /demo/retention-archive`
> （10 步、演示用 K=2），完整演练见 3.4 节。

> 若 8000 端口被占用，可改 `docker-compose.yml` 端口映射，或本机直接运行（见第 5 节）。

## 3. 在 /docs 里试跑内置样例

### 3.1 坏图处理（一键）

在 `/docs` 找到标签 **「内置样例」** → `POST /demo/bad-images` → **Try it out** → **Execute**。

该场景两个工位各 16 条有序 PNG、`batch_cap=4`，共 4 步，其中：

- 每工位植入 6 张读不出的图：伪 PNG 字节（`*_unread_notpng_*.png`）、空文件（`*_unread_empty_*.png`）、
  截断 PNG（`*_unread_trunc_*.png`），共 **12 张坏图**；
- 第 2 步两工位各遇到 2 张坏图（有效数 2+2）；
- **第 3 步两边窗口 4 条全是坏图 → 有效样本 0，仅推进位置**（响应中 `skipped_update: true`）；
- 第 4 步正常训练。

响应里重点看：

- `per_step_valid_counts`：每步 `[总有效数, [工位A有效, 工位B有效], 坏图数, 是否跳过更新]`
  实际为 `[(1,8,[4,4],0), (2,4,[2,2],4), (3,0,[0,0],8,skipped), (4,8,[4,4],0)]`；
- `unreadable` / `unreadable_filenames`：12 个读不出的文件名与原因
  （`UnidentifiedImageError: cannot identify image file ...`、`OSError: image file is truncated` 等）；
- `steps[].weights_before / weights_after` 与 `gradient_averaged_by_total_valid`；
- `final_weights` 与 `evaluation`（20 张可读样本回代准确率，内置种子下为 1.0）。

### 3.2 工位中断 → 回滚 → 重试（一键）

`POST /demo/interrupt-retry` → Execute。

该场景两工位各 12 张可读 PNG、共 3 步；服务端在**第 2 次步尝试对工位 B 注入一次性中断**，
时间线 `timeline` 完整记录：

1. `step_1_committed`：第 1 步提交，权重 W1、游标 `[4,4]`；
2. `step_2_first_attempt_interrupted`：抛出 `station_interrupted`，
   `core_state_after_failure` 与步前完全一致（`verification` 中
   `weights_unchanged_after_interrupt / cursors_unchanged_after_interrupt /
   step_count_unchanged_after_interrupt` 均为 `true`）；
3. `step_2_retry_committed`：重试同一原步，`retry_core_before` 证明重试从
   **同一权重 W1、同一窗口起点 `[4,4]`** 出发；
4. 继续第 3 步并 `completed`；`retry_used_same_pre_step_weights_and_windows=true`。

### 3.3 手工演练中断与重试（任意会话）

1. `POST /sessions`：用 `/docs` 中预置的「创建时预置第2步工位B中断」示例，或自己构造两份清单
   （路径用容器内 `/data/samples/...`）。
2. `POST /sessions/{id}/steps`：第 1 步正常 200。
3. `POST /sessions/{id}/faults`，body `{"station": 1, "at_attempt": 2}` 武装中断
   （也可用便捷接口 `POST /sessions/{id}/interrupt` 武装**下一步**）。
4. 再次 `POST /sessions/{id}/steps`：返回 **409**，`detail.error="station_interrupted"`，
   `detail.session_state` 显示 `step`、`weights`、两边 `cursors` 全部停在步前；
   一次性故障已消耗。
5. 再调一次 `POST /sessions/{id}/steps`：**200**，即重试原步成功；
   `GET /sessions/{id}` 可随时查看权重、游标与 `history`。

命令行等价演练：

```bash
DATA_PREFIX=/data bash scripts/curl_walkthrough.sh
# 本机直接跑 uvicorn 时：
DATA_PREFIX=$PWD/data BASE_URL=http://127.0.0.1:8000 bash scripts/curl_walkthrough.sh
```

### 3.4 长批归档留存：跑到超过保留上限，查看历史与回代（本次新增）

Compose 已注入 `SEAL_QC_RETENTION_STEPS=3`、`SEAL_QC_ARCHIVE_DIR=/data/archive`。
启动后在 `/docs` 的 **内置样例** 标签下依次点：

1. **`POST /demo/retention-archive` → Execute**（无需请求体）。
   该场景自动生成 `long_archive`：两工位各 **40 条** PNG（每工位含 8 张伪 PNG/空文件/
   截断图，共 16 张坏图、64 张可读样本），`batch_cap=4` 共 **10 步**。演示会话固定用
   `retention_steps=2`（保证必然越过上限），并额外跑一个 `retention_steps=1000` 的
   **全常驻参照会话**做精度对账。响应重点：
   - `run_timeline`：第 3 步起每步把 1 个旧步归档（`newly_archived_steps`），
     提交后常驻恒为 2、归档递增；
   - `retention`：`resident_steps=2`（步 9、10）、`archived_steps=8`（步 1..8）、
     `archive_dir=/data/archive/<session_id>`、`archive_bytes`；
   - `history_order`：10 条记录按步序排列，`storage` 前 8 条为 `archive`、后 2 条为 `memory`；
   - `archive_files`：8 个 `step_000001.json … step_000008.json` 的路径/字节/sha256；
   - `reconciliation`：`step_order_complete=true`、`counts_consistent=true`，
     回代 `sample_provenance` 为 **内存 16 + 归档 48 = 64**、`duplicate_count=0`；
   - `precision_check`：与全常驻参照会话 `weights_max_abs_diff=0.0`、
     `probability_max_abs_diff=0.0`、`archived_feature_full_precision_roundtrip_exact=true`、
     准确率均为 `0.984375`（64 张中 1 张误判，混淆矩阵 `tn=32/fp=0/fn=1/tp=31`）。
2. **`POST /demo/archive-retry` → Execute**：第 3 步腾位归档第 1 步时注入一次性写入故障，
   `verification` 中 17 项核对全为 `true`：失败已抛出且原因非空、失败文件未残留、
   权重/游标 `[8,8]`/步数 2/常驻历史 `[1,2]`/归档索引空全部不变、一次性故障已消耗、
   重试从同一权重与同一窗口 `[8:12]` 提交第 3 步、之后跑完 10 步（终态常驻 2/归档 8、
   历史步序完整）。
3. 也可以手工复现完整链路（推荐命令行，脚本自带断言）：

   ```bash
   # Docker Compose（在宿主机仓库根目录；脚本通过 http://localhost:8000 访问）
   BASE_URL=http://localhost:8000 DATA_PREFIX=/data \
     ARCHIVE_HOST_DIR=./data/archive bash scripts/archive_walkthrough.sh

   # 本机直接跑 uvicorn（依赖装在 /tmp/sealqc-pylibs 或你的 venv）
   PYTHONPATH=/tmp/sealqc-pylibs \
   SEAL_QC_DATA_DIR=$PWD/data SEAL_QC_ARCHIVE_DIR=$PWD/data/archive \
   SEAL_QC_RETENTION_STEPS=3 \
   python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000 &
   PYTHONPATH=/tmp/sealqc-pylibs BASE_URL=http://127.0.0.1:8000 \
     DATA_PREFIX=$PWD/data ARCHIVE_HOST_DIR=$PWD/data/archive \
     bash scripts/archive_walkthrough.sh
   ```

   脚本会：调两个新 demo 并断言对账；用 `scripts/print_manifest.py long_archive`
   生成 10 步清单（不带 `retention_steps`，以验证**启动配置 K=3 生效**）→
   `POST /run` → `GET /sessions/{id}`（实测 K=3：常驻步 `[8,9,10]` 共 3、
   归档步 `[1..7]` 共 7，10 条历史 + 16 条坏图明细完整合并；回代 64 = 内存 20 +
   归档 44，准确率 0.984375）→ `POST /evaluate`；再建 12 条/工位的 3 步短会话
   （`retention_steps=2`），武装第 3 步归档故障，验证 **409 `archive_write_failed`
   响应体原因/路径与步前状态**、GET 确认 `step=2/interrupted`、重试 200 且窗口
   `[8,8]`、重试后归档 `[1]`/常驻 `[2,3]`/completed、回代 20 样本（12+8，准确率 1.0）。
4. 直接查看归档卷：宿主机 `./data/archive/<session_id>/step_XXXXXX.json`
   （容器内 `/data/archive/...`）。文件是带信封的 UTF-8 JSON，`record` 内即该步完整
   明细（全精度数值），可用 `python -m json.tool` 查看。

> 归档失败的**真实文件系统演练**（不依赖故障注入）已包含在 `scripts/self_test.py`
> 第 [5] 组：把 `SEAL_QC_ARCHIVE_DIR` 对应的存储根指向“一个普通文件之下”的路径
> （`blocker_file/archive`，`mkdir` 抛 `NotADirectoryError/FileExistsError`），
> 第 3 步归档真实失败；删除占位文件模拟卷恢复后，重试原步成功并跑完全程。

## 4. API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 服务信息与链接 |
| GET | `/health` | 健康检查（compose healthcheck 用） |
| GET | `/meta` | 特征变换、标签、梯度规则约定 |
| POST | `/demo/scenarios` | 内置场景目录（4 个一键场景） |
| POST | `/demo/bad-images` | 一键跑坏图场景，返回完整报告（K=3 时第 1 步自动归档，报告含 `retention`） |
| POST | `/demo/interrupt-retry` | 一键跑中断回滚重试场景 |
| POST | `/demo/retention-archive` | 一键跑 10 步长批归档场景：归档/常驻计数、完整历史、与全常驻参照的精度对账 |
| POST | `/demo/archive-retry` | 一键跑归档写失败 → 步前回滚 → 重试原步场景（17 项 verification） |
| POST | `/sessions` | 创建会话，提交两份清单 + `batch_cap` + `learning_rate` + 可选 `retention_steps`/`fault`/`archive_fault` |
| GET | `/sessions` | 会话摘要列表（含每会话 `retention` 常驻/归档计数） |
| GET | `/sessions/{id}` | 会话完整状态（权重/游标/累计计数/`retention`/合并后的全部步记录与坏图明细） |
| POST | `/sessions/{id}/steps` | 执行一个同步步（工位中断或归档写失败返回 409，状态停步前，可重试） |
| POST | `/sessions/{id}/run` | 连续执行到完成或 `max_steps`；归档失败时 200 体含 `archive_failed=true` 与步前会话态 |
| POST | `/sessions/{id}/evaluate` | 不训练，用当前权重在内存+归档全部可读样本上重新回代，返回 `sample_provenance` |
| POST | `/sessions/{id}/faults` | 武装指定工位/尝试的中断故障 |
| DELETE | `/sessions/{id}/faults` | 清除工位中断故障 |
| POST | `/sessions/{id}/interrupt` | 便捷武装下一步工位中断 |
| POST | `/sessions/{id}/archive-faults` | 武装一次归档写入故障 `{at_attempt?, reason?, fire_once=true}`（归档阶段触发） |
| DELETE | `/sessions/{id}/archive-faults` | 清除归档写入故障 |

### 4.1 留存与归档配置（启动时）

| 环境变量 | 默认 | 说明 |
| --- | --- | --- |
| `SEAL_QC_RETENTION_STEPS` | `3` | 每个会话内存常驻的最近已提交步数 N（`<1` 按 1 兜底）；更早的步腾位时归档。请求体 `retention_steps` 可按会话覆盖（1..10000），省略则用此启动值 |
| `SEAL_QC_ARCHIVE_DIR` | `<SEAL_QC_DATA_DIR>/archive`（本机即仓库 `./data/archive`；Compose/Dockerfile 注入 `/data/archive`） | 归档本地卷根目录；每会话一个子目录，步文件 `step_XXXXXX.json` |
| `SEAL_QC_DATA_DIR` | 仓库 `./data`（容器 `/data`） | 内置 PNG 与（默认）归档根的父目录；Compose 把宿主机 `./data` bind 到 `/data`，归档文件在宿主机 `./data/archive` 可见 |

归档 JSON 信封：`{"archive_format":"sealqc-step-archive/v1","session_id":...,"step":n,
"archived_at":...,"record":{...完整 StepRecord，数值全精度...}}`；索引信息含
`file/path/bytes/sha256/committed_at/archived_at/total_valid/total_unreadable`。
归档写入为“同目录临时文件 → fsync → `os.replace` → 目录 fsync”，失败清理临时文件并抛
`ArchiveWriteError`；读取侧做格式版本与步号一致性校验。

### 清单格式

```json
{
  "batch_cap": 4,
  "learning_rate": 1.0,
  "manifests": [
    {
      "name": "station_a",
      "entries": [
        {"path": "/data/my_photos/a_001.png", "label": "intact"},
        {"path": "/data/my_photos/a_002.png", "label": "破损"}
      ]
    },
    {
      "name": "station_b",
      "entries": [
        {"path": "/data/my_photos/b_001.png", "label": "完好"},
        {"path": "/data/my_photos/b_002.png", "label": "破损"}
      ]
    }
  ]
}
```

- `path` 是**运行服务的进程/容器内可访问的本地路径**（本项目不做上传；如需在容器内使用自己的图，
  把宿主机目录挂到 `/data`，例如在 compose 增加 `./my-images:/data/my-images`）。
- 清单顺序就是取样顺序；每步从各自游标位置取最多 `batch_cap` 条。
- 标签归一：`intact/ok/good/完好/正常/合格/0/false` → 0；
  `broken/defect/damaged/crack/破损/缺陷/裂纹/1/true` → 1。

## 5. 不使用 Docker 时本地运行

需要 Python 3.11+ 与依赖（`fastapi uvicorn numpy pillow httpx`）：

```bash
python3 -m pip install -r requirements.txt          # 或装进 venv / --target
python3 scripts/prepare_samples.py                  # 生成 ./data 内置样例
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 6. 自测

```bash
python3 scripts/self_test.py
# Docker 内：
docker compose exec api python scripts/self_test.py
```

`scripts/self_test.py` 共 **118 项检查**（基线 56 项全部保留并通过，新增 62 项归档/留存检查），覆盖：

- 坏图场景：各步有效样本数 `[8,4,0,8]`、12 个坏文件名全覆盖、坏图原因非空、
  零有效步 `skipped_update` 且权重不变、全坏窗口后继续训练、最终回代准确率 ≥ 0.9
  （默认 K=3 时第 1 步自动归档，回代合并归档样本后仍为 20 张、准确率 1.0）；
- 中断场景：异常抛出、回滚后步数/权重/游标一致、重试使用同一权重与同一窗口、最终完成；
- 引擎级：一次性故障消耗后重试成功、`fire_once=false` 持久故障可重复中断且状态始终步前；
- **归档留存（新）**：10 步长场景 K=2 时内存只留 `[9,10]`、归档索引 `[1..8]`、
  物理 8 个 JSON；`to_dict` 合并历史 10 条按序且 `storage` 标记正确；累计
  64 可读/16 坏图，provenance 16 内存 + 48 归档；归档第 1 步全精度重建；
  与 K=1000 全常驻参照会话权重相同、64 个回代概率**位级相同（max diff = 0）**；
- **归档失败重试（新，两条路径）**：① 真实文件系统故障——归档根被普通文件占位导致
  `ArchiveWriteError`（OS 原因非空、路径含占位文件），失败后 step=2/游标 `[8,8]`/
  权重 W2/历史 `[1,2]`/归档索引空/无残留文件，删除占位文件恢复后重试第 3 步成功并跑完；
  ② 故障注入——`arm_archive_fault` 一次性故障触发后状态步前、故障消耗、重试成功归档；
  以及 `run_until_done` 的 `archive_failed` 结构化停止与再次 `/run` 跑完；
- **HTTP（FastAPI TestClient 走完整 ASGI，新）**：`/health`、`/docs` HTML、OpenAPI
  含全部新旧路径与新标签、`/` 暴露启动留存配置、`/demo/scenarios` 4 场景；
  `POST /demo/retention-archive` 的计数/对账/精度块全 True；`POST /demo/archive-retry`
  12 项 verification 全 True；手工 K=3 长会话 `/run` 后 resident 3 `[8,9,10]`/
  archived 7 `[1..7]`、回代 64=20+44；`POST /evaluate`；短会话归档故障
  **409 `archive_write_failed`** 响应含原因/路径与步前 `session_state`、GET 确认
  interrupted、重试 200 同窗口、重试后归档 `[1]`/常驻 `[2,3]`/completed、回代 20=12+8；
  `DELETE /archive-faults` 与已完成会话武装返回 400；默认归档根确有 JSON 落盘；
  以及原有两个 demo 端点、创建/步/409/重试/run、`/interrupt`、422/404 校验、
  `station_a/station_b` 别名。

自测默认使用独立临时目录生成样例，不污染仓库 `data/`。

## 7. 模型与样例说明

- 图像：Pillow 打开并强制解码（截断图在此报错），`convert("L")` 灰度化，
  numpy 计算均值与**总体方差**（`ddof=0`）。
- 特征固定变换（所有工位/所有步一致）：
  `z_mean=(mean-128)/64`，`z_var=variance/512`。
  内置合成数据中完好图方差中位数约 15、裂纹破损图约 1356，类别可分；
  逻辑回归为普通 BCE + 全批平均梯度 + 朴素梯度下降，无正则（教学/流程演示定位）。
- 内置 PNG 全部由 `app/samples.py` 用固定种子确定性生成（64×64/128×128 灰度图，
  完好=高亮低噪声+淡边框，破损=底图+深色裂纹折线/缺损），不依赖网络或外部素材。

## 8. 目录结构

```
.
├── app/
│   ├── main.py        # FastAPI 路由、OpenAPI 示例、409 中断/归档失败响应、/evaluate、归档故障接口
│   ├── schemas.py     # 请求模型与标签校验（含 retention_steps、ArchiveFaultIn）
│   ├── labels.py      # 标签归一化
│   ├── imaging.py     # PNG 读取 + 灰度均值/方差 + 不可读异常
│   ├── model.py       # 逻辑回归、特征变换、梯度/BCE
│   ├── engine.py      # 会话、双工位并行步、原子提交、中断回滚、归档腾位事务、合并历史、评估
│   ├── archive.py     # 本地卷归档存储：全精度 JSON 原子写/读、ArchiveWriteError、索引
│   ├── samples.py     # 确定性内置样例生成与场景清单（bad_images / interrupt_retry / long_archive）
│   ├── demo.py        # 四个 /docs 一键场景编排与核对报告（含归档精度对账、归档失败重试）
│   └── config.py      # 环境变量配置（DATA_DIR / RETENTION_STEPS / ARCHIVE_DIR 等）
├── scripts/
│   ├── prepare_samples.py     # 生成内置样例（Docker 构建/入口也会调用）
│   ├── self_test.py           # 118 项端到端自测（含归档/真实卷故障/重试）
│   ├── print_manifest.py      # 打印指定场景的 SessionCreate 清单（路径前缀可换，演练用）
│   ├── archive_walkthrough.sh # 归档留存 + 归档失败重试的 curl 端到端演练（带断言）
│   ├── curl_walkthrough.sh    # 命令行演练（坏图 + 中断重试）
│   └── docker-entrypoint.sh   # 容器入口：先生成样例再启动 uvicorn
├── data/samples/      # 运行期生成（.gitignore 忽略；compose bind 挂载）
├── data/archive/       # 旧步归档 JSON（运行期生成；compose 下即容器 /data/archive）
├── Dockerfile
├── docker-compose.yml  # 注入 SEAL_QC_RETENTION_STEPS=3 / SEAL_QC_ARCHIVE_DIR=/data/archive
├── requirements.txt
├── .dockerignore
└── README.md
```

## 9. 已验证 / 未覆盖（边界）

**本次归档留存改造已在本环境实际验证（2026-12-04，Python 3.11.2，依赖按
`requirements.txt` 精确版本装入隔离 target 目录）**：

- `python3 scripts/self_test.py`：**118 项检查全部通过**（基线 56 项无回归 +
  新增 62 项归档/重试检查），其中包含真实文件系统归档故障（普通文件占用归档根）
  → 步前状态核对 → 删除占位文件恢复 → 重试原步成功的完整闭环。
- 以与 Compose 相同的环境变量（`SEAL_QC_DATA_DIR=/workspace/data`、
  `SEAL_QC_ARCHIVE_DIR=/workspace/data/archive`、`SEAL_QC_RETENTION_STEPS=3`）
  启动真实 `uvicorn app.main:app`（127.0.0.1:8000），用 curl 实测：
  - `GET /health`、`GET /docs`（200 Swagger 页）、`GET /openapi.json`
    含 `/demo/retention-archive`、`/demo/archive-retry`、
    `/sessions/{id}/evaluate`、`/sessions/{id}/archive-faults` 与「归档留存」标签；
  - `POST /demo/retention-archive`：K=2 十步场景终态常驻 2（步 9/10）/归档 8（步 1..8），
    8 个归档 JSON 落盘（共 32,329 字节，含 sha256）；64 张可读样本回代
    `acc=0.984375`（tn=32/fp=0/fn=1/tp=31），provenance 16 内存 + 48 归档；
    与全常驻参照会话 **权重差 0.0、64 个概率最大差 0.0、归档特征往返逐位相等**；
  - `POST /demo/archive-retry`：17 项 `verification` 全 true；
  - `bash scripts/archive_walkthrough.sh` 全流程 exit 0（含 K=3 手工长会话
    `/run`：常驻 `[8,9,10]`/归档 `[1..7]`、历史 10 条 + 坏图 16 条合并完整、
    回代 64=20+44；归档故障 HTTP 409 → 步前 step=2/游标 `[8,8]` → 重试 200
    同窗口 → 归档 `[1]`/常驻 `[2,3]`/completed、短会话回代 20=12+8 acc=1.0）；
  - 原 `bash scripts/curl_walkthrough.sh` 仍 exit 0（工位中断 409→重试链路无回归）；
  - 服务访问日志只有 200 与预期的 409，无 500/Traceback。
- `docker-compose.yml` 通过 YAML 解析与字段核对（环境变量/卷/健康检查齐全），
  `Dockerfile` 语法与拷贝路径（`COPY app`、`COPY scripts` 整目录，新脚本自动入镜像）核对无误。

**本沙箱没有 Docker CLI / daemon（`docker` 不存在、无 `/var/run/docker.sock`、
无 sudo），因此未能在此环境实际执行 `docker compose up --build` 与容器内
`/docs` 点击**；上述运行证据来自同一套代码、同一组环境变量下的真实 uvicorn 进程与
HTTP/curl 链路（两个新 demo 端点正是 `/docs` 按钮调用的同一函数）。在有 Docker 的
环境执行第 2 节命令后，按 3.4 节操作即可复现；容器内也可直接运行
`docker compose exec api python scripts/self_test.py`（118 项）与
`docker compose exec api bash scripts/archive_walkthrough.sh`
（脚本内 `BASE_URL=http://127.0.0.1:8000 DATA_PREFIX=/data ARCHIVE_HOST_DIR=/data/archive`）。

**已知边界 / 还可继续做**：

- 会话仍保存在进程内存（归档的是**步明细**而非会话注册表/权重），服务重启后训练会话与
  当前权重/游标丢失；归档 JSON 已在本地卷保留历史明细，如需“重启后恢复会话”可再加
  会话元数据/游标持久化（SQLite）与启动时索引重建。
- 归档目前是每步一个 JSON 文件、同步写（步内持会话锁）；长批超高吞吐时可换
  按会话/按时间分片或压缩（gzip/zstd），`ArchiveStore` 接口已隔离存储细节。
- 归档失败的两种自测手段（故障注入端点、占位文件真实 OS 错误）覆盖了写失败→回滚→重试
  协议；真实磁盘满/只读卷的行为与 `OSError` 同路径（`ArchiveWriteError`），但未在本
  沙箱逐一人为制造磁盘满。
- 中断/归档失败都是**确定性故障注入或本地 FS 故障**，用于严格验证步级原子协议；
  真实进程被 kill 的场景需要后台任务与持久化游标（当前步协议本身已保证状态原子性，
  且归档先于内存提交、文件按步号幂等）。
- 模型是 2 特征线性逻辑回归的流程演示，不是真实封口检测精度方案（长场景 64 样本
  准确率 0.984、内置坏图场景 20 可读样本准确率 1.0，均为固定种子合成数据）；
  生产可替换为 CNN/视觉模型，但“清单 → 双工位同步步 → 有效样本平均梯度 →
  原子步 → 旧步归档/合并回代”的编排协议可直接复用。
- 目前每步在单个 API 进程内用 2 个线程并行工位（Pillow/numpy 的 C 层解码释放 GIL）；
  若要多机/多容器工位，可把 `_run_station` 换成任务队列 worker，提交与归档协议不变。
