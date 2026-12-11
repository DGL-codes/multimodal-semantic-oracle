## Running on the Server

You need two SSH windows. Use the main window to submit requests and check results, and the service window to run `listen`.

### 1. Check the blockchain

In the main window, run:

```bash
ss -ltn | grep -E ':1230[1-4][[:space:]]'
```

If ports `12301`, `12302`, `12303`, and `12304` all show `LISTEN`, continue. If none of the four ports are listening after a server restart, start the blockchain using the existing deployment, then check the ports again:

```bash
(
  cd "$HOME/TruthFinderWork/multimodal-chain/chainmaker-go/scripts" &&
  ./cluster_quick_start.sh normal
)
```

### 2. Start the listener in the service window

Open a new SSH window and run:

```bash
if [ -z "${DEEPSEEK_API_KEY:-}" ]; then
  read -rsp 'Enter your DeepSeek API key: ' DEEPSEEK_API_KEY
  echo
fi
export DEEPSEEK_API_KEY

python -m chainmaker_oracle listen
```

When you see `Serving published results at http://127.0.0.1:8091`, keep this window open.

### 3. Check the data and submit a request in the main window

For example, you can use the first batch of videos from the `video` dataset:

```bash
DATASET=video
BATCH_INDEX=1
MODALITY=video

python -m chainmaker_oracle inspect "$DATASET" "$BATCH_INDEX" "$MODALITY" &&
python -m chainmaker_oracle submit "$DATASET" "$BATCH_INDEX" "$MODALITY"
```

If you see `agents: 50`, `candidates: 50`, and `missing_files: 0`, and receive a `request_id`, the input check and request submission both succeeded.

- **Change the batch:** Change `BATCH_INDEX`. Setting it to `5` processes only batch 5 and uses the reputation accumulated from previous on-chain requests.
- **Change the modality:** Change `MODALITY` to `image`, `audio`, or `video`. The target batch must contain candidates of the selected modality.
- **Change the dataset:** In the server’s `chainmaker_oracle/config.json`, add a mapping under `datasets` from the dataset ID to the absolute path of its JSON manifest. Restart `listen` in the service window, then set `DATASET` to the new ID.

### 4. Check the status and retrieve the result

```bash
REQUEST_ID="the request_id returned by this submission"
python -m chainmaker_oracle status "$REQUEST_ID"
```

- `pending`: The request is waiting or being processed. Check the service window for progress.
- `completed`: The trusted result from Tool 2 has been written to the blockchain. You can now read `result_uri`.
- `failed`: Check `failure`, then use `inspect` to verify the dataset, batch, and modality.

Once the status is `completed`, retrieve the result manifest on the server:

```bash
RESULT_URI=$(python -m chainmaker_oracle status "$REQUEST_ID" |
  python -c 'import json, sys; print(json.load(sys.stdin)["result_uri"])')

curl -fsS "$RESULT_URI" | python -m json.tool --no-ensure-ascii
```

`results` lists the selected `source_id` and media `uri` for each object.

### 5. Confirm that Tool 3 has finished before ending this test run

After the status changes to `completed`, the service window will show the following messages in order:

```text
Request 6: result is on chain; running Tool 3
Request 6: reputation committed for 50 sources
```

The second line confirms that the reputation updates for this request have been saved. By default, they are stored in `chainmaker_oracle/state/`. Keep this directory so the next run can continue using the accumulated reputation. If you are done testing for the day, press **Ctrl+C** in the service window. The ChainMaker nodes can keep running.

---

## 在服务器运行

需要两个 SSH 窗口：主窗口负责发请求和查结果，服务窗口运行 `listen`。

### 1. 检查链

在主窗口执行：

```bash
ss -ltn | grep -E ':1230[1-4][[:space:]]'
```

看到 `12301`、`12302`、`12303`、`12304` 都在 `LISTEN`，就继续。如果服务器重启后四个端口都没在监听，用已有部署启动链，再查一次端口：

```bash
(
  cd "$HOME/TruthFinderWork/multimodal-chain/chainmaker-go/scripts" &&
  ./cluster_quick_start.sh normal
)
```

### 2. 在服务窗口启动监听

新开一个 SSH 窗口，执行：

```bash
if [ -z "${DEEPSEEK_API_KEY:-}" ]; then
  read -rsp '请输入 DeepSeek API key：' DEEPSEEK_API_KEY
  echo
fi
export DEEPSEEK_API_KEY

python -m chainmaker_oracle listen
```

看到 `Serving published results at http://127.0.0.1:8091` 后，保持这个窗口打开。

### 3. 在主窗口检查数据并提交请求

比如可以用视频数据集第 1 批视频：

```bash
DATASET=video
BATCH_INDEX=1
MODALITY=video

python -m chainmaker_oracle inspect "$DATASET" "$BATCH_INDEX" "$MODALITY" &&
python -m chainmaker_oracle submit "$DATASET" "$BATCH_INDEX" "$MODALITY"
```

看到 `agents: 50`、`candidates: 50`、`missing_files: 0`，并拿到 `request_id`，说明输入检查和请求提交成功。

- 换批次：改 `BATCH_INDEX`。填 5 就只处理第 5 批，并使用此前链上请求积累的信誉。
- 换模态：改 `MODALITY`，可选 `image`、`audio`、`video`。目标批次要有对应模态的候选。
- 换数据集：在服务器 `chainmaker_oracle/config.json` 的 `datasets` 中加入「数据集 ID → JSON 清单绝对路径」。重启服务窗口的 `listen`，然后用新 ID 设置 `DATASET`。

### 4. 查状态，取回结果

```bash
REQUEST_ID="本次提交返回的 request_id"
python -m chainmaker_oracle status "$REQUEST_ID"
```

- `pending`：请求正在等待或处理，进度看服务窗口。
- `completed`：Tool 2 的可信结果已经回写上链，可以读取 `result_uri`。
- `failed`：查看 `failure`，再用 `inspect` 核对数据集、批次和模态。

状态是 `completed` 后，在服务器上取回清单：

```bash
RESULT_URI=$(python -m chainmaker_oracle status "$REQUEST_ID" |
  python -c 'import json, sys; print(json.load(sys.stdin)["result_uri"])')

curl -fsS "$RESULT_URI" | python -m json.tool --no-ensure-ascii
```

`results` 里会列出每个对象选中的 `source_id` 和媒体 `uri`。

### 5. 确认 Tool 3 完成，再结束本轮测试

`completed` 后，服务窗口还会依次出现：

```text
Request 6: result is on chain; running Tool 3
Request 6: reputation committed for 50 sources
```

看到第二行，才表示这笔请求的信誉也已经保存。默认保存在 `chainmaker_oracle/state/`。保留这个目录，下次启动会继续使用积累的信誉。如果今天测完了，在服务窗口按 Ctrl+C 即可，ChainMaker 节点可以继续运行。
