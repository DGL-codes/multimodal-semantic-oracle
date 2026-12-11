<a id="english"></a>

# TruthFinder-Multimodel

English | [Chinese Version](#chinese)

The documentation in `multimodal-truth-discovery-approach/` describes the method, its implementation, the datasets, the evaluation criteria, and the experimental results.

## Environment and Models

These versions were recorded on the server used for the paper's evaluation.

| Component | Recorded version or specification |
| --- | --- |
| Operating system | Ubuntu 24.04.4 LTS, x86_64, glibc 2.39 |
| GPU and driver | NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97,887 MiB, driver 580.173.02 |
| Python environment | Conda, Python 3.12.16, pip 26.2.2 |
| PyTorch and CUDA | PyTorch 2.9.0+cu128, TorchAudio 2.9.0+cu128, TorchVision 0.24.0+cu128, CUDA build version 12.8, cuDNN 9.10.2 |
| Main Python dependencies | Transformers 5.22.2, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1, OpenCV Headless 4.11.0.86 |
| FFmpeg | `/usr/bin/ffmpeg`, 6.1.1-3ubuntu5, with `libx264` support |

### Download the Models

The weights are available for download. See [audion&image-models.txt](audion%26image-models.txt) for the download links for CLIP ViT-B/32, PP-Chart2Table, and BEATs Iter3+ AS2M. Place the files in the locations below so the evaluation commands can find them.

| Modality | Model | Path relative to the release root |
| --- | --- | --- |
| Image | CLIP ViT-B/32 | `image-models/clip-vit-base-patch32/` |
| Image | PP-Chart2Table | `image-models/PP-Chart2Table_safetensors/` |
| Audio | BEATs Iter3+ AS2M | `audio-models/BEATs_iter3_plus_AS2M.pt` |

## Evaluation Datasets

Each modality contains 300 batches. Each batch covers one evaluation task and includes 50 candidate reports and a separately stored clean reference. Each modality provides a clean condition at 0% contamination and two attack types, `num` and `trend`, at contamination ratios of 10%, 20%, 30%, 40%, and 50%.

### Option 1: Download the Complete Datasets

| Modality | ModelScope | Extracted dataset directory | Candidate manifest / reference manifest |
| --- | --- | --- | --- |
| Weather charts | [WeatherPicture-300](https://modelscope.cn/datasets/xuxinyue2026/truthfinder-weatherpicture-300) | `datasets/data_agent-50_WeatherPicture-300/` | `pic_demo.json` / `reference/pic_demo.json` |
| Industrial audio | [MIMII Audio-300](https://modelscope.cn/datasets/xuxinyue2026/truthfinder-mimii-audio-300) | `datasets/data_agent-50_MIMIIAudio-300/` | `audio_demo.json` / `reference/audio_demo.json` |
| Surveillance video | [CDnet2014 Video-300](https://modelscope.cn/datasets/xuxinyue2026/truthfinder-cdnet2014-video-300) | `datasets/data_agent-50_CDnet2014Video-300/` | `video_demo.json` / `reference/video_demo.json` |

Image dataset — https://modelscope.cn/datasets/xuxinyue2026/truthfinder-weatherpicture-300

Audio dataset — https://modelscope.cn/datasets/xuxinyue2026/truthfinder-mimii-audio-300

Video dataset — https://modelscope.cn/datasets/xuxinyue2026/truthfinder-cdnet2014-video-300

Download all `*.tar.part.*` volumes for the dataset from ModelScope and extract them as described in its `HOW_TO_UNPACK.txt`. The complete dataset includes the candidate manifests and media, as well as the clean reference manifest and media under `reference/`. Keep the extracted directory structure.

Set `--data-dir` to the top-level directory of the extracted dataset. For CDnet2014 video, use `data_agent-50_CDnet2014Video-300/`. With `--attack-types trend --ratios 30`, the evaluator reads candidates from `video_demo_30bad_trend.json` and uses `reference/video_demo.json` in the same dataset to locate the original videos used for scoring.

### Option 2: Rebuild the Datasets from the Reference Samples

Each dataset under `datasets/` in the release retains the original reference samples for all 300 batches in its `reference/` directory. Starting from these references, generate 50 honest variants per batch, then generate the contamination conditions needed for evaluation.

| Modality | Honest-variant script | Contamination script |
| --- | --- | --- |
| Weather charts | `generate_weather_picture_honest_noise.py` | `generate_pic_attacks.py` |
| Industrial audio | `generate_mimii_audio_variants.py` | `generate_mimii_audio_attacks.py` |
| Surveillance video | `generate_dyntex_video_variants.py` | `generate_dyntex_video_attacks.py` |

Script directories are relative to the release root.

- All three honest-variant scripts are in `scripts/`.
- The weather-chart contamination script is in `TruthFinder-Multimodel/decentralized_truth_discovery/data_agent-50_WeatherPicture-300/`.
- The industrial-audio and surveillance-video contamination scripts are in `TruthFinder-Multimodel/decentralized_truth_discovery/examples/`.

The commands below use the released datasets' random seed, `42`, to generate 300 batches and all contamination ratios for both attack types. Choose an output directory that does not yet exist for each honest dataset. The weather-chart attack command explicitly sets the 60:40 allocation between source groups and enables paired perturbations. The audio and video scripts implement these rules by default.

~~~bash
# Run from the release root that contains TruthFinder-Multimodel/, scripts/, and datasets/.
export REPRO_ROOT="$(pwd -P)"
export REPRO_DATA_DIR="${REPRO_DATA_DIR:-$REPRO_ROOT/datasets}"
export PYTHONPATH="$REPRO_ROOT:$REPRO_ROOT/TruthFinder-Multimodel:$REPRO_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
rebuild_root="${REPRO_BUILD_DIR:-$REPRO_ROOT/rebuilt-datasets}"
weather_out="$rebuild_root/data_agent-50_WeatherPicture-300"
audio_out="$rebuild_root/data_agent-50_MIMIIAudio-300"
video_out="$rebuild_root/data_agent-50_CDnet2014Video-300"
~~~

**Weather charts**

~~~bash
python -m scripts.generate_weather_picture_honest_noise \
  --source-dir "$REPRO_DATA_DIR/data_agent-50_WeatherPicture-300" \
  --output-dir "$weather_out" --batches 300 --seed 42

python TruthFinder-Multimodel/decentralized_truth_discovery/data_agent-50_WeatherPicture-300/generate_pic_attacks.py \
  --input "$weather_out/pic_demo.json" \
  --bad-ratios 10 20 30 40 50 --modes num trend --seed 42 \
  --selection-mode reliability-groups --less-reliable-error-share 0.6 \
  --paired-perturbations
~~~

The weather-chart generator reads the original reference manifest, the charts in `reference/images/`, and their corresponding chart records in `reference/agent_responses/`.

**Industrial audio**

~~~bash
python -m scripts.generate_mimii_audio_variants \
  --source-dir "$REPRO_DATA_DIR/data_agent-50_MIMIIAudio-300" \
  --output-dir "$audio_out" --batches 300 --seed 42

python -m decentralized_truth_discovery.examples.generate_mimii_audio_attacks \
  --input "$audio_out/audio_demo.json" \
  --bad-ratios 10 20 30 40 50 --modes num trend --seed 42
~~~

**Surveillance video**

~~~bash
python -m scripts.generate_dyntex_video_variants \
  --source-dir "$REPRO_DATA_DIR/data_agent-50_CDnet2014Video-300" \
  --output-dir "$video_out" --batches 300 --seed 42 --workers 4

python -m decentralized_truth_discovery.examples.generate_dyntex_video_attacks \
  --input "$video_out/video_demo.json" \
  --bad-ratios 10 20 30 40 50 --modes num trend --seed 42 --workers 4
~~~

## Run the Paper Evaluation

From the release root, run `cd TruthFinder-Multimodel` and execute the commands below from that directory. The default is to use the datasets in the parent directory's `datasets/` folder. To evaluate rebuilt data, point `REPRO_DATA_DIR` to the `rebuild_root` used during generation, which is the parent directory containing the individual dataset directories.

~~~bash
export TF_CODE_DIR="$(pwd -P)"
export REPRO_ROOT="$(dirname "$TF_CODE_DIR")"
export REPRO_DATA_DIR="${REPRO_DATA_DIR:-$REPRO_ROOT/datasets}"
# Uncomment the next line to use rebuilt data. For a custom output directory, enter its path.
# export REPRO_DATA_DIR="$REPRO_ROOT/rebuilt-datasets"
~~~

All three evaluation entry points accept the same dataset format. The command below selects a run using `method`, `dataset`, `attack`, and `ratios`. The default example is **SenteTruth / CDnet2014 video / trend / 30%, 40%, and 50% / 300 batches**.

~~~bash
if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  read -rsp 'DeepSeek API key: ' DEEPSEEK_API_KEY
  printf '\n'
fi
export DEEPSEEK_API_KEY
~~~

The evaluator reads the API model ID from `DEEPSEEK_MODEL` and defaults to `deepseek-flash`. The method documentation records the model version used in the paper. To reproduce a particular run, use the model ID that was submitted to the API for that run.

~~~bash
(
  set -e
  method=sentetruth                     # ours | eqo | sentetruth
  dataset=video                        # image | audio | video
  attack=trend                         # num | trend
  ratios=(30 40 50)                    # Available ratios: 0 10 20 30 40 50
  model_args=()

  case "$method" in
    ours)       module=evaluate_deepseek_agents ;;
    eqo)        module=evaluate_eqo_deepseek_agents ;;
    sentetruth) module=evaluate_sentetruth_deepseek_agents ;;
    *) printf 'Unknown method: %s\n' "$method" >&2; exit 2 ;;
  esac

  case "$dataset" in
    image)
      folder=data_agent-50_WeatherPicture-300
      model_args=(--clip-model "$REPRO_ROOT/image-models/clip-vit-base-patch32"
                  --chart-model "$REPRO_ROOT/image-models/PP-Chart2Table_safetensors")
      ;;
    audio)
      folder=data_agent-50_MIMIIAudio-300
      model_args=(--beats-checkpoint "$REPRO_ROOT/audio-models/BEATs_iter3_plus_AS2M.pt")
      ;;
    video) folder=data_agent-50_CDnet2014Video-300 ;;
    *) printf 'Unknown dataset: %s\n' "$dataset" >&2; exit 2 ;;
  esac

  cd "$TF_CODE_DIR"
  mkdir -p "$TF_CODE_DIR/logs"
  ratio_tag=$(IFS=-; printf '%s' "${ratios[*]}")
  log="$TF_CODE_DIR/logs/${method}_${dataset}300_${attack}_${ratio_tag}.log"
  out="$TF_CODE_DIR/decentralized_truth_discovery/examples/outputs/reproduction_300/$method/$dataset/${attack}_${ratio_tag}"

  # Optional input check. Use the same arguments with --check-only.
  # python -m "decentralized_truth_discovery.examples.$module" \
  #   --data-dir "$REPRO_DATA_DIR/$folder" "${model_args[@]}" \
  #   --limit-batches 300 --workers "${BASELINE_WORKERS:-4}" \
  #   --ratios "${ratios[@]}" --attack-types "$attack" --check-only

  nohup python -u -m "decentralized_truth_discovery.examples.$module" \
    --data-dir "$REPRO_DATA_DIR/$folder" "${model_args[@]}" \
    --limit-batches 300 --workers "${BASELINE_WORKERS:-4}" \
    --ratios "${ratios[@]}" --attack-types "$attack" \
    --output-dir "$out" > "$log" 2>&1 &

  printf 'PID %s  %s\n' "$!" "$log"
  printf 'Output  %s\n' "$out"
)
~~~

The default configuration uses `evaluate_sentetruth_deepseek_agents`, `data_agent-50_CDnet2014Video-300`, `--limit-batches 300`, `--workers "${BASELINE_WORKERS:-4}"`, `--ratios 30 40 50`, and `--attack-types trend`. The command assigns the log and output paths automatically.

To follow the live log, run the command below. After changing the method, modality, or ratios, use the log path printed when the background job starts.

~~~bash
log="$TF_CODE_DIR/logs/sentetruth_video300_trend_30-40-50.log"
tail -n 100 -F "$log"
~~~

Press `Ctrl+C` to stop following the log, then extract the results for completed conditions.

~~~bash
grep -F 'DataAcc ' "$log"
~~~

For the full set of paper conditions, use `ratios=(0 10 20 30 40 50)` for `num` and `ratios=(10 20 30 40 50)` for `trend`. Run the 0% clean condition once per method and modality. The `--check-only` flag validates manifests and files without requiring the DeepSeek API or running model inference. During evaluation, `--workers` controls source-side concurrency, and the shared model process performs inference one candidate at a time.

### Results and Correctness Criteria

At the end of each condition, the log reports `DataAcc <correct tasks>/<total tasks>`. The output directory's `summary.json` aggregates results across contamination ratios. The file at `<dataset manifest prefix>/<attack type>_<ratio>.json` records the selected candidate and consistency scores for each task, along with source reputations for each batch. The clean condition is saved as `clean_0.json`.

| Modality | Correctness criterion for DataAcc |
| --- | --- |
| Image | The maximum absolute temperature error between the selected chart and the reference is ≤ 0.2 °C. |
| Audio | After alignment, the 95th percentile of per-frame log-Mel spectrogram RMSE is ≤ 1.5 dB. |
| Video | After alignment, there are ≥ 245 overlapping frames and the 95th percentile of the per-frame worst-quadrant RGB RMSE is ≤ 0.040. |

DataAcc is the number of tasks that pass the applicable criterion divided by the total number of tasks to be evaluated.

## ChainMaker Integration

The server runbook covers on-chain deployment, checking blockchain services, starting the listener, validating and submitting a request for a given modality and batch, querying status, reading the result manifest, and confirming that Tool 3 has committed the reputation updates. [ChainMaker Server Runbook](TruthFinder-Multimodel/chainmaker_oracle/ChainMaker_Server_Runbook.md)

---

<a id="chinese"></a>

[English](#english) | Chinese Version

# TruthFinder-Multimodel

论文方法、具体代码算法、数据集介绍、评估判据和实验结果等可以详见 multimodal-truth-discovery-approach 文件夹中文档。

## 环境与模型

以下版本来自论文评估服务器的实际环境检查。

| 项目 | 实测版本 |
| --- | --- |
| 操作系统 | Ubuntu 24.04.4 LTS，x86_64，glibc 2.39 |
| GPU 与驱动 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition，97,887 MiB，驱动 580.173.02 |
| Python 环境 | Conda，Python 3.12.16，pip 26.2.2 |
| PyTorch / CUDA | PyTorch 2.9.0+cu128、TorchAudio 2.9.0+cu128、TorchVision 0.24.0+cu128，CUDA 构建版本 12.8，cuDNN 9.10.2 |
| 主要 Python 依赖 | Transformers 5.22.2、NumPy 1.26.4、pandas 2.2.2、SciPy 1.13.1、OpenCV Headless 4.11.0.86 |
| FFmpeg | `/usr/bin/ffmpeg`，6.1.1-3ubuntu5，支持 `libx264` |


### 模型下载

模型权重通过下载分发。打开 [audion&image-models.txt](audion%26image-models.txt) 即可找到 CLIP ViT-B/32、PP-Chart2Table 和 BEATs Iter3+ AS2M 的直接下载链接。按下表放置文件，评估命令即可使用这些路径。

| 模态 | 模型 | 项目根目录下的放置路径 |
| --- | --- | --- |
| 图片 | CLIP ViT-B/32 | `image-models/clip-vit-base-patch32/` |
| 图片 | PP-Chart2Table | `image-models/PP-Chart2Table_safetensors/` |
| 音频 | BEATs Iter3+ AS2M | `audio-models/BEATs_iter3_plus_AS2M.pt` |


## 评估数据集

每种模态包含 300 批。每批有一个评估对象、50 条候选报告，以及单独保存的干净参考。每种模态提供 0% 干净工况及 `num`、`trend` 两类污染的 10%、20%、30%、40%、50% 工况。

### 方式一：直接下载完整数据

| 模态 | ModelScope | 解压后的数据目录 | 候选清单 / 参考清单 |
| --- | --- | --- | --- |
| 天气图表 | [WeatherPicture-300](https://modelscope.cn/datasets/xuxinyue2026/truthfinder-weatherpicture-300) | `datasets/data_agent-50_WeatherPicture-300/` | `pic_demo.json` / `reference/pic_demo.json` |
| 工业音频 | [MIMII Audio-300](https://modelscope.cn/datasets/xuxinyue2026/truthfinder-mimii-audio-300) | `datasets/data_agent-50_MIMIIAudio-300/` | `audio_demo.json` / `reference/audio_demo.json` |
| 监控视频 | [CDnet2014 Video-300](https://modelscope.cn/datasets/xuxinyue2026/truthfinder-cdnet2014-video-300) | `datasets/data_agent-50_CDnet2014Video-300/` | `video_demo.json` / `reference/video_demo.json` |

图片数据集：https://modelscope.cn/datasets/xuxinyue2026/truthfinder-weatherpicture-300

音频数据集：https://modelscope.cn/datasets/xuxinyue2026/truthfinder-mimii-audio-300

视频数据集：https://modelscope.cn/datasets/xuxinyue2026/truthfinder-cdnet2014-video-300

从 ModelScope 下载所选数据集的全部 `*.tar.part.*` 分卷，按该数据集的 `HOW_TO_UNPACK.txt` 解压。完整数据包已包含候选清单、媒体文件，以及 `reference/` 下的干净参考清单和媒体。 解压后保留原目录结构。

运行评估时，把 `--data-dir` 指向解压后的数据集顶层目录。例如，CDnet2014 视频用 `data_agent-50_CDnet2014Video-300/`。选择 `--attack-types trend --ratios 30` 时，程序读取 `video_demo_30bad_trend.json` 作为候选清单，并从同一数据集的 `reference/video_demo.json` 找到用于评分的原始视频。

### 方式二：从参考样本重新生成

发布目录的 `datasets/` 中，每套数据的 `reference/` 保留了 300 批原始参考样本。以这些参考为起点，先为每批生成 50 份诚实变体，再生成所需的污染版本，从而得到完整数据集。

| 模态 | 诚实变体脚本 | 污染脚本 |
| --- | --- | --- |
| 天气图表 | `generate_weather_picture_honest_noise.py` | `generate_pic_attacks.py` |
| 工业音频 | `generate_mimii_audio_variants.py` | `generate_mimii_audio_attacks.py` |
| 监控视频 | `generate_dyntex_video_variants.py` | `generate_dyntex_video_attacks.py` |

脚本目录均相对于发布根目录。

- 三个诚实变体脚本位于 `scripts/`。
- 天气图表污染脚本位于 `TruthFinder-Multimodel/decentralized_truth_discovery/data_agent-50_WeatherPicture-300/`。
- 工业音频和监控视频污染脚本位于 `TruthFinder-Multimodel/decentralized_truth_discovery/examples/`。

以下命令沿用发布数据的随机种子 `42`，生成 300 批和两类污染的全部比例。每个诚实数据输出目录应尚未创建。天气污染显式指定 60∶40 分组名额与配对生成，音频和视频脚本内置相应规则。

~~~bash
# 从包含 TruthFinder-Multimodel/、scripts/ 和 datasets/ 的发布根目录执行
export REPRO_ROOT="$(pwd -P)"
export REPRO_DATA_DIR="${REPRO_DATA_DIR:-$REPRO_ROOT/datasets}"
export PYTHONPATH="$REPRO_ROOT:$REPRO_ROOT/TruthFinder-Multimodel:$REPRO_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
rebuild_root="${REPRO_BUILD_DIR:-$REPRO_ROOT/rebuilt-datasets}"
weather_out="$rebuild_root/data_agent-50_WeatherPicture-300"
audio_out="$rebuild_root/data_agent-50_MIMIIAudio-300"
video_out="$rebuild_root/data_agent-50_CDnet2014Video-300"
~~~

**天气图表**

~~~bash
python -m scripts.generate_weather_picture_honest_noise \
  --source-dir "$REPRO_DATA_DIR/data_agent-50_WeatherPicture-300" \
  --output-dir "$weather_out" --batches 300 --seed 42

python TruthFinder-Multimodel/decentralized_truth_discovery/data_agent-50_WeatherPicture-300/generate_pic_attacks.py \
  --input "$weather_out/pic_demo.json" \
  --bad-ratios 10 20 30 40 50 --modes num trend --seed 42 \
  --selection-mode reliability-groups --less-reliable-error-share 0.6 \
  --paired-perturbations
~~~

天气生成会读取原始参考清单、`reference/images/` 及相应的 `reference/agent_responses/` 图表记录。

**工业音频**

~~~bash
python -m scripts.generate_mimii_audio_variants \
  --source-dir "$REPRO_DATA_DIR/data_agent-50_MIMIIAudio-300" \
  --output-dir "$audio_out" --batches 300 --seed 42

python -m decentralized_truth_discovery.examples.generate_mimii_audio_attacks \
  --input "$audio_out/audio_demo.json" \
  --bad-ratios 10 20 30 40 50 --modes num trend --seed 42
~~~

**监控视频**

~~~bash
python -m scripts.generate_dyntex_video_variants \
  --source-dir "$REPRO_DATA_DIR/data_agent-50_CDnet2014Video-300" \
  --output-dir "$video_out" --batches 300 --seed 42 --workers 4

python -m decentralized_truth_discovery.examples.generate_dyntex_video_attacks \
  --input "$video_out/video_demo.json" \
  --bad-ratios 10 20 30 40 50 --modes num trend --seed 42 --workers 4
~~~

## 运行论文评估

从发布根目录先执行 `cd TruthFinder-Multimodel`，再在该目录运行下面的命令。默认使用上一级 `datasets/` 中的数据。要评估自己生成的数据，把 `REPRO_DATA_DIR` 改为生成命令中的 `rebuild_root`，也就是包含各数据集子目录的父目录。

~~~bash
export TF_CODE_DIR="$(pwd -P)"
export REPRO_ROOT="$(dirname "$TF_CODE_DIR")"
export REPRO_DATA_DIR="${REPRO_DATA_DIR:-$REPRO_ROOT/datasets}"
# 使用重建的数据时，取消下一行注释。采用自定义输出目录时，填入实际路径。
# export REPRO_DATA_DIR="$REPRO_ROOT/rebuilt-datasets"
~~~

三个入口读取同一数据格式。下面的通用命令通过 `method`、`dataset`、`attack` 和 `ratios` 选择一项试验，默认示例为 **SenteTruth / CDnet2014 视频 / trend / 30%、40%、50% / 300 批**。

~~~bash
if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  read -rsp 'DeepSeek API key: ' DEEPSEEK_API_KEY
  printf '\n'
fi
export DEEPSEEK_API_KEY
~~~

评估器通过 `DEEPSEEK_MODEL` 读取 API 模型 ID，默认值为 `deepseek-flash`。方法说明记录了论文实验使用的模型版本。复现指定运行时，用该次实验实际提交给 API 的模型 ID。

~~~bash
(
  set -e
  method=sentetruth                     # ours | eqo | sentetruth
  dataset=video                        # image | audio | video
  attack=trend                         # num | trend
  ratios=(30 40 50)                    # 可选 0 10 20 30 40 50
  model_args=()

  case "$method" in
    ours)       module=evaluate_deepseek_agents ;;
    eqo)        module=evaluate_eqo_deepseek_agents ;;
    sentetruth) module=evaluate_sentetruth_deepseek_agents ;;
    *) printf 'Unknown method: %s\n' "$method" >&2; exit 2 ;;
  esac

  case "$dataset" in
    image)
      folder=data_agent-50_WeatherPicture-300
      model_args=(--clip-model "$REPRO_ROOT/image-models/clip-vit-base-patch32"
                  --chart-model "$REPRO_ROOT/image-models/PP-Chart2Table_safetensors")
      ;;
    audio)
      folder=data_agent-50_MIMIIAudio-300
      model_args=(--beats-checkpoint "$REPRO_ROOT/audio-models/BEATs_iter3_plus_AS2M.pt")
      ;;
    video) folder=data_agent-50_CDnet2014Video-300 ;;
    *) printf 'Unknown dataset: %s\n' "$dataset" >&2; exit 2 ;;
  esac

  cd "$TF_CODE_DIR"
  mkdir -p "$TF_CODE_DIR/logs"
  ratio_tag=$(IFS=-; printf '%s' "${ratios[*]}")
  log="$TF_CODE_DIR/logs/${method}_${dataset}300_${attack}_${ratio_tag}.log"
  out="$TF_CODE_DIR/decentralized_truth_discovery/examples/outputs/reproduction_300/$method/$dataset/${attack}_${ratio_tag}"

  # 完整评估前可选的输入检查。使用同一组参数并加 --check-only。
  # python -m "decentralized_truth_discovery.examples.$module" \
  #   --data-dir "$REPRO_DATA_DIR/$folder" "${model_args[@]}" \
  #   --limit-batches 300 --workers "${BASELINE_WORKERS:-4}" \
  #   --ratios "${ratios[@]}" --attack-types "$attack" --check-only

  nohup python -u -m "decentralized_truth_discovery.examples.$module" \
    --data-dir "$REPRO_DATA_DIR/$folder" "${model_args[@]}" \
    --limit-batches 300 --workers "${BASELINE_WORKERS:-4}" \
    --ratios "${ratios[@]}" --attack-types "$attack" \
    --output-dir "$out" > "$log" 2>&1 &

  printf 'PID %s  %s\n' "$!" "$log"
  printf 'Output  %s\n' "$out"
)
~~~

默认配置对应 `evaluate_sentetruth_deepseek_agents`、`data_agent-50_CDnet2014Video-300`、`--limit-batches 300`、`--workers "${BASELINE_WORKERS:-4}"`、`--ratios 30 40 50` 和 `--attack-types trend`。日志与结果路径由通用命令命名。

查看实时日志。切换方法、模态或比例后，使用后台启动命令打印的日志路径。

~~~bash
log="$TF_CODE_DIR/logs/sentetruth_video300_trend_30-40-50.log"
tail -n 100 -F "$log"
~~~

按 `Ctrl+C` 退出 `tail` 后，提取已完成工况的结果。

~~~bash
grep -F 'DataAcc ' "$log"
~~~

完整论文工况中，`num` 可使用 `ratios=(0 10 20 30 40 50)`，`trend` 使用 `ratios=(10 20 30 40 50)`，0% 干净工况每个方法和模态跑一次。`--check-only` 检查清单与文件，无需 DeepSeek API 和模型推理。正常评估的 `--workers` 控制来源端任务并发，共享模型进程逐候选推理。

### 结果与判据

每个工况结束后，日志输出 `DataAcc 正确数/任务数`。输出目录的 `summary.json` 汇总各比例结果，`<数据清单前缀>/<攻击类型>_<比例>.json` 保存逐任务的选优和一致性评分，以及逐批来源信誉。干净工况的文件为 `clean_0.json`。

| 模态 | DataAcc 正确判据 |
| --- | --- |
| 图片 | 所选图表相对参考的温度最大绝对误差 ≤ 0.2 °C |
| 音频 | 对齐后逐帧对数 Mel 频谱 RMSE 的 P95 ≤ 1.5 dB |
| 视频 | 对齐后重叠帧数 ≥ 245 且逐帧最差象限 RGB RMSE 的 P95 ≤ 0.040 |

DataAcc 为通过判据的任务数除以应评估任务总数。

## ChainMaker 接入

链上部署与服务器运行见 ChainMaker Server Runbook（TruthFinder-Multimodel/chainmaker_oracle/ChainMaker_Server_Runbook.md）。运行手册包括检查链服务、启动监听器、检查并提交指定模态和批次、查询状态、读取结果清单，以及确认 Tool 3 信誉已提交。

