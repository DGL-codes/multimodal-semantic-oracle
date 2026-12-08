# 多模态预言机接入 ChainMaker

客户端把「数据集 ID、批次编号、模态」交给智能合约。合约给出 `request_id` 并发出 `OracleRequested` 事件。链下服务轮询合约的待处理队列，通过原有 `AgentWorkflow` 读取 50 个 agent 的本地候选、执行聚合和更新信誉。服务把目标批次在所选模态下的全部结果发布成一个 JSON 文件，把 JSON 的地址和 SHA-256 写回同一个请求。结果 JSON 还包含每个选中文件的地址和 SHA-256。

该目录是独立的区块链接入层。模型、数据清单和算法入口来自原有多模态项目。合约、链配置和部署流程都在新的测试网络上创建。测试网络的节点运行在 Ubuntu（WSL 2），Python 服务与现有多模态模型运行在 Windows，两个环境通过 `wsl.exe` 调用 CMC。CMC 是 ChainMaker 官方的命令行客户端。

| 在哪执行 | 做什么 |
| --- | --- |
| Windows PowerShell | 检查数据、启动链下服务、发请求、查结果 |
| Ubuntu 终端 | 搭建测试链、编译和部署合约、生成客户端配置 |

## 第 1 步　在 Windows 检查数据

打开 PowerShell，进入项目根目录并复制一份本机配置。

```powershell
Set-Location 'Y:\SMLM\TruthFinder-Multimodel'
Copy-Item .\chainmaker_oracle\config.example.json .\chainmaker_oracle\config.json
.\.venv\Scripts\python.exe -m chainmaker_oracle inspect video 1 video
```

首个 `video` 是配置里的数据集 ID，`1` 是现有清单中的 `batchIndex`，末尾的 `video` 是模态。示例应显示 `agents: 50`、`candidates: 50` 和 `missing_files: 0`。另外两个示例是 `inspect weather 1 image` 和 `inspect audio 1 audio`。可以修改 `config.json` 的 `datasets` 指向自己的同格式清单。相对路径以项目根目录为起点，清单里的媒体路径仍按原方式解析。建议先跑第 1 批。指定后续批次时，服务从清单开头按顺序重放到目标批次，延续原有信誉更新。

## 第 2 步　启动全新的本地测试链

在 Windows PowerShell 运行 `wsl --list --verbose`。若没有 Ubuntu，在**管理员 PowerShell** 运行以下命令，按 Windows 提示重启，然后首次打开 Ubuntu 创建 Linux 用户。

```powershell
wsl --install -d Ubuntu
```

以下命令都在 **Ubuntu** 中执行。使用空的工作目录创建独立 ChainMaker 网络。准备源码需要能访问 ChainMaker 的 Git 服务和 Go 依赖仓库。

```bash
sudo apt update
sudo apt install -y build-essential git curl openssl unzip ca-certificates golang-go
go version
```

ChainMaker 2.3.7 要求 Go 1.20 或更高版本。Ubuntu 24.04 的系统软件包满足这个要求。若 `go version` 显示较旧的版本，先安装新版 Go，再继续。

```bash
mkdir -p "$HOME/multimodal-chain"
cd "$HOME/multimodal-chain"
git clone --depth 1 --branch v2.3.7 https://git.chainmaker.org.cn/chainmaker/chainmaker-go.git
git clone --depth 1 --branch v2.3.5 https://git.chainmaker.org.cn/chainmaker/chainmaker-cryptogen.git
export CM="$HOME/multimodal-chain/chainmaker-go"

cd "$HOME/multimodal-chain/chainmaker-cryptogen"
make
cd "$CM/tools"
ln -s ../../chainmaker-cryptogen/ .

cd "$CM/scripts"
./prepare.sh 4 1
./build_release.sh
./cluster_quick_start.sh normal

cd "$CM/tools/cmc"
mkdir -p "$CM/bin"
go build -o "$CM/bin/cmc" .
```

`4 1` 表示在这台机器上搭 4 个区块链节点、1 条链。`prepare.sh` 询问共识类型、日志级别和 Docker 虚拟机时，逐次按 Enter 使用默认值 TBFT、INFO、NO。程序里的 50 个 agent 仍由 Windows 上的链下服务调度。默认链 ID 是 `chain1`，第一个节点的 gRPC 端口通常是 `12301`。用 `ss -ltn | grep 12301` 检查端口，用 `"$CM/bin/cmc" --help` 确认客户端可运行。若启动时报告端口冲突，查看新网络的节点配置，确认它使用空闲端口，并在下一步同步修改 `node_addr`。如果 Git 服务要求登录，请先使用自己的长安链开源平台账号取得源码访问权限。 [ChainMaker 2.3.7 命令行搭链文档](https://docs.chainmaker.org.cn/v2.3.7/html/quickstart/%E9%80%9A%E8%BF%87%E5%91%BD%E4%BB%A4%E8%A1%8C%E4%BD%93%E9%AA%8C%E9%93%BE.html)

## 第 3 步　生成这条链的 SDK 配置

证书相当于在测试链上的身份凭据。下面以新网络的第一个组织管理员作为演示客户端和结果提交者，四个组织管理员用于首次部署合约。Ubuntu 中继续执行：

```bash
export LAB="$HOME/multimodal-chain"
export CM="$LAB/chainmaker-go"
export CMC="$CM/bin/cmc"

SIGN_KEY="$CM/build/crypto-config/wx-org1.chainmaker.org/user/admin1/admin1.sign.key"
test -n "$SIGN_KEY" && test -f "$SIGN_KEY" && printf '%s\n' "$SIGN_KEY"
```

上一步应打印新生成的 `admin1.sign.key` 路径。如果没有输出，运行 `find "$CM" -type f -name 'admin1.sign.key'`，找到新网络第一个组织的管理员签名文件，再令 `SIGN_KEY` 等于它的绝对路径。确认后执行：

```bash
ADMIN_DIR="$(dirname "$SIGN_KEY")"
ORG_1="$(dirname "$(dirname "$ADMIN_DIR")")"
CRYPTO_ROOT="$(dirname "$ORG_1")"
test -f "$ADMIN_DIR/admin1.tls.crt" && test -f "$ORG_1/ca/ca.crt"

cat > "$LAB/sdk_config.yml" <<EOF
chain_client:
  chain_id: chain1
  org_id: wx-org1.chainmaker.org
  user_key_file_path: "$ADMIN_DIR/admin1.tls.key"
  user_crt_file_path: "$ADMIN_DIR/admin1.tls.crt"
  user_sign_key_file_path: "$ADMIN_DIR/admin1.sign.key"
  user_sign_crt_file_path: "$ADMIN_DIR/admin1.sign.crt"
  retry_limit: 10
  retry_interval: 500
  nodes:
    - node_addr: "127.0.0.1:12301"
      conn_cnt: 1
      use_tls: true
      trust_root_paths:
        - "$ORG_1/ca"
      tls_host_name: chainmaker.org
  rpc_client:
    max_receive_message_size: 16
    max_send_message_size: 16
    send_tx_timeout: 30
    get_tx_timeout: 30
EOF

ADMIN_KEYS=()
ADMIN_CERTS=()
for n in 1 2 3 4; do
  org_admin="$CRYPTO_ROOT/wx-org${n}.chainmaker.org/user/admin1"
  test -f "$org_admin/admin1.sign.key" && test -f "$org_admin/admin1.sign.crt" || break
  ADMIN_KEYS+=("$org_admin/admin1.sign.key")
  ADMIN_CERTS+=("$org_admin/admin1.sign.crt")
done
printf 'Deployment identities available: %s\n' "${#ADMIN_KEYS[@]}"
KEYS="$(IFS=,; printf '%s' "${ADMIN_KEYS[*]}")"
CERTS="$(IFS=,; printf '%s' "${ADMIN_CERTS[*]}")"
```

应打印 `Deployment identities available: 4`。如果不是 4，先查找另外三个组织的证书和密钥并核对目录结构。后面的部署命令在**同一个 Ubuntu 终端**运行，以便继续使用 `KEYS` 和 `CERTS`。如遇 TLS 名称校验失败，用 `openssl x509 -in <节点的TLS证书路径> -noout -ext subjectAltName` 确认 `tls_host_name`，并核对连接端口和 CA 路径。

## 第 4 步　编译和部署新合约

回到 Windows PowerShell，把这次新增的 Solidity 文件送到 Ubuntu。这个方法也适用于 WSL 访问不到 Windows 的 `Y:` 映射盘时。

```powershell
Set-Location 'Y:\SMLM\TruthFinder-Multimodel'
wsl.exe -d Ubuntu --exec bash -lc 'mkdir -p "$HOME/multimodal-chain/contract"'
Get-Content -Raw .\chainmaker_oracle\contract\MultimodalOracle.sol |
    wsl.exe -d Ubuntu --exec bash -lc 'cat > "$HOME/multimodal-chain/contract/MultimodalOracle.sol"'
```

回到 Ubuntu 终端，执行下面的命令。示例编译器用于 x86-64 Ubuntu（`uname -m` 显示 `x86_64`）。它用 Istanbul 指令集生成合约字节码，适配旧版 EVM。ABI 文件描述合约可调用的方法和参数。

```bash
curl -fL https://github.com/ethereum/solidity/releases/download/v0.8.20/solc-static-linux -o "$LAB/solc-0.8.20"
chmod +x "$LAB/solc-0.8.20"
"$LAB/solc-0.8.20" --version
"$LAB/solc-0.8.20" --evm-version istanbul --via-ir --optimize --abi --bin \
  -o "$LAB/contract/build" "$LAB/contract/MultimodalOracle.sol"

"$CMC" client contract user create \
  --contract-name=multimodal_oracle --runtime-type=EVM --version=1.0.0 \
  --byte-code-path="$LAB/contract/build/MultimodalOracle.bin" \
  --abi-file-path="$LAB/contract/build/MultimodalOracle.abi" \
  --sdk-conf-path="$LAB/sdk_config.yml" \
  --admin-key-file-paths="$KEYS" --admin-crt-file-paths="$CERTS" --sync-result=true
```

部署成功后，测试读取合约。刚部署时没有待处理请求，合约返回 `missing`，这版 CMC 通常将它显示为 `[missing]`。

```bash
"$CMC" client contract user get --contract-name=multimodal_oracle --method=nextRequest \
  --abi-file-path="$LAB/contract/build/MultimodalOracle.abi" --sdk-conf-path="$LAB/sdk_config.yml" --params='[]'
printf '%s\n' "$CMC" "$LAB/sdk_config.yml" "$LAB/contract/build/MultimodalOracle.abi"
```

将最后打印的三个路径填入 Windows 的 `chainmaker_oracle/config.json`，分别替换 `chain.command` 的最后一项、`chain.sdk_config`、`chain.abi_file`。这些是 **Ubuntu 路径**。如果 Ubuntu 发行版名字有版本后缀，按 `wsl --list --verbose` 的输出修改 `chain.command` 的发行版名称。

## 第 5 步　用三个 PowerShell 窗口跑通一次请求

三个窗口都先进入 `Y:\SMLM\TruthFinder-Multimodel`。

**窗口 A** 启动文件服务。窗口保持打开。

```powershell
.\.venv\Scripts\python.exe -m chainmaker_oracle serve
```

**窗口 B** 启动链下监听服务。这里继续使用原有 agent 的 DeepSeek 工具调用，需要可用的 API key。在这个终端设置环境变量，然后启动服务。下面的提示以掩码方式输入 key。

```powershell
$secret = Read-Host '输入你的 DeepSeek API key' -AsSecureString
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
Remove-Variable secret
.\.venv\Scripts\python.exe -m chainmaker_oracle listen
```

**窗口 C** 提交一笔视频请求并查询这个请求的状态。

```powershell
$request = (.\.venv\Scripts\python.exe -m chainmaker_oracle submit video 1 video | ConvertFrom-Json)
$request
.\.venv\Scripts\python.exe -m chainmaker_oracle status $request.request_id
```

先看到 `pending` 时，等窗口 B 打印处理结果，再次运行 `status`。状态为 `completed` 时，取回结果并校验：

```powershell
$result = (.\.venv\Scripts\python.exe -m chainmaker_oracle status $request.request_id | ConvertFrom-Json)
Invoke-WebRequest -Uri $result.result_uri -OutFile .\chainmaker_oracle\published\first-result.json
(Get-FileHash .\chainmaker_oracle\published\first-result.json -Algorithm SHA256).Hash.ToLowerInvariant() -eq $result.result_sha256
Get-Content -Raw -Encoding utf8 .\chainmaker_oracle\published\first-result.json
```

哈希一致时返回 `True`。JSON 中的 `results` 包含该批次在指定模态下的所有对象，每个已选中的结果附有 `source_id`、媒体 `uri` 和 `sha256`。可以把媒体地址粘贴到浏览器查看或下载。默认地址只能在本机访问。需要从另一台设备访问时，把结果服务部署到该设备可访问的位置，并在提交请求前把 `publication.public_base_url` 改成对应的 URL。

## 常见排查

| 现象 | 检查方法 |
| --- | --- |
| `inspect` 显示缺少文件 | 核对清单的原始文件目录，先使用示例中准备好的批次。 |
| `failed` 且为 `unknown_batch`、`missing_modality` 或 `incomplete_roster` | 用 `inspect` 核对数据集 ID、批次、模态及该批的 50 个来源，然后提交新请求。 |
| `pending`，日志提示 DeepSeek、模型或 FFmpeg 错误 | 核对 API key、原有模型路径和 Python 环境。若已有 FFmpeg，可在 `replay.ffmpeg` 中填入 Windows 可执行文件路径。待处理请求在修复后会重试。 |
| CMC 报 SDK 或 TLS 错误 | 先在 Ubuntu 终端运行第 4 步的只读查询，核对节点、证书和 ABI。 |
| CMC 报 `reporter only` | 用部署合约时的 SDK 签名身份运行监听服务。结果提交权限在构造时绑定给部署者。 |

合约保存待处理队列的位置。监听服务重启后会继续查询最早的待处理请求。如果提交结果时连接中断，服务在同一个进程里会保留已生成的结果并重试。内容文件和结果清单保存在 `chainmaker_oracle/published/`，演示期间保留该目录并运行文件服务。

本地单元测试可用 `python -m unittest -v chainmaker_oracle.test_oracle` 执行，建议使用项目现有虚拟环境的 Python。ChainMaker 安装和版本信息可查阅官方文档。 [ChainMaker 文档](https://docs.chainmaker.org.cn/) · [官方 ChainMaker 仓库](https://git.chainmaker.org.cn/chainmaker/chainmaker-go)
