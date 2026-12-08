# 第五章批次算术证明

当前 SemanticTruth 证明入口是 `SemanticTruthFinder(enable_zk_proof=True).process_batch()`。
`core/semantic_proof.py` 生成 C_NUM、C_TXT、C_REL 的约束，`core/fixed_point_circuit.py`
提供范围受限的定点运算。SBERT 向量作为见证输入。C_TXT 在电路中检查私有报告的
UTF-8 编码，并按现有正则规则约束数字提取的数量、顺序、符号和数值，支持 Unicode 十进制数字。

公开信号包含有效标志、批次上下文绑定、最终数值答案、选中文本的 UTF-8 分块、
更新后的来源信誉和输出绑定。原始报告、其他候选文本、旧 Beta 状态及中间值为私有输入。
默认 proof bundle 不导出原始 DataFrame 行。

全局 SCALE 为 10^12，定点算术使用 80 位范围约束，超出范围会明确报错。
文本数字从原始十进制字符串直接舍入到该精度，使用最近偶数舍入，避免先转浮点再缩放的二次舍入。
文本字节分块与有限域绑定单独编码。除法约束整数商与余数，平方根约束整数平方根。
高斯衰减采用区间缩减、六阶 Taylor 多项式和十次平方，八倍尺度以外的尾部量化为零。
开启证明时，主算法直接使用这套定点运算产生的答案和状态，公开输入与见证采用同一计算结果。
关闭证明时继续采用原有浮点算法。局部测试对两者进行精度对照。

在项目根目录运行现有检查文件中的第五章测试。

```powershell
& .\.venv\Scripts\python.exe -m unittest -v test_semantic_truth_paper_alignment.TestSemanticProofRules test_semantic_truth_paper_alignment.TestTextNumberCircuit test_semantic_truth_paper_alignment.TestSemanticProofExports test_semantic_truth_paper_alignment.TestSemanticProofGroth16
```

也可以在本目录运行 `node test_zkp.js`。首次设置包含本地 Groth16 设置与随机贡献，可能需要数分钟。
`TRUTHFINDER_SNARK_THREADS` 控制并行线程数，默认为 4。

每种电路容量的产物保存在 `snarkjs_artifacts/semantic_batch_v1_<源码SHA256>/`。
manifest 核对源码、编译器、依赖锁文件、R1CS、WASM、密钥及 Solidity 文件。
源码变化或产物损坏会使缓存失效。每个目录导出配套的 `Groth16Verifier.sol` 和
`SemanticResultRegistry.sol`，其公开信号数量由对应电路生成。

Schnorr 后端仅用于声明认证。`verify_proof_package()` 默认要求算术证明，验证声明认证需显式
传入 `require_arithmetic=False`。比较脚本中 SemanticTruth 使用批次 Groth16 证明，基线方法的
声明认证单独标注验证范围。

## 历史组件资料

下面的说明以及 `hybrid_truth_finder.circom`、固定 N4 合约和旧验证文档属于历史组件示例。
当前第五章证明采用上面的动态批次电路和对应目录导出的合约。

## 概述

本目录包含用于证明Hybrid Truth Finder算法正确性的Circom零知识证明电路。

## 文件说明

- `hybrid_truth_finder.circom`: 主电路文件，包含所有证明组件
- `test_zkp.js`: JavaScript测试脚本，用于验证电路的正确性
- `zkp_verification.md`: 详细的验证文档和数学证明
- `README.md`: 本文件

## 快速开始

### 1. 安装依赖

```bash
npm install circom circomlib snarkjs
```

### 2. 运行测试

```bash
node test_zkp.js
```

### 3. 编译电路

```bash
circom hybrid_truth_finder.circom --r1cs --wasm --sym
```

### 4. 生成和验证证明

参考 `zkp_verification.md` 中的详细说明。

## 电路组件

### 核心证明组件

1. **WeightedAverage**: 证明加权平均计算的正确性
2. **WeightedVoting**: 证明加权投票的正确性
3. **ReliabilityUpdate**: 证明可靠性更新的正确性
4. **HybridTruthFinderProof**: 组合所有证明的主电路

### 辅助组件

- 基本算术运算（乘法、加法、减法、除法）
- 比较运算（相等、大于）
- 聚合运算（求和、最大值查找）
- 特殊函数（绝对值、erfc近似）

## 正确性保证

### 完整性（Completeness）

如果计算正确，证明应该被接受。

### 可靠性（Soundness）

如果计算错误，证明应该被拒绝。

### 零知识性（Zero-Knowledge）

验证者除了知道证明为真外，不获得任何额外信息。

## 数学证明

详细的数学证明请参考 `zkp_verification.md`。

## 注意事项

1. **定点数精度**：电路使用定点数进行除法运算，需要注意精度问题
2. **erfc近似**：erfc函数使用多项式近似，可能存在一定误差
3. **约束数量**：电路约束数量较大，生成证明可能需要较长时间

## 性能优化

1. 减少约束数量
2. 使用更高效的组件
3. 并行计算
4. 近似优化

## 贡献

欢迎提交问题和改进建议。
