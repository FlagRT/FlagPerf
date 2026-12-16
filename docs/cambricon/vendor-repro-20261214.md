# 寒武纪 MLU590 厂商问题记录（复现包）

日期：2026-12-14。环境：HWJ_0，MLU590-M9，驱动 v6.5.52，cnmon 6.5.52，镜像
`cambricon-base/pytorch:v26.04.0-torch2.10.0-torchmlu1.32.2-ubuntu24.04-py312-202611`
（torch 2.10.0+cpu，torch_mlu 1.32.2，CNRT 7.7.3，CNNL 2.2.10，CNCL 1.30.6）。

## 结论

在已验证的范围内（Base FP32/BF16、2 卡通信、Training 五类任务、Operation smoke、
Inference record→import）**未发现需要交厂商的算子/运行时缺陷**。以下为观察到的
栈行为与边界，均在适配层如实处理并记录（不是缺陷报告，供后续探针参考）。

## 观察项（栈行为）

1. **CTypes 行为（镜像内 Python 3.12）**：
   - `int(c_size_t 实例)` 把原始字节当十进制字符串解析并抛 `ValueError`；
   - `c_size_t(c_size_t 实例)` 嵌套构造抛 `TypeError`；
   - 未设 `restype` 的 ctypes 函数返回 `None`；
   - torch_mlu 加载后的测量子进程内 `cnrtMemcpyAsync` / `cnrtQueueSync` 的 rc 返回 `None`
     （独立探针 rc=0）。
   → 适配层（cnapi.py）：`.value` 提取、显式 `restype=c_int`、None 视为未知成功并以全量
   memcmp 校验兜底；pinned-async 点按同步拷贝 + `cnrtSyncDevice` 执行并在合同声明。

2. **cnrt 符号面（libcnrt 7.7.3）**：无 `cnrtGetDeviceUUID`/`cnrtDeviceGetPCIBusId`/
   `cnrtCanDeviceAccessPeer`/`cnrtEnablePeerAccess` 符号；身份用 `torch.mlu`
   `device_properties(N).uuid`（与 cnmon UUID 逐字一致，分配归属已验证）；peer 拷贝走
   `cnrtMemcpyPeer`，以 16 字节探针拷贝作为门禁。memcpy kind 序：H2D=0 / D2D=1 / D2H=2。

3. **进程组**：`cncl` 后端仅支持 mlu+cpu；纯 `cncl` 在 CPU 张量广播处报
   “No backend type associated with device type cpu”。正确用法为混合后端
   `cpu:gloo,mlu:cncl`（实测 2 rank allreduce / P2P / DDP 全部通过）。

4. **kineto 采集**：torch.profiler + PrivateUse1 输出真实 kernel 行（`cat='kernel'`）+
   `privateuse1_runtime` + `ac2g`；trace 含 `Overlap Analysis` 进程与 `Spans` TraceSpan 轨道
   （已登记进契约 roles）。

5. **容器环境**：镜像内无 cnmon（宿主导出可达）；宿主 docker0 bridge 不可用，容器需
   `--network=none`；系统 `/usr/bin/python3` 无 torch，venv 在
   `/torch/venv3/pytorch/bin/python3`。

## 1. log_softmax BF16 backward：daily 形状下 2/10240 元素超差（边界精度）

Operation daily 规模矩阵（2026-12-15，seed 2026）在 `log_softmax BF16` 的 backward
probe（形状 `(1, 1024, 10)`，LogSoftmax(dim=1)，grad 来自二次前向）发现 2/10240 元素
超过 atol=0.02 + rtol=0.08×|ref| 预算，max_abs 0.204（该元素的 |ref| 接近 0——相对
预算失效，绝对误差主导）。forward probe（同形状 10240 元素）通过（max_abs 0.031 ≤
atol+rtol×|ref|）。

最小复现（随机 grad，5 trials）：**未复现**（0/10240 bad，max_abs 0.0096–0.0172）——
失败是 seed/scale 边界触发：梯度元素接近 0 时 bf16 舍入误差相对预算放大。smoke 规模
（该形状在 smoke 矩阵）通过。

**处理**：daily 规模如实 failed（原样保留证据）；不注册面不改变（log_softmax 本身
仍可用，forward 精度正常）；供厂商参考的 grad 通道精度观察。

## 2. FlagGems 5.3.5 在 MLU 上可用（结论修正）

此前“FlagGems 不可用”的结论只基于锁定主镜像（`cambricon-base/pytorch:v26.04.0-…`
无 flag_gems 包）。**修正（2026-12-15）**：`flagos-runtime-cambricon-neuware4.7.2:2.1.2`
镜像（torch 2.11 / torch_mlu 1.33.1）**内含 flag_gems 5.3.5**，且在 MLU 上实测可用：

- `flag_gems.enable()` 后 `abs/relu`（逐元素）与 bf16 matmul 全部通过 FlagGems 注册
  路径执行，数值与 CPU 参考一致（abs/relu 误差 0.0）；
- 配套 triton 具备 mlu 后端（主镜像 triton 3.4.0+mlu2.0.3 同样具备）。

**含义**：FlagGems 路径在 Cambricon MLU 上技术可行。锁定主镜像（torch 2.10）无该包，
完整 flaggems profile 注册需要以 flagos-runtime 镜像建立第二 runtime profile（后续工作）；
本 PR 的 Operation flaggems oplib 维持 dependency-blocked（主镜像无包），备用镜像可用性
如实记录于此。

## 待探测（尚未形成注册项）

- FP16 / FP64 / TF32 / INT8 在 Base 计算路径的精度与可用性（CNNL 支持面未探）；
- 8 卡通信正式口径与 Toolkit 全量（空闲窗口后补测，如发现问题将追加到本文件）。
