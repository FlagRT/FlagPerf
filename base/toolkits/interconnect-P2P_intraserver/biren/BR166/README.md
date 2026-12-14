# 壁仞 BR166 单机 P2P 带宽 实验

本 Case 通过隔离子进程调用 `suMemcpyPeerAsync` 测量单机内跨卡 P2P：单向写（源上下文提交）、单向读（目的上下文拉取）逐有序方向单独运行；双向带宽以两线程并发两方向测量（分子为两份 payload，样本取双向均完成的逐对最大值）。每个点先做一次同步校验拷贝并全量回读 memcmp。

- 指标：`multiplier*payload / median_ns` 或 `2*M*N*K/median_ns/1000`，单位 GB/s。
- 正确性/数据校验（每点全量 memcmp 校验；canAccessPeer/EnablePeerAccess 门禁）在计时窗口之外，失败按失败点保留、不贡献数值。

## 运行与判定

先按 [Toolkit 总说明](../../../_common/biren/BR166/README.md#从宿主运行) 准备镜像、宿主权限与结果目录写权限。
以下命令从仓库根目录执行，可先加 `--dry-run` 核对计划。card_3 是坏卡，示例命令不要照抄卡号。

```bash
bash base/toolkits/interconnect-P2P_intraserver/biren/BR166/main.sh   --physical-device-ids 2,6   --allow-candidate-runtime --privilege-command 'sudo -n'   --repeat 5   --result-root base/result/biren-toolkit
```

`main.sh` 将参数原样转发给宿主 facade `base/run.py toolkit run`。物理卡号不是容器序号，
每轮运行前须核实空闲状态、UUID 与 PCI 映射。监控默认开启并与计时同窗。

判定沿用三层状态：测量层要求子进程退出码为零、三层身份门一致、正值有限样本与（每点全量 memcmp 校验；canAccessPeer/EnablePeerAccess 门禁）正确性/数据校验通过；
监控层要求每个计时目标至少 10 个完整位于真实测量窗口内的有效样本，不足保持 partial；
诊断层为厂商工具链合规校验。三层全部通过 Case 才为 passed。重复指独立子进程；
五次重复组 CV（ddof=1）与进程内 CV（ddof=0）分开计算，报告以 CV > 5% 标记 unstable；
稳定性结论不改变测量状态，也不扩大 runtime 的验证范围。

完整契约、工具来源、证据目录与权限路径见 [Toolkit 总说明](../../../_common/biren/BR166/README.md)。
