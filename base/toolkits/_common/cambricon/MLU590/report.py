# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
"""Deterministic Markdown/SVG views of Cambricon MLU590 Toolkit evidence.

报告是 JSON 证据的确定性视图，结构与 PPU/P800 Toolkit 报告同族（技术摘要/
环境与运行边界/双层结论/分域明细/健康与证据完整性/方法口径/限制/证据索引）。
章节中的事实陈述由 manifest 状态推导，不引入新的判定，也不做新的测量。
"""
from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path
import statistics

from .contract import CASES, COMPUTE_CASES
from .evidence import index, reference, sha256, verify_sources, write_json

REPORT_SCHEMA_VERSION = 1

STATUS_TEXT = {"passed": "通过", "partial": "部分完成", "failed": "失败",
               "not-run": "未执行", "unsupported": "不支持", "missing": "缺失"}

CASE_DISPLAY = {
    "computation-FP32": "FP32 算力（Base 层已注册，工具包无厂商 BLAS 入口）",
    "interconnect-h2d": "H2D 带宽（pageable / pinned）",
    "interconnect-d2h": "D2H 带宽（pageable / pinned）",
    "interconnect-h2d-latency": "H2D 拷贝时延（四档扫点）",
    "interconnect-d2h-latency": "D2H 拷贝时延（四档扫点）",
    "main_memory-bandwidth": "设备内存带宽（runtime memcpy）",
    "main_memory-capacity": "显存容量（torch.mlu identity 静态查询）",
    "interconnect-P2P_intraserver": "单机 P2P 带宽",
    "interconnect-P2P_intraserver-latency": "单机 P2P 时延",
}

MODE_DISPLAY = {
    "pageable-sync": "pageable 同步拷贝",
    "pinned-async": "pinned 拷贝",
    "d2d-runtime": "runtime memcpy D2D（1×载荷）",
    "d2d-scopy": "d2d-scopy（无注册路线）",
    "uni-write": "单向写（源上下文提交）",
    "uni-read": "单向读（目的上下文拉取）",
    "bi-write": "双向并发",
    "latency": "P2P 时延",
    "gemm": "GEMM",
    "capacity-query": "容量查询",
}

FAMILIES = (
    ("computation", "算力：无工具包测量点",
     "MLU590 工具包不注册计算精度测量点：CNNL 算子精度经 Base torch 路径认证"
     "（FP32 rel <= 1.1e-7，BF16 rel <= 6.1e-3，2026-12-14）；工具包承载数据面基准。"),
    ("transfer", "H2D 与 D2H：pageable 同步与 pinned 两条路径",
     "H2D 与 D2H 按方向、路径分别测量。pageable 调用同步 cnrtMemcpy，"
     "pinned 使用 cnrtHostMalloc、同步拷贝和设备屏障。"),
    ("latency", "拷贝时延扫点与 P2P 时延",
     "H2D/D2H 时延为四档载荷（512 B、4 KiB、64 KiB、1 MiB）× 两条路径的拷贝 API "
     "提交至同步完成时延；P2P 时延为 64 KiB 的 cnrtMemcpyPeer 完成时延。"
     "均为 API 完成语义，不是纯 kernel 时间。"),
    ("p2p", "单机 P2P 覆盖所选物理卡的有向组合",
     "P2P 按有序卡对分别测量。单向写由源卡提交，单向读由目标卡提交。"
     "双向写记录两份载荷的总带宽。"),
    ("memory", "设备内存带宽与显存容量",
     "设备内存带宽只保留 runtime memcpy 一条路径（按拷贝吞吐计 1×载荷；"
     "d2d-scopy 无注册路线）。容量取首张选中卡的 torch.mlu 查询值。"),
)


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def md(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    return ["| " + " | ".join(map(md, headers)) + " |", "| " + " | ".join("---" for _ in headers) + " |"] + [
        "| " + " | ".join(map(md, row)) + " |" for row in rows]


def status_text(value):
    if value is None or value == "":
        return "未记录"
    return STATUS_TEXT.get(str(value), str(value))


def human_ts(value):
    text = str(value or "").replace("T", " ").split(".")[0].rstrip("Z")
    return text + " UTC" if text else "未记录"


def fmt_duration(seconds):
    try:
        total = float(seconds)
    except (TypeError, ValueError):
        return "—"
    if total < 60:
        return f"{total:.2f} s"
    return f"{int(total // 60)} min {total - 60 * int(total // 60):.1f} s"


def case_display(case):
    return CASE_DISPLAY.get(case, case)


def family_of(case):
    if case.endswith("-latency"):
        return "latency"
    if case.startswith("computation-"):
        return "computation"
    if case == "interconnect-P2P_intraserver":
        return "p2p"
    if case.startswith("interconnect-"):
        return "transfer"
    if case.startswith("main_memory-"):
        return "memory"
    return "other"


def metric_summary(metrics):
    if not metrics:
        return "无有效指标"
    by_metric = defaultdict(list)
    for entry in metrics:
        by_metric[entry["field"], entry["unit"]].append(float(entry["value"]))
    parts = []
    for (field, unit), values in sorted(by_metric.items()):
        parts.append(f"{field} n={len(values)}，{min(values):.3f}–{max(values):.3f} {unit}，"
                     f"中位数 {statistics.median(values):.3f}")
    return "；".join(parts)


def case_scope(case, value):
    targets = value.get("targets", [])
    if case == "interconnect-P2P_intraserver":
        return f"{len(targets)} 个有向 pair 目标"
    if case == "interconnect-P2P_intraserver-latency":
        return f"{len(targets)} 个时延目标"
    if case.endswith("-latency"):
        return f"{len(targets)} 个时延扫点目标"
    return f"{len(targets)} 个测量目标"


def case_limits(value):
    errors = [md(t.get("target")) + "：" + md(t["error"])
              for t in value.get("targets", []) if t.get("error")]
    return "；".join(errors) if errors else "—"


def label(point):
    s = "card " + str(point.get("source", "?"))
    if "destination" in point:
        s += " to " + str(point["destination"])
    mode = point.get("mode")
    if mode in MODE_DISPLAY:
        s += " / " + MODE_DISPLAY[mode]
    if "dtype" in point:
        s += " / " + point["dtype"]
    if "bytes" in point:
        s += " / " + str(point["bytes"]) + " B"
    return s


def bars(title, rows, unit):
    if not rows:
        return None
    width, left, line = 1100, 420, 30
    height = 100 + len(rows)*line
    top = max(v for _, v in rows) or 1
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>', '<g font-family="sans-serif" font-size="13" fill="#263247">',
           f'<text x="20" y="28" font-size="18">{escape(title)} ({escape(unit)})</text>',
           f'<line x1="{left}" y1="50" x2="{left}" y2="{height-30}" stroke="#b7c0ca"/>',
           f'<text x="{left}" y="{height-10}">0</text>']
    for i, (name, value) in enumerate(rows):
        y = 60+i*line
        length = 530*value/top
        svg += [f'<text x="16" y="{y+15}">{escape(name)}</text>',
                f'<rect x="{left}" y="{y}" width="{length:.3f}" height="20" fill="#3873a5"/>',
                f'<text x="{left+length+8:.3f}" y="{y+15}">{value:.6g}</text>']
    return "\n".join(svg+["</g></svg>\n"])


def timeline(title, samples, key, unit):
    valid = [(i, s["values"][key]) for i, s in enumerate(samples) if s.get("valid") and key in s.get("values", {})]
    high = max((v for _, v in valid), default=1) or 1
    width, height = 1100, 260
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           '<rect width="100%" height="100%" fill="white"/>', '<g font-family="sans-serif" font-size="11" fill="#263247">',
           f'<text x="15" y="25" font-size="16">{escape(title)} ({unit})</text>',
           '<line x1="45" x2="1060" y1="215" y2="215" stroke="#b7c0ca"/>']
    prior = None
    for i, sample in enumerate(samples):
        x = 60 + i*1000/max(1, len(samples)-1)
        val = sample.get("values", {}).get(key) if sample.get("valid") else None
        svg.append(f'<text x="{x:.2f}" y="237" text-anchor="middle">S{i+1:02d}</text>')
        if val is None:
            svg.append(f'<text x="{x:.2f}" y="130" text-anchor="middle" fill="#a12c2c">N/A</text>')
            prior = None
            continue
        y = 210 - float(val)/high*145
        if prior is not None:
            svg.append(f'<line x1="{prior[0]:.2f}" y1="{prior[1]:.2f}" x2="{x:.2f}" y2="{y:.2f}" stroke="#3873a5"/>')
        svg += [f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="#3873a5"/>',
                f'<text x="{x:.2f}" y="{y-9:.2f}" text-anchor="middle">{val:g}</text>']
        prior = (x, y)
    return "\n".join(svg+["</g></svg>\n"])


def generate(root):
    root = Path(root).resolve()
    summary = read(root / "summary.json", {})
    manifest = read(root / "toolkit-evidence/manifest.json", {})
    if summary.get("suite") != "cambricon-mlu-toolkit" or manifest.get("schema_version") != 1:
        raise ValueError("not a supported Cambricon Toolkit result")
    cases = manifest.get("cases", {})
    recorded_contract = read(root / "toolkit-evidence/toolkit-contract.json", {}) or {}
    revision = recorded_contract.get("measurement_revision")
    excluded_capabilities = recorded_contract.get("excluded_capabilities")
    if not isinstance(excluded_capabilities, dict):
        excluded_capabilities = {}
    excluded_rows = [["排除能力：" + key, reason] for key, reason in sorted(excluded_capabilities.items())]
    assets = []
    (root / "report-assets").mkdir(exist_ok=True)
    def asset(name, svg):
        if svg is None:
            return None
        p = root / "report-assets" / name
        p.write_text(svg, encoding="utf-8")
        assets.append(reference(p, root))
        return p.relative_to(root).as_posix()

    ordered = [c for c in CASES if c in cases] + sorted(c for c in cases if c not in CASES)
    measurements = Counter(str(cases[c].get("measurement_status", "missing")) for c in ordered)
    monitoring = Counter(str(cases[c].get("monitoring_status", "missing")) for c in ordered)
    diagnoses = Counter(str(cases[c].get("diagnosis_status", "missing")) for c in ordered)
    statuses = Counter(str(cases[c].get("status", "missing")) for c in ordered)
    overall = manifest.get("status", summary.get("status", "failed"))

    lines = [
        "# Cambricon MLU590 Toolkit 实验报告",
        "",
        "## 技术摘要",
        "",
        f"- **总体状态：{status_text(overall)}（`{overall}`）。** 本报告只整理已保存证据，不重新判定硬件结果。",
        f"- **测量层：** {len(ordered)} 个 Case 中，通过 {measurements['passed']}、部分完成 {measurements['partial']}、失败 {measurements['failed']}。",
        f"- **作证监控层：** 完整 {monitoring['passed']}、部分完成 {monitoring['partial']}、未执行 {monitoring['not-run']}。",
        f"- **合规诊断层：** 通过 {diagnoses['passed']}、未执行 {diagnoses['not-run']}、失败 {diagnoses['failed']}。"
        "诊断层语义为工具链合规校验（measure 子进程 UUID 身份对账 + 数据校验 + "
        "契约覆盖率校验 + cnmon 健康观测）；本工具链不提供 DMI 式阈值判定工具。",
        f"- **最终 Case 状态：** 通过 {statuses['passed']}、部分完成 {statuses['partial']}、失败 {statuses['failed']}。",
    ]
    if revision == 2:
        lines += ["- **历史测量说明**　第 2 版仅验证最终载荷，无法确认每次传输均已完成。"]
    elif revision != 3:
        lines += ["- **历史测量说明**　本轮没有第 2 版测量合同。旧 D2H 目标可能已含期望值，"
                  "旧双向 P2P 耗时可能按排序后的样本配对。请重新测量后再引用这两项结果。"]
    scale = manifest.get("settings", {}) or {}
    scale_items = [k for k in ("matrix_size", "payload_mib", "p2p_bytes", "compute_samples",
                               "transfer_samples", "latency_samples", "p2p_samples", "warmup", "minimum_seconds", "repeat") if k in scale]
    if scale_items:
        lines.append("- **本轮规模口径：** " + "，".join(f"{k}={scale[k]}" for k in scale_items)
                     + "（settings 原值；跨 run 比较性能前先对齐口径，不同规模的数值不可直接互比）。")
    if overall == "partial" and measurements["passed"] == len(ordered) and ordered:
        gaps = []
        if monitoring["partial"] or monitoring["failed"]:
            gaps.append("监控证据不完整或采集失败")
        if any(t.get("error") for c in ordered for t in cases[c].get("targets", [])):
            gaps.append("存在带错误记录的执行目标")
        lines.append(f"- **关键解释：** 本轮所有性能测量均形成有效指标；已记录的证据缺口包括：{'、'.join(gaps)}。")
    if summary.get("error"):
        lines += [f"- **执行错误：** {md(summary['error'])}"]
    lines += ["", "## 环境与运行边界", ""]
    lines += table(["项目", "本轮事实"], [
        ["运行 ID", summary.get("run_id", "未记录")],
        ["套件", summary.get("suite", "未记录")],
        ["厂商 / 芯片", f"{summary.get('vendor', 'cambricon')} / {summary.get('chip', 'MLU590')}"],
        ["选中物理卡", json.dumps(manifest.get("selected_physical_device_ids", []))],
        *(excluded_rows or [["排除能力", "未记录"]]),
        ["上下文 SHA-256", manifest.get("context_sha256", "未记录")],
        ["运行窗口", human_ts(manifest.get("started_at")) + " ～ " + human_ts(manifest.get("finished_at"))],
        ["清理与租约", f"cleanup={summary.get('cleanup_status', 'not-run')}，"
                       f"postflight={summary.get('postflight_status', 'not-run')}，"
                       f"lease_released={summary.get('lease_released')}，"
                       f"qualification={summary.get('qualification_status', 'not-run')}"],
    ])
    lines += ["",
              "运行设置（manifest.settings 原值）：", "",
              "```json",
              json.dumps(manifest.get("settings", summary.get("resolved_plan", {}).get("settings", {})),
                         ensure_ascii=False, sort_keys=True, indent=2),
              "```", "",
              "本报告范围为单机、选中物理卡；不外推到跨机 P2P 或多节点能力。"
              "计算类与数据搬运类的原始监控 timeline、逐样本原值见 [report_monitor.md](report_monitor.md)。", "",
              "## 测量与诊断是两个独立结论", "",
              "`measurement_status` 说明性能命令、指标和设备覆盖；`monitoring_status` 说明同期监控覆盖；"
              "`diagnosis_status` 说明工具链合规校验；最终状态综合三者，三者均通过才为通过。"
              "Cambricon 工具链不提供 DMI 式阈值判定，诊断层采用合规校验语义。", ""]
    lines += table(["Case", "测量", "监控", "诊断", "最终", "指标摘要", "范围", "耗时", "限制/错误"], [
        [title, status_text(cases[c].get("measurement_status")),
         status_text(cases[c].get("monitoring_status")), status_text(cases[c].get("diagnosis_status")),
         status_text(cases[c].get("status")), metric_summary(metrics),
         case_scope(c, cases[c]), fmt_duration(cases[c].get("duration_s")), case_limits(cases[c])]
        for c in ordered for title, metrics in [(case_display(c), cases[c].get("metrics", []))]])
    missing = [c for c in CASES if c not in cases]
    if missing:
        lines += ["", f"本轮未执行（合同定义但未运行）：{'、'.join(case_display(c) for c in missing)}。"]

    def render_case(case, value):
        lines_ = ["", "### " + case_display(case), ""]
        metrics = value.get("metrics", [])
        rows = [[label(m.get("point", {})), m.get("repetition", "query"), m["field"], f"{m['value']:.8g}", m["unit"],
                 m.get("sample_count", "—"), f"{m['sample_cv']:.4%}" if m.get("sample_cv") is not None else "N/A",
                 f"[原始记录](toolkit-evidence/{m['source']})"] for m in metrics]
        if rows:
            lines_ += table(["设备/模式/载荷", "重复", "字段", "值", "单位", "样本数", "样本 CV", "原始来源"], rows)
            for unit in sorted({m["unit"] for m in metrics}):
                chart = asset(case+"-"+unit.replace("/", "-")+".svg", bars(case_display(case),
                    [(m["field"]+" / "+label(m.get("point", {}))+" / R"+str(m.get("repetition", "Q")),
                      m["value"]) for m in metrics if m["unit"] == unit], unit))
                if chart:
                    lines_ += ["", f"![{case}]({chart})", ""]
        else:
            lines_ += ["没有有效性能指标；不得从退出码、库存在性或邻近设备结果推断数值。", ""]
        if case in COMPUTE_CASES:
            for target in value.get("targets", []):
                raw_path = root / "toolkit-evidence/cases" / case / target["target"] / "samples.json"
                raw = read(raw_path, {})
                times = raw.get("samples_ns", [])
                if times:
                    point = target["point"]
                    size = manifest.get("settings", {}).get("matrix_size", 0)
                    rows = [(f"sample {i+1}", 2.0 * size ** 3 / ns / 1000.0) for i, ns in enumerate(times[:25])]
                    name = case+"-"+target["target"].replace("/", "-")+"-samples.svg"
                    chart = asset(name, bars("GEMM first 25 measured samples / "+label(point), rows, "TFLOPS"))
                    lines_ += ["", "前 25 个实测单次调用样本（仅图表截取，完整样本仍保留；"
                               "单次调用为 API 提交至同步完成，含同步开销）：", "",
                               f"![GEMM samples]({chart})", "",
                               f"[完整 samples.json]({raw_path.relative_to(root).as_posix()})", ""]
        groups = defaultdict(list)
        for m in metrics:
            groups[(label(m.get("point", {})), m["field"], m["unit"])].append(m["value"])
        if groups:
            lines_ += ["", "重复组（统计各独立子进程的结果；CV 使用样本标准差 ddof=1；单次内部样本不代替五次重复）：", ""]
            group_rows = []
            for (name, field, unit), values in sorted(groups.items()):
                avg = statistics.mean(values)
                cv = statistics.stdev(values)/abs(avg) if len(values) > 1 and avg else None
                group_rows.append([name, field, len(values), f"{statistics.median(values):.8g}", unit,
                                   f"{cv:.4%}" if cv is not None else "N/A",
                                   "insufficient-repeats" if len(values) < 5 else "unstable" if cv is not None and cv > .05 else "stable-observed"])
            lines_ += table(["点", "字段", "独立重复", "中位数", "单位", "组 CV", "稳定性"], group_rows)
        for target in value.get("targets", []):
            if target.get("error"):
                lines_ += ["", "- " + md(target["target"]) + "：" + md(target["error"])]
        return lines_

    for key, title, blurb in FAMILIES:
        members = [c for c in ordered if family_of(c) == key]
        if not members:
            continue
        lines += ["", "## " + title, "", blurb, ""]
        for case in members:
            lines += render_case(case, cases[case])
    others = [c for c in ordered if family_of(c) == "other"]
    if others:
        lines += ["", "## 其他测量", ""]
        for case in others:
            lines += render_case(case, cases[case])

    lines += ["", "## 健康、拓扑与证据完整性", "",
              f"- 选中物理卡 {json.dumps(manifest.get('selected_physical_device_ids', []))}；"
              f"本轮登记的排除能力：{'、'.join(sorted(excluded_capabilities)) or '未记录'}"
              "（原因与证据见 toolkit-evidence/toolkit-contract.json）。",
              "- 每个执行目标保留命令、stdout/stderr 与 SHA-256；指标与原始输出均可追溯到 toolkit-evidence/cases/。",
              "- 设备身份链：宿主 cnmon 的 UUID/PCI/minor → 容器内仅挂载选中卡节点 → 子进程 "
              "torch.mlu device_properties UUID 回读与宿主 cnmon 记录的 UUID 逐点核对，"
              "不一致即失败（libcnrt 7.7.x 无 PCI 查询符号，身份以 UUID 为准）。",
              "- 同期监控逐卡 timeline 与逐样本原值见 [report_monitor.md](report_monitor.md)；"
              "缺失样本记 N/A，不补零；曲线只连相邻有效样本。",
              "- [Manifest](toolkit-evidence/manifest.json) · [工具 provenance](toolkit-evidence/provenance.json)"
              " · [SHA256 索引](sha256-index.json)", "",
              "## 方法与指标口径", "",
              "- 每个测量点在独立子进程内运行。传输调用 libcnrt 的 cnrtMemcpy 或 cnrtMemcpyPeer，"
              "容量由 torch.mlu 查询首张选中卡。"]
    if revision in (2, 3):
        if revision == 3:
            lines += ["- 第 3 版在每次正式拷贝前用 0xFF 重置目标，完成后用 memcmp 比对完整载荷。"
                      "任一方向或任一样本失败即丢弃该点指标。监控窗口含重置和校验，单次耗时不含这两项。"]
        else:
            lines += ["- 第 2 版在预热后用 0xFF 重置目标缓冲区，在窗口结束后用 memcmp 校验最终载荷。"]
        lines += ["- 各点在样本数与最短窗口均达标后结束。单次耗时从提交拷贝到完成，包含同步开销。",
                  "- 双向写使用独立收发缓冲区。两个线程每轮在屏障处会合，再分别提交，"
                  "两边完成后取本轮较大耗时。实际链路是否重叠需结合设备跟踪判断。",
                  "- 每点时延取样本中位数。带宽用字节数除以中位耗时（ns）得到十进制 GB/s，"
                  "双向写的字节数为两份载荷之和，其余路径计一份。"]
    lines += [
              "- 重复组统计各独立子进程的结果；CV 使用样本标准差 ddof=1；单次内部样本不代替五次重复。", "",
              "## 限制与后续动作", "",
              "- 运行栈保持 candidate；本报告不晋级 runtime，也不替代 Base 双卡 qualification。",
              "- 工具包不注册厂商 BLAS 计算入口：CNNL 精度经 Base torch 路径认证（2026-12-14 探针，"
              "证据见 toolkit-contract.json 与 docs/cambricon/validation.md）；相应计算 Case 如实排除。",
              "- pinned-async 沿用公共模式名，本栈采用同步拷贝和设备屏障。",
              "- MPI 集合通信 Case 未在本轮工具包注册（Base day6 合同另行测量）。"]
    if summary.get("error"):
        lines += [f"- 执行错误：{md(summary['error'])}"]
    for case in ordered:
        for target in cases[case].get("targets", []):
            if target.get("error"):
                lines += [f"- {case_display(case)} / {md(target['target'])}：{md(target['error'])}"]
    lines += ["", "## 原始证据索引", ""]
    for case in ordered:
        lines.append(f"- {case_display(case)}：[metrics](toolkit-evidence/cases/{case}/metrics.json)"
                     f" · [目标目录](toolkit-evidence/cases/{case}/)")
    lines += ["- [Manifest](toolkit-evidence/manifest.json)",
              "- [工具 provenance](toolkit-evidence/provenance.json)",
              "- [Code identity](code-identity.json)",
              "- [Image identity](image-identity.json)",
              "- [Monitor report](report_monitor.md)",
              "- [SHA256 index](sha256-index.json)",
              "", "---", "",
              f"报告生成器 schema：`{REPORT_SCHEMA_VERSION}`。报告是 JSON 证据的确定性视图；"
              "发生冲突时以原始 manifest、command、stdout、stderr 和 SHA-256 为准。", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")
    raw_samples = root / "toolkit-evidence/monitor/samples.jsonl"
    samples = [json.loads(x) for x in raw_samples.read_text().splitlines()] if raw_samples.is_file() else []
    for sample in samples:
        values = sample.get("values", {})
        if "temperature_c" in values and "temperature_chip_c" not in values:
            values["temperature_chip_c"] = values["temperature_c"]
    monitor_lines = ["# Cambricon Toolkit 同期监控报告", "", "每个样本保留物理卡、有效性、时间与原值；缺失为 N/A，不补零。曲线只连相邻有效样本。", "",
                     "- [原始命令 JSONL](toolkit-evidence/monitor/samples.raw.jsonl)", "- [结构化 JSONL](toolkit-evidence/monitor/samples.jsonl)", "",
                     "## 逐测试点监控覆盖", ""]
    monitor_lines += table(["Case/target", "状态", "窗口内完整样本", "说明"], [
        [case_display(c)+"/"+t["target"], t.get("monitoring_status"), json.dumps(t.get("monitor_sample_counts", {}), sort_keys=True),
         t.get("monitor_scope", "每目标至少 10 个完整落入真实 measurement 窗口的有效样本")]
        for c in ordered if c in cases for t in cases[c].get("targets", [])])
    for physical in sorted({s.get("physical_id") for s in samples if s.get("physical_id") is not None}):
        selected = [s for s in samples if s.get("physical_id") == physical]
        monitor_lines += ["", f"## 物理卡 {physical}", ""]
        for offset in range(0, len(selected), 24):
            group = selected[offset:offset+24]
            for key, unit in (("utilization_percent", "%"), ("used_memory_mib", "MiB"),
                              ("temperature_chip_c", "C"), ("power_w", "W")):
                chart = asset(f"monitor-card-{physical}-{key}-{offset:05d}.svg",
                              timeline(f"Physical {physical} / samples {offset+1}-{offset+len(group)} / {key}", group, key, unit))
                monitor_lines += [f"![{key}]({chart})", ""]
        monitor_lines += table(["样本", "开始偏移 s", "结束偏移 s", "有效", "利用率 %", "显存 MiB", "温度 C", "功率 W", "错误"], [
            [i+1, f"{s['started_offset_s']:.6f}", f"{s['finished_offset_s']:.6f}", s["valid"],
             *[s.get("values", {}).get(k, "N/A") for k in ("utilization_percent", "used_memory_mib", "temperature_chip_c", "power_w")], s.get("error", "")]
            for i, s in enumerate(selected)])
    monitor_lines += ["---", "",
                      f"监控报告生成器 schema：`{REPORT_SCHEMA_VERSION}`。发生冲突时以 cnmon 原始输出、manifest 和 SHA-256 为准。", ""]
    (root / "report_monitor.md").write_text("\n".join(monitor_lines), encoding="utf-8")
    return {"schema_version": REPORT_SCHEMA_VERSION, "status": "passed", "generator_sha256": sha256(Path(__file__)), "outputs": {"main": reference(root / "report.md", root),
            "monitor": reference(root / "report_monitor.md", root)}, "assets": assets}


def generate_and_record(root):
    root = Path(root)
    try:
        sources = verify_sources(root)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise RuntimeError("Cambricon evidence verification failed: " + str(exc)) from exc
    metadata = generate(root)
    summary = read(root / "summary.json", {})
    summary["report_generation"] = metadata
    write_json(root / "summary.json", summary)
    sources["summary.json"] = reference(root / "summary.json", root)
    index(root, expected_sources=sources)
    return metadata
