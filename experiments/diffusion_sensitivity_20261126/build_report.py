"""Create a compact HTML result report from the audited CSV tables."""
from pathlib import Path
import argparse
import csv
from html import escape


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(headers, data):
    return "<table><thead><tr>" + "".join(f"<th>{escape(str(h))}</th>" for h in headers) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in data) + "</tbody></table>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    summary = read(out / "summary_2s.csv")
    rows, mechanism = [], []
    for r in summary:
        multiplier = float(r["lambda"])
        rows.append([f"{multiplier:g}", f'{r["covered"]}/{r["reference_events"]}', r["alarms"], r["unmatched"],
                     r["tail_censored"], f'{float(r["median_lead_s"]):.3f}', f'{float(r["brier"]):.6f}'])
        mechanism.append([f"{multiplier:g}", f'{100*float(r["creation_fraction_vs_zero"]):.3f}%',
                          f'{100*float(r["prevention_fraction_vs_zero"]):.3f}%',
                          f'{100*float(r["mean_risk_change_vs_zero"]):.3f} pp',
                          f'{float(r["positive_mse"]):.6f}', f'{float(r["negative_mse"]):.6f}'])
    selected = [[r["lambda_"], r["metric"], f'{float(r["estimate"]):.6f}',
                 f'[{float(r["lower_95"]):.6f}, {float(r["upper_95"]):.6f}]']
                for r in read(out / "paired_participant_bootstrap_2s.csv") if float(r["lambda_"]) in (0., 1.25, 1.5)]
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>随机扩散强度敏感性：21 条记录实际结果</title>
<style>body{font:16px/1.65 system-ui,sans-serif;max-width:1150px;margin:36px auto;padding:0 24px;color:#24323a}
table{border-collapse:collapse;width:100%;margin:20px 0;font-size:14px}th,td{padding:9px 12px;border-bottom:1px solid #dce2e7;text-align:right}
th:first-child,td:first-child{text-align:left}thead{background:#eef3f6}img{width:100%;height:auto;margin:18px 0}
h1{font-size:29px}h2{margin-top:34px;font-size:22px}.note{background:#f1f5f8;padding:16px 20px;border-radius:6px}a{color:#26658b}</style>
<h1>随机扩散强度敏感性实验</h1><p>2026-11-26 · SSH 实际回放 · 21 条记录 / 7 名受试者 · 固定原始 21 个检查点</p>
<div class="note">只改变过程扩散振幅乘子 λ；协方差按 λ² 缩放。固定 1.13 s 历史、5 s 模拟、128 条路径、0.01 s 积分、0.05 s 更新。
主要事件窗口为 2 s，概率严格大于 0.80 连续两次，在第二次起点报警。阈值不调优。使用原论文离线参考正常筛选：
8,264 个起点（413.2 s），91 次事件；Brier 使用具有完整 2 s 随访的 8,171 个起点。</div>
<h2>实际主结果</h2>"""
    html += table(["λ", "覆盖事件", "总报警", "未匹配", "尾部删失", "中位提前量(s)", "Brier"], rows)
    html += """<p>从 λ=0 到 λ=1，报警由 302 降至 173（减少 42.7%），未匹配由 160 降至 54（减少 66.3%），覆盖由 83/91 到 84/91。
总体中位提前量从 1.295 s 缩短为 0.685 s；两组共同覆盖的 81 个事件中，λ=1 减去 λ=0 的配对提前量中位变化为 −0.200 s。
总体提前量的差与逐事件配对差不能混为一谈。</p>
<p>报警随扩散增强下降，但 Brier 先下降后回升。λ=1.25 与 λ=1 的 Brier 差是 −0.001245，
受试者配对 bootstrap 95% 区间为 [−0.007356, 0.005918]，跨过零。这个测试集敏感性结果不用于选择新的主模型。</p>
<img src="diffusion_sensitivity_2s.png" alt="六子图扩散强度敏感性"><h2>路径事件为何变化</h2>
<p>以无噪声路径为参照，扩散既会产生事件，也会消除事件。在 λ=1 时，所有起点与路径对中有 3.787% 从无事件变为有事件，
7.769% 从有事件变为无事件；平均风险净下降 3.982 个百分点。分母是全部有效起点—路径对，
不能解释为真实临床事件被预防的比例。</p>"""
    html += table(["λ", "产生事件比例", "消除事件比例", "平均风险变化", "正样本MSE", "负样本MSE"], mechanism)
    html += """<p>扩散增强时，无即将发生参考事件起点的概率误差持续下降；即将发生参考事件起点的误差在较强扩散下上升。
λ=1.5 的正样本 MSE 为 0.5005，高于 λ=1 的 0.4578。因此，较强扩散并非只移除错误报警，也会压低一部分真实事件前的风险。</p>
<img src="diffusion_risk_mechanism_2s.png" alt="事件产生消除与Brier分解"><h2>配对不确定性</h2>
<p>下表方向统一为“该 λ 减去 λ=1”。按 7 名受试者整簇抽样 5,000 次，模型、风险样本和阈值固定；
区间不包含训练、阈值选择或重新采样布朗轨迹的不确定性。配对提前量只使用两组共同覆盖事件。</p>"""
    html += table(["λ", "差值指标", "点估计", "95%区间"], selected)
    html += """<h2>版本与限制</h2><p>本轮 CPU λ=1 是 84/91、173 次报警、54 次未匹配、Brier 0.236119；
原 GPU 归档为 84/91、160 次报警、49 次未匹配、Brier 0.236754，两者单独保存。本轮所有比较使用本轮 λ=1，没有把旧端点拼入新表。
λ=0 的确定性结果与原归档一致。</p>
<p>每批所有正扩散条件恢复相同 RNG 起点，消耗同形状标准正态随机数，之后统一恢复 λ=1 的批末 RNG 状态。参数曲线完全相同。
λ=0 只有一条独特确定性路径，重复其事件结果 128 次。21 个检查点内容与修改元数据在前后均一致。</p>
<p>这些是固定模型中接受峰截止时间事件的敏感性结果，不能直接归因于潜在吸引域逃逸，也不能推断扩散预防了真实 FOG。
λ&gt;1 是推理干预，不是新辨识或重训练的生理模型。参考正常筛选和周期标签仍是回顾性条件。</p><h2>文件与代码</h2><ul>"""
    links = ["summary_2s.csv", "summary_all_horizons.csv", "metrics_by_record.csv", "paired_participant_bootstrap_2s.csv",
             "paired_counts_by_record.csv", "baseline_audit.json", "plot_audit.json", "hope_diffusion_sweep.py",
             "analyze_results.py", "plot_results.py", "diffusion_sensitivity_2s.pdf", "diffusion_risk_mechanism_2s.pdf"]
    html += "".join(f'<li><a href="{escape(name)}">{escape(name)}</a></li>' for name in links) + "</ul></html>"
    (out / "REPORT_中文.html").write_text(html, encoding="utf-8")
    readme = """# Fixed-checkpoint diffusion-amplitude sensitivity

Executed on SSH on 2026-11-26. Open REPORT_中文.html for actual results.
Original archive: /home/student2/.conda/ode_result/unified_seed2026_20261027
This run: /home/student2/.conda/ode_result/diffusion_sensitivity_20261126

The provided protocol and loop fragment are retained verbatim.
No training or original archive files are modified. The completed runner is
hope_diffusion_sweep.py; scoring, plotting and reports have separate scripts.

To reproduce in a fresh output directory:

    python hope_diffusion_sweep.py --archive ARCHIVE --out NEW_OUTPUT --cpu-workers 12
    python analyze_results.py --archive ARCHIVE --out NEW_OUTPUT --bootstrap 5000
    python plot_results.py --out NEW_OUTPUT
    python build_report.py --out NEW_OUTPUT

Seed 2026, batch 32, draws 128; common Brownian random increments across
positive multipliers; one unique path at zero. All seven multipliers were
re-run. Summaries use the original retrospectively screened normal test origins,
strict 0.80 threshold, two-anchor confirmation, and main 2-second event window.
Additional 1/2/3/5-second results are included.

Record NPZ files store first new-onset times and risks rather than decoded
force arrays. COMPLETE files identify source/checkpoint hashes, CRN checks
and batch RNG-state hashes. checkpoints_before.json and checkpoints_after.json
are identical independent audits. No source raw data or weights are duplicated.
Compare all multipliers against this run's CPU lambda=1, not the old GPU row.
Bootstrap intervals condition on fitted models, risks and thresholds.
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    print("Wrote REPORT_中文.html and README.md")


if __name__ == "__main__":
    main()
