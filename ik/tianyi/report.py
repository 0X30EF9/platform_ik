"""Render the paired TY2 reports as a portable HTML page with native disclosure controls."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "evidence"


def read(name):
    return json.loads((HERE / (name + ".json")).read_text(encoding="utf8"))


def table(headers, rows):
    head = "".join(f"<th>{s}</th>" for s in headers)
    body = "".join("<tr>" + "".join(f"<td>{s}</td>" for s in row) + "</tr>" for row in rows)
    return f"<div class=scroll><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def bar(value, total):
    return f"<span><i style='width:{100*value/total:.2f}%'></i></span>"


def render():
    main, mink, pink, limits, track = map(read, ("tianyi", "mink", "pink", "limits", "tracking"))
    for other in (mink, pink):
        if (main["requests_sha256"] != other["requests_sha256"] or
                main["sha256"]["tianxing.urdf"] != other["sha256_lf"]["tianxing.urdf"]):
            raise ValueError("Different input sets or models")

    joint_rows = []
    for label, data in (("固定目标", {k: v["all"] for k, v in main["methods"].items()}),
                        ("回归目标", limits["paired"]["all"]), ("新目标", limits["fresh"]["all"]),
                        ("固定路径", limits["sweep"]), ("扰动路径", limits["randomised_sweep"])):
        a, b = data["before_margin"], data["refined"]
        joint_rows.append([label, f'{a["accepted"]} → {b["accepted"]}',
                           f'{a["margin_below_0.05_rad"]} → {b["margin_below_0.05_rad"]}',
                           f'{a["margin_p05_rad"]:.5f} → {b["margin_p05_rad"]:.5f}',
                           f'{a["margin_min_rad"]:.5f} → {b["margin_min_rad"]:.5f}'])
    joint_table = table(["集合", "通过数", "低余量数", "余量 P05 · rad", "最低余量 · rad"], joint_rows)

    track_rows = []
    for label, group in (("原轨迹", track), ("非对称", track["mixed"]), ("启停", track["stop_start"]),
                         ("近限位", track["near_stop"]), ("刚度降低 15%", track["lower_stiffness"]),
                         ("25 Hz 抖动", track["jitter"])):
        a, b = group["refined"], group["compensated"]
        old, new = a["substep_tracking_mm"]["p95"], b["substep_tracking_mm"]["p95"]
        track_rows.append([label, f"{old:.4f}"+bar(old, max(old,new)),
                           f"{new:.4f}"+bar(new, max(old,new)), f'{b["substep_tracking_mm"]["max"]:.4f}',
                           f'{b["command_accel_rad_s2"]["max"]:.3f}', b["pair_holds"]])
    track_table = table(["工况", "补偿前 P95", "补偿后 P95", "补偿后峰值", "最大指令加速度¹", "双臂保持"], track_rows)
    variants = [
        ("天轶 · 本轮", main, "refined"), ("天轶 · 上轮", main, "before_margin"),
        ("能力框架", main, "original"), ("main 通用", main, "main_general"),
        ("Mink · 单初值", mink, "single"), ("Mink · 多初值", mink, "multi"),
        ("Mink · 单初值 + 硬余量", mink, "single_margin"),
        ("Mink · 多初值 + 硬余量", mink, "multi_margin"), ("Pink · 单初值", pink, "single")]
    sections = ""
    for category, title in (("all", "全部目标"), ("micro", "微动"), ("near_limit", "近限位"),
                            ("independent_seed", "远初值"), ("near_straight", "近伸直"), ("general", "常规")):
        rows = []
        for label, data, key in variants:
            method = data["methods"][key]
            row = method["all"] if category == "all" else method["by_group"][category]
            n = row["small_accepted"]
            rows.append([label, f'{row["accepted"]}/{row["n"]}', row["margin_below_0.05_rad"],
                         f'{row["small_jumps"]}/{n}' if n else "—",
                         f'{row["position_mm"]["p95"]:.6f}' if row["accepted"] else "—",
                         f'{row["wall_ms"]["p95"]:.2f}'])
        sections += '<details' + (' open' if category == 'all' else '') + f'><summary>{title}</summary>'
        sections += table(["求解配置", "合格", "低余量", "微动跳变", "位置 P95 · mm", "耗时 P95 · ms"], rows)
        sections += '</details>'
    return f"""<!doctype html><html lang="zh-CN"><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>天轶 TY2 · 关节余量与双臂跟踪</title>
<style>
*{{box-sizing:border-box}}body{{margin:0 auto;background:#f4f6f7;color:#183143;font:15px/1.65 'Microsoft YaHei',sans-serif;max-width:1120px;padding:20px}}
header{{display:grid;grid-template-columns:1.55fr 1fr;background:#112031;color:#f5fbff;align-items:center;border-radius:16px;overflow:hidden}}
header div{{padding:26px 32px}}header img{{display:block;width:100%}}header p{{color:#c5d8e5}}
h1{{font-size:clamp(25px,3vw,34px);line-height:1.35;margin:.4em 0}}b{{color:#67dfcf;letter-spacing:.12em}}
section{{margin:18px 0;background:white;border-radius:14px;padding:24px 30px}}h2{{font-size:20px;margin:0}}
p{{color:#466274}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{padding:10px 14px;text-align:right;border-bottom:1px solid #e5edf1}}td:first-child,th:first-child{{text-align:left}}
th{{background:#eff5f6;font-size:13px}}tr:hover td{{background:#f7fbfc}}
td span{{display:block;width:112px;margin:3px 0 0 auto;background:#eef3f6}}td i{{display:block;background:#a8bcc8;height:4px}}
td:nth-child(3) i{{background:#148776}}details{{border-top:1px solid #e1e9ec}}summary{{padding:14px 0;cursor:pointer;font-weight:bold}}
details tr:first-child td{{color:#066e62;background:#e4f6f2;font-weight:bold}}a{{color:#096d7b;text-underline-offset:4px}}small{{display:block;margin:12px 0;color:#4a6575}}
@media(max-width:700px){{body{{padding:10px}}header{{grid-template-columns:1fr}}header div,section{{padding:16px}}header img{{max-height:220px;object-fit:contain}}td,th{{padding:8px}}}}
</style>
<header><div><b>UBTECH · TY2　/　离线验证</b><h1>关节限位余量与双臂跟踪</h1>
<p>七轴单臂求解，双臂同步执行。用同一份 URDF 复核末端位姿，再按每个物理步测量跟踪误差。所有数据来自本地离线评估。</p></div>
<img alt="天轶 TY2 双臂 MuJoCo 回放" src="ty2-tracking.webp"></header>
<section><h2>01　哪些姿态更远离关节限位？</h2>
<p>每次取所有关节到上下限的最短距离。小于 0.05 rad 计为低余量。箭头表示上轮到本轮。路径统计按帧计数，每组 28 条、每条 80 帧。</p>{joint_table}
<small>余量 P05 表示第 5 百分位，越高越好。固定目标 240 个，回归和新目标各 720 个。路径两版各用自己的上一帧解。</small></section>
<section><h2>02　同一条轨迹，加补偿能改善多少？</h2>
<p>两组采用相同的本轮 IK，取左右臂较大的 TCP 位置误差，单位 mm。每 2 ms 采样一次，每次运行 6 秒。条形长度按行比较。</p>{track_table}
<small>¹ 50 Hz 指令差分的最大绝对加速度，单位 rad/s²。理想编码器、近似动力学，无碰撞与负载。25 Hz 抖动下，平滑会牺牲部分跟随精度。</small></section>
<section><h2>03　同模型开源求解器对照</h2>
<p>展开各类目标查看分项。误差和低余量只统计合格解。微动跳变列以合格微动数为分母，单轴变化超过 0.15 rad 记一次。耗时包括失败与重试。</p>
{sections}
<small>配置之间的初值数、迭代和时间预算不同。Mink 与 Pink 共用 DAQP，单初值组使用相同代价。硬余量组要求至少 0.05 rad。详见仓库 README。</small>
<p>本轮保留了微动连续性。Mink 多初值同样通过全部目标，P95 耗时更短，但低余量解更多。启用硬余量能排除这些解，也会损失一部分可达目标，并增加微动时的大幅关节变化。</p>
<a href="tianyi.json">天轶</a>　<a href="limits.json">余量</a>　<a href="tracking.json">仿真</a>　<a href="mink.json">Mink</a>　<a href="pink.json">Pink</a></section>
</html>"""


if __name__ == "__main__":
    (HERE / "report.html").write_text(render() + "\n", encoding="utf8", newline="\n")
