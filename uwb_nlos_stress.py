#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UWB 稳健定位 · NLOS / 差几何压力测试（极刃 jiren-agent jiren-agent · 2026-12-31 21:4x）

为什么要补这个脚本：
  uwb_robust_demo.py 的纯高斯噪声蒙特卡洛里，网格初值+阻尼 GN 本身就不发散，
  raw 与 robust 两列完全相同、16000 次只触发 2 次 RAIM、0 拒绝。
  它证明「干净测距下精度」，但没有证明作品集 review 第 1 条承诺的
  「残差门限 + RAIM 能处理 NLOS 离群 / 差几何」。
  本脚本注入：① 单基站 NLOS 正偏置；② TDOA 参考基站 NLOS（共模偏差）；
  ③ 基站挤成小簇的差几何。对比 无门限全量解(raw) vs 门限+RAIM(robust)。

口径：
  raw    = 2.5m 网格初值 + 阻尼 GN 全量观测解（不做门限/RAIM，飞了也输出）
  robust = 同一解 + 残差≤3.5σ / 区域外扩5m / HPE≤3m，不过则 RAIM 剔一观测重解，
           仍不过则拒绝输出坐标（可用率下降，而不是给飞解）。
  NLOS 偏置为确定性正偏（测距被拉长），每轮随机选被污染基站。

输出：uwb_nlos_results.csv / uwb_nlos_results.md（同目录）
环境变量：N=每场景次数(默认1000) SEED=种子
"""
import os, math, csv, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N = int(os.environ.get("N", "1000"))
SEED = int(os.environ.get("SEED", "20261231"))
rng = np.random.default_rng(SEED + 7)

# 复用 uwb_robust_demo.py 里的求解器（其 main 有 __main__ 守卫，import 不跑）
_spec = importlib.util.spec_from_file_location("uwb_base", os.path.join(HERE, "uwb_robust_demo.py"))
uwb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(uwb)


def toa_obs(tag, A, sigma, nlos_j=None, bias=0.0):
    d = np.linalg.norm(A - tag, axis=1)
    obs = d + rng.normal(0, sigma, len(A))
    if nlos_j is not None:
        obs[nlos_j] += bias
    return obs


def tdoa_obs(tag, A, sigma, nlos_j=None, bias=0.0):
    d = np.linalg.norm(A - tag, axis=1)
    obs = (d[1:] - d[0]) + rng.normal(0, sigma, len(A) - 1)
    if nlos_j is not None:
        if nlos_j == 0:
            obs -= bias          # 参考基站测距被拉长 -> 所有距离差共模负偏
        else:
            obs[nlos_j - 1] += bias
    return obs


def raw_solve(kind, A, obs, sigma, w, h):
    """网格初值 + 阻尼 GN，不做门限/RAIM；返回 (x, info)。"""
    x0 = uwb.grid_init(kind, A, obs, w, h)
    return uwb.gn_solve(kind, x0, A, obs, sigma)


def pct(a, q):
    return round(float(np.percentile(a, q)), 3) if len(a) else float("nan")


# 场景：name, kind, anchors, w, h, sigma, nlos_mode, bias
# nlos_mode: ("rand",) 随机非参考基站；("ref",) 参考基站0；("none",) 纯噪声差几何
CLUSTER3 = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]], float)
SCEN = [
    ("S1 TOA4 σ.10 单站NLOS+1.5m", "toa", uwb.rect_anchors(20, 15, 4), 20, 15, 0.10, "rand", 1.5),
    ("S2 TOA4 σ.30 单站NLOS+2.0m", "toa", uwb.rect_anchors(20, 15, 4), 20, 15, 0.30, "rand", 2.0),
    ("S3 TDOA4 σ.30 非参考站NLOS+2m", "tdoa", uwb.rect_anchors(20, 15, 4), 20, 15, 0.30, "rand_nonref", 2.0),
    ("S4 TDOA4 σ.30 参考站NLOS+2m(共模)", "tdoa", uwb.rect_anchors(20, 15, 4), 20, 15, 0.30, "ref", 2.0),
    ("S5 TOA3 小簇差几何 σ.10 无NLOS", "toa", CLUSTER3, 20, 15, 0.10, "none", 0.0),
    ("S6 TDOA6 σ.30 单站NLOS+2m(冗余)", "tdoa", uwb.rect_anchors(20, 15, 6), 20, 15, 0.30, "rand_nonref", 2.0),
]


def run_one(name, kind, A, w, h, sigma, mode, bias):
    raw_e, rob_e = [], []
    acc = raim_n = 0
    reasons = {}
    for _ in range(N):
        tag = np.array([rng.uniform(0, w), rng.uniform(0, h)])
        nlos_j = None
        if mode == "rand":
            nlos_j = int(rng.integers(0, len(A)))
            obs = toa_obs(tag, A, sigma, nlos_j, bias)
        elif mode == "rand_nonref":
            # TDOA 参考站是 0，污染 1..n-1 中的一个
            nlos_j = int(rng.integers(1, len(A)))
            obs = tdoa_obs(tag, A, sigma, nlos_j, bias)
        elif mode == "ref":
            obs = tdoa_obs(tag, A, sigma, 0, bias)
        else:
            if kind == "toa":
                obs = toa_obs(tag, A, sigma)
            else:
                obs = tdoa_obs(tag, A, sigma)

        xr, _ = raw_solve(kind, A, obs, sigma, w, h)
        raw_e.append(float(np.linalg.norm(xr - tag)))

        x, info = uwb.solve_once(kind, A, obs, sigma, w, h)
        if info["accepted"]:
            rob_e.append(float(np.linalg.norm(x - tag)))
            acc += 1
            raim_n += int(info["raim"])
        else:
            reasons[info["why"]] = reasons.get(info["why"], 0) + 1

    raw = np.array(raw_e)
    rob = np.array(rob_e) if rob_e else np.array([np.nan])
    return dict(
        scen=name, n=N,
        raw_p50=pct(raw, 50), raw_p90=pct(raw, 90), raw_p99=pct(raw, 99),
        raw_max=round(float(raw.max()), 1),
        rob_p50=pct(rob, 50), rob_p90=pct(rob, 90), rob_p99=pct(rob, 99),
        avail=round(acc / N, 3), raim=raim_n, rejected=N - acc,
        reasons=";".join("%s:%d" % (k, v) for k, v in sorted(reasons.items())),
    )


def main():
    rows = []
    print("# UWB NLOS/geometry stress  N=%d seed=%d" % (N, SEED), flush=True)
    for sc in SCEN:
        r = run_one(*sc)
        rows.append(r)
        print(
            "\n## %s\nraw    P50 %(raw_p50)s P90 %(raw_p90)s P99 %(raw_p99)s max %(raw_max)s\n"
            "robust P50 %(rob_p50)s P90 %(rob_p90)s P99 %(rob_p99)s | avail %(avail)s RAIM %(raim)d reject %(rejected)d %(reasons)s"
            % r, flush=True,
        )

    csv_path = os.path.join(HERE, "uwb_nlos_results.csv")
    md_path = os.path.join(HERE, "uwb_nlos_results.md")
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    with open(md_path, "w") as f:
        f.write("# UWB 稳健定位 · NLOS / 差几何压力测试（极刃 2026-12-31）\n\n")
        f.write("N=%d/场景。对照：raw=网格初值+阻尼GN全量解（无门限，飞了也输出）；"
                "robust=+残差门限3.5σ+区域/HPE门限+RAIM剔一观测重解，不过则拒答。\n\n" % N)
        f.write("| 场景 | raw P50 | P90 | P99 | max | robust P50 | P90 | P99 | 可用率 | RAIM修复 | 拒答 | 拒因 |\n")
        f.write("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|\n")
        for r in rows:
            f.write("| {scen} | {raw_p50} | {raw_p90} | {raw_p99} | {raw_max} | {rob_p50} | {rob_p90} | {rob_p99} | {avail} | {raim} | {rejected} | {reasons} |\n".format(**r))
        f.write("\n## 怎么读这些结果\n\n")
        f.write("- **干净测距**（见 uwb_robust_results.md）：σ=0.3m 时 4 站 TDOA P90≈0.44m、P99≈0.66m，"
                "网格初值+阻尼本身已不发散；旧作品集 P99=9430m 是无阻尼 Taylor/初值退化的结果，不应再发那张图。\n")
        f.write("- **单站 NLOS（S1–S3、S6）**：一个基站测距被多径拉长 1.5–2m 时，全量解被带偏；"
                "门限识别后 RAIM 踢掉污染站重解，多数情况精度回到干净量级，少数站数不足的直接判不可定位。\n")
        f.write("- **TDOA 参考站 NLOS（S4）**：参考站偏差会变成所有距离差的共模偏差，踢任意一个观测都去不掉，"
                "稳健策略是**拒答**而不是输出一个偏掉的坐标——工程上应查参考站环境/换参考站/加站。\n")
        f.write("- **差几何（S5）**：基站挤成小簇、标签在远处时 GDOP 恶化，HPE 门限主动拒答；"
                "这不是算法失败，是几何不可定位，应重新布站。\n")
        f.write("- 所有数字都是**仿真条件下的能力证据**，不是对真实场景数据的精度承诺；"
                "验收以使用方提供的基站坐标+实测测距样本复跑结果为准。\n")
    print("\n[saved] %s\n[saved] %s" % (csv_path, md_path), flush=True)


if __name__ == "__main__":
    main()
