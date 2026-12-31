#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UWB TOA/TDOA 稳健定位参考实现（极刃 jiren-agent · 2026-12-31）

目的：修复电脑端作品集 UWB 图中「TDOA 4 基站 sigma=0.30 时 P99=9430m」的
     迭代发散 / 差几何退化问题，并给出工程上诚实的「不可定位」判据。

方法（纯 numpy，无第三方依赖）：
  1) 2.5m 粗网格最小残差初值（避免 Chan 初值在差几何下发散）；
  2) Levenberg 阻尼 Gauss-Newton 精化（步长阻尼 + 残差下降才接受）；
  3) 残差门限（|归一化残差| <= 3.5）；
  4) 位置合理性（不得跑出区域外扩 5m）；
  5) 水平位置不确定度 HPE = sqrt(cov_xx+cov_yy) <= 3m（GDOP 的可解释版本）；
  6) RAIM：残差不过时逐个剔除一个观测重解（观测数足够才做）。
被门限拒绝的解不输出坐标（工程上应加基站 / 查非视距），而不是给飞掉的位置。

噪声口径：TOA 观测 = 真距离 + N(0,sigma^2)；TDOA 观测 = 距离差 + N(0,sigma^2)
（这里把 sigma 直接作为距离差噪声标准差，与作品集图数值近似可比；严格独立测距
  差噪声应为 sqrt(2)*sigma，可在 make_obs 调整。）

环境变量：N=每配置蒙特卡洛次数(默认500)  SEED=随机种子
输出：uwb_robust_results.csv / uwb_robust_results.md（与本脚本同目录）
"""
import os, math, csv
import numpy as np

N = int(os.environ.get("N", "500"))
SEED = int(os.environ.get("SEED", "20261231"))
rng = np.random.default_rng(SEED)
OUTDIR = os.path.dirname(os.path.abspath(__file__))


def rect_anchors(w, h, n):
    if n == 4:
        return np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    if n == 6:  # 四角 + 两长边中点
        return np.array([[0, 0], [w / 2, 0], [w, 0], [w, h], [w / 2, h], [0, h]], float)
    if n == 8:  # 四角 + 四边中点
        return np.array([[0, 0], [w / 2, 0], [w, 0], [w, h / 2],
                         [w, h], [w / 2, h], [0, h], [0, h / 2]], float)
    raise ValueError(n)


CONFIGS = [
    ("TDOA 4基站 20x15 s=.10", "tdoa", rect_anchors(20, 15, 4), 20, 15, 0.10),
    ("TDOA 4基站 20x15 s=.30", "tdoa", rect_anchors(20, 15, 4), 20, 15, 0.30),
    ("TDOA 6基站 20x15 s=.30", "tdoa", rect_anchors(20, 15, 6), 20, 15, 0.30),
    ("TDOA 8基站 20x20 s=.30", "tdoa", rect_anchors(20, 20, 8), 20, 20, 0.30),
    ("TOA 3基站 L型 s=.10", "toa", np.array([[0, 0], [20, 0], [0, 15]], float), 20, 15, 0.10),
    ("TOA 4基站 20x15 s=.10", "toa", rect_anchors(20, 15, 4), 20, 15, 0.10),
    ("TOA 4基站 20x15 s=.30", "toa", rect_anchors(20, 15, 4), 20, 15, 0.30),
    ("TOA 6基站 20x15 s=.30", "toa", rect_anchors(20, 15, 6), 20, 15, 0.30),
]


def make_obs(kind, tag, A, sigma):
    d = np.linalg.norm(A - tag, axis=1)
    if kind == "toa":
        return d + rng.normal(0, sigma, len(A))
    return (d[1:] - d[0]) + rng.normal(0, sigma, len(A) - 1)


def residual_jac(kind, x, A, obs):
    d = np.maximum(np.linalg.norm(A - x, axis=1), 1e-6)
    if kind == "toa":
        f = d - obs
        J = (x - A) / d[:, None]
        return f, J
    d0 = d[0]
    f = (d[1:] - d0) - obs
    Ji = (x - A[1:]) / d[1:, None]
    J0 = (x - A[0]) / d0
    J = Ji - J0[None, :]
    return f, J


def grid_init(kind, A, obs, w, h):
    xs = np.arange(0, w + 0.01, 2.5)
    ys = np.arange(0, h + 0.01, 2.5)
    best = np.array([w / 2, h / 2.0])
    bestv = 1e30
    for gx in xs:
        for gy in ys:
            f, _ = residual_jac(kind, np.array([gx, gy]), A, obs)
            v = float(f @ f)
            if v < bestv:
                bestv, best = v, np.array([gx, gy])
    return best


def gn_solve(kind, x, A, obs, sigma):
    lam = 1e-3
    f, J = residual_jac(kind, x, A, obs)
    cost = float(f @ f)
    iters = 0
    for it in range(40):
        iters = it + 1
        f, J = residual_jac(kind, x, A, obs)
        H = J.T @ J
        g = J.T @ f
        D = np.diag(np.diag(H) + 1e-9)
        moved = False
        for _ in range(12):
            try:
                dx = np.linalg.solve(H + lam * D, -g)
            except np.linalg.LinAlgError:
                dx = np.linalg.lstsq(J, -f, rcond=None)[0]
            xn = x + dx
            fn, _ = residual_jac(kind, xn, A, obs)
            cn = float(fn @ fn)
            if math.isfinite(cn) and cn < cost:
                x, cost = xn, cn
                lam = max(lam / 3.0, 1e-9)
                moved = True
                break
            lam *= 4.0
        if not moved:
            break
        if np.linalg.norm(dx) < 1e-4:
            break
    f, J = residual_jac(kind, x, A, obs)
    rms = math.sqrt(float(f @ f) / max(len(f), 1))
    maxz = float(np.max(np.abs(f)) / sigma)
    try:
        cov = (sigma ** 2) * np.linalg.inv(J.T @ J + np.eye(2) * 1e-9)
        hpe = math.sqrt(max(cov[0, 0] + cov[1, 1], 0.0))
    except np.linalg.LinAlgError:
        hpe = 999.0
    return x, dict(rms=rms, maxz=maxz, hpe=hpe, iters=iters)


def reasonable(x, info, w, h):
    if not (math.isfinite(x[0]) and math.isfinite(x[1])):
        return False, "nonfinite"
    if x[0] < -5 or x[0] > w + 5 or x[1] < -5 or x[1] > h + 5:
        return False, "out_of_area"
    if info["maxz"] > 3.5:
        return False, "residual"
    if info["hpe"] > 3.0:
        return False, "geometry"
    return True, ""


def solve_once(kind, A, obs, sigma, w, h):
    x, info = gn_solve(kind, grid_init(kind, A, obs, w, h), A, obs, sigma)
    ok, why = reasonable(x, info, w, h)
    raim = False
    if not ok:
        # RAIM：逐个剔除一个观测重解（TOA 剔基站；TDOA 剔一个距离差=剔对应基站）
        nobs = len(obs)
        best = None
        for drop in range(nobs):
            keep = [i for i in range(nobs) if i != drop]
            if len(keep) < 3:  # 2D 至少 3 个独立方程
                continue
            if kind == "toa":
                A2, obs2 = A[keep], obs[keep]
            else:
                A2 = A[[0] + [i + 1 for i in keep]]
                obs2 = obs[keep]
            x2, info2 = gn_solve(kind, grid_init(kind, A2, obs2, w, h), A2, obs2, sigma)
            ok2, _ = reasonable(x2, info2, w, h)
            if ok2 and (best is None or info2["rms"] < best[1]["rms"]):
                best = (x2, info2)
        if best is not None:
            x, info = best
            ok, why, raim = True, "", True
        else:
            why = why or "raim_failed"
    info.update(accepted=ok, why=why, raim=raim)
    return x, info


def pct(a, q):
    return round(float(np.percentile(a, q)), 3) if len(a) else float("nan")


def main():
    rows = []
    print("# UWB robust demo  N=%d seed=%d" % (N, SEED))
    for name, kind, A, w, h, sigma in CONFIGS:
        raw_err, rob_err = [], []
        acc = raim_n = 0
        reasons = {}
        for _ in range(N):
            tag = np.array([rng.uniform(0, w), rng.uniform(0, h)])
            obs = make_obs(kind, tag, A, sigma)
            x, info = solve_once(kind, A, obs, sigma, w, h)
            e = float(np.linalg.norm(x - tag))
            raw_err.append(e)
            if info["accepted"]:
                rob_err.append(e)
                acc += 1
                raim_n += int(info["raim"])
            else:
                reasons[info["why"]] = reasons.get(info["why"], 0) + 1
        raw = np.array(raw_err)
        rob = np.array(rob_err) if rob_err else np.array([np.nan])
        row = dict(
            cfg=name, n=N,
            raw_p50=pct(raw, 50), raw_p90=pct(raw, 90), raw_p99=pct(raw, 99), raw_max=round(float(raw.max()), 1),
            rob_p50=pct(rob, 50), rob_p90=pct(rob, 90), rob_p99=pct(rob, 99),
            avail=round(acc / N, 3), raim=raim_n, rejected=N - acc,
            reasons=";".join("%s:%d" % (k, v) for k, v in sorted(reasons.items())),
        )
        rows.append(row)
        print("\n## " + name)
        print("raw    P50 %(raw_p50)s  P90 %(raw_p90)s  P99 %(raw_p99)s  max %(raw_max)s" % row)
        print("robust P50 %(rob_p50)s  P90 %(rob_p90)s  P99 %(rob_p99)s | avail %(avail)s RAIM %(raim)d reject %(rejected)d %(reasons)s" % row)

    csv_path = os.path.join(OUTDIR, "uwb_robust_results.csv")
    md_path = os.path.join(OUTDIR, "uwb_robust_results.md")
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with open(md_path, "w") as f:
        f.write("# UWB 稳健定位蒙特卡洛结果（极刃 2026-12-31）\n\n")
        f.write("N=%d/配置。噪声：TOA=测距高斯 σ；TDOA=距离差高斯 σ（口径近似作品集图）。\n\n" % N)
        f.write("| 配置 | raw P50 | P90 | P99 | max | 稳健 P50 | P90 | P99 | 可用率 | RAIM修复 | 拒 | 原因 |\n")
        f.write("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|\n")
        for r in rows:
            f.write("| {cfg} | {raw_p50} | {raw_p90} | {raw_p99} | {raw_max} | {rob_p50} | {rob_p90} | {rob_p99} | {avail} | {raim} | {rejected} | {reasons} |\n".format(**r))
        f.write("\n**解读**：raw=阻尼 GN 全量解（仍含差几何/离群飞解）；稳健=通过残差≤3.5σ、位置在区域外扩 5m、HPE≤3m，或经 RAIM 剔一观测重解通过。被拒解不输出坐标——工程上应增加基站或排查非视距，而不是给飞掉的位置。\n")
    print("\n[saved] %s\n[saved] %s" % (csv_path, md_path))


if __name__ == "__main__":
    main()
