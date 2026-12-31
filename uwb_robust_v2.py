#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UWB 稳健定位 v2 · Huber IRLS + 全局一致性 χ² + 子集排除（RAIM）
极刃 jiren-agent jiren-agent · 2026-12-31 21:5x

v1（uwb_robust_demo.py 的门限+RAIM）在 NLOS 压力下暴露：
  · 单观测 3.5σ 门限对「偏差被最小二乘分摊」不敏感（S2/S3/S4 大量带偏解过门）；
  · TDOA 4 站只有 3 个距离差，剔 1 个剩 2 个方程，v1 直接跳过 RAIM；
  · 参考站 NLOS 是共模偏差，剔任意单观测都去不掉 → 应靠全局 χ² 判拒答。
v2 改三件事（仍是纯 numpy，不依赖 scipy）：
  1) GN 改 Huber IRLS（k=1.345σ），迭代降权 NLOS 观测；
  2) 全局残差一致性 χ² 门限（按冗余度取 99.5% 分位，硬编码常用 dof）；
  3) 不过则枚举剔 1 观测子集重解（TDOA 允许剔到剩 2 方程，用被剔观测做外部校验），
     选 χ²/自由度 最小且自洽的子集；都不行 → 拒答。
同一批随机抽样上同时算 raw / v1 / v2，便于对照。
输出 uwb_v2_results.csv / .md。N 环境变量默认 1000。
"""
import os, csv, importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N = int(os.environ.get("N", "1000"))
SEED = int(os.environ.get("SEED", "20261231"))

def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

uwb = _load("uwb_base", "uwb_robust_demo.py")
stress = _load("uwb_stress", "uwb_nlos_stress.py")

# χ² 99.5% 分位（dof 1..6），无 scipy
CHI2_995 = {1: 7.879, 2: 10.597, 3: 12.838, 4: 14.860, 5: 16.750, 6: 18.548}
HUBER_K = 1.345
HDOP_REJECT = 20.0   # 单位权 DOP；>20 视为几何退化（经验阈值）


def huber_gn(kind, A, obs, sigma, w, h, x0):
    x = x0.astype(float).copy()
    lam = 1e-3
    f = J = None
    for _ in range(40):
        f, J = uwb.residual_jac(kind, x, A, obs)
        z = f / sigma
        aw = np.where(np.abs(z) <= HUBER_K, 1.0, HUBER_K / np.maximum(np.abs(z), 1e-9))
        W = aw
        H = J.T @ (J * W[:, None])
        g = J.T @ (f * W)
        D = np.diag(np.diag(H) + 1e-9)
        cost = float(np.sum(W * f * f))
        moved = False
        for _ls in range(12):
            try:
                dx = np.linalg.solve(H + lam * D, -g)
            except np.linalg.LinAlgError:
                dx = np.linalg.lstsq(J * np.sqrt(W)[:, None], -f * np.sqrt(W), rcond=None)[0]
            xn = x + dx
            fn, Jn = uwb.residual_jac(kind, xn, A, obs)
            zn = fn / sigma
            wn = np.where(np.abs(zn) <= HUBER_K, 1.0, HUBER_K / np.maximum(np.abs(zn), 1e-9))
            cn = float(np.sum(wn * fn * fn))
            if np.isfinite(cn) and cn < cost:
                x, lam, moved = xn, max(lam / 3, 1e-9), True
                break
            lam *= 4
        if not moved or np.linalg.norm(dx) < 1e-4:
            break
    f, J = uwb.residual_jac(kind, x, A, obs)
    z = f / sigma
    aw = np.where(np.abs(z) <= HUBER_K, 1.0, HUBER_K / np.maximum(np.abs(z), 1e-9))
    chi2 = float(np.sum(z * z))
    try:
        cov = (sigma ** 2) * np.linalg.inv(J.T @ J + np.eye(2) * 1e-9)
        hpe = float(np.sqrt(max(cov[0, 0] + cov[1, 1], 0)))
        hdop = float(np.sqrt(np.trace(np.linalg.inv(J.T @ J + np.eye(2) * 1e-12))))
    except np.linalg.LinAlgError:
        hpe, hdop = 999.0, 999.0
    return x, dict(f=f, J=J, w=aw, chi2=chi2, hpe=hpe, hdop=hdop)


def subset_map(kind, A, obs, keep):
    """keep=保留的观测下标（TOA=基站下标；TDOA=距离差下标，对应基站 i+1）。"""
    if kind == "toa":
        return A[keep], obs[keep]
    A2 = A[[0] + [i + 1 for i in keep]]
    return A2, obs[keep]


def solve_v2(kind, A, obs, sigma, w, h):
    nobs = len(obs)
    dof = nobs - 2
    x0 = uwb.grid_init(kind, A, obs, w, h)
    x, info = huber_gn(kind, A, obs, sigma, w, h, x0)

    def geom_bad(inf):
        return inf["hpe"] > 3.0 or inf["hdop"] > HDOP_REJECT

    consistent = (dof < 1) or (info["chi2"] <= CHI2_995.get(max(dof, 1), 18.5))
    in_area = (-5 <= x[0] <= w + 5 and -5 <= x[1] <= h + 5 and np.isfinite(x).all())
    if consistent and in_area and not geom_bad(info):
        return x, dict(accepted=True, raim=False, why="", chi2=info["chi2"], hdop=info["hdop"])

    # 子集排除：剔 1 个观测
    best = None
    for drop in range(nobs):
        keep = [i for i in range(nobs) if i != drop]
        if kind == "toa" and len(keep) < 3:
            continue
        if kind == "tdoa" and len(keep) < 2:
            continue
        A2, o2 = subset_map(kind, A, obs, keep)
        x02 = uwb.grid_init(kind, A2, o2, w, h)
        x2, i2 = huber_gn(kind, A2, o2, sigma, w, h, x02)
        if not (np.isfinite(x2).all() and -5 <= x2[0] <= w + 5 and -5 <= x2[1] <= h + 5):
            continue
        if geom_bad(i2):
            continue
        dof2 = len(keep) - 2
        # 子集内部一致性（dof=0 时无冗余，靠被剔观测外部校验）
        inner_ok = (dof2 < 1) or (i2["chi2"] <= CHI2_995.get(max(dof2, 1), 18.5))
        # 被剔观测在新解处的残差（外部校验：它应当是那个离群的）
        fall, _ = uwb.residual_jac(kind, x2, A, obs)
        z_drop = abs(float(fall[drop])) / sigma
        if not inner_ok:
            continue
        if dof2 >= 1:
            # 有冗余：被剔的应明显偏大，保留的已自洽
            if z_drop < 3.0:
                continue
        else:
            # 无冗余（TDOA 剔到 2 方程）：必须靠被剔观测确认离群
            if z_drop < 4.0:
                continue
        score = i2["chi2"] / max(dof2, 1)
        if best is None or score < best[0]:
            best = (score, x2, i2, drop)
    if best is not None:
        _, x2, i2, drop = best
        return x2, dict(accepted=True, raim=True, why="", chi2=i2["chi2"], hdop=i2["hdop"], drop=drop)

    why = "geometry" if geom_bad(info) else ("chi2" if not consistent else "area")
    return x, dict(accepted=False, raim=False, why=why, chi2=info["chi2"], hdop=info["hdop"])


def pct(a, q):
    return round(float(np.percentile(a, q)), 3) if len(a) else float("nan")


# 干净对照 2 个 + 压力 6 个（复用 stress 的场景与观测函数，保证同分布）
CLEAN = [
    ("C1 TOA4 干净 σ.10", "toa", uwb.rect_anchors(20, 15, 4), 20, 15, 0.10, "none", 0.0),
    ("C2 TDOA4 干净 σ.30", "tdoa", uwb.rect_anchors(20, 15, 4), 20, 15, 0.30, "none", 0.0),
]
SCEN = CLEAN + stress.SCEN


def run():
    # 重置 stress 的 rng 到固定种子，使观测序列可复现
    stress.rng = np.random.default_rng(SEED + 7)
    rows = []
    print("# UWB robust v2 (Huber+chi2+RAIM) N=%d" % N, flush=True)
    for (name, kind, A, w, h, sigma, mode, bias) in SCEN:
        raw_e, v1_e, v2_e = [], [], []
        acc2 = raim2 = 0
        reasons = {}
        hdops = []
        for _ in range(N):
            tag = np.array([stress.rng.uniform(0, w), stress.rng.uniform(0, h)])
            nlos_j = None
            if mode == "rand":
                nlos_j = int(stress.rng.integers(0, len(A)))
                obs = stress.toa_obs(tag, A, sigma, nlos_j, bias)
            elif mode == "rand_nonref":
                nlos_j = int(stress.rng.integers(1, len(A)))
                obs = stress.tdoa_obs(tag, A, sigma, nlos_j, bias)
            elif mode == "ref":
                obs = stress.tdoa_obs(tag, A, sigma, 0, bias)
            else:
                obs = stress.toa_obs(tag, A, sigma) if kind == "toa" else stress.tdoa_obs(tag, A, sigma)

            xr, _ = stress.raw_solve(kind, A, obs, sigma, w, h)
            raw_e.append(float(np.linalg.norm(xr - tag)))

            x1, i1 = uwb.solve_once(kind, A, obs, sigma, w, h)
            if i1["accepted"]:
                v1_e.append(float(np.linalg.norm(x1 - tag)))

            x2, i2 = solve_v2(kind, A, obs, sigma, w, h)
            hdops.append(i2["hdop"])
            if i2["accepted"]:
                v2_e.append(float(np.linalg.norm(x2 - tag)))
                acc2 += 1
                raim2 += int(i2["raim"])
            else:
                reasons[i2["why"]] = reasons.get(i2["why"], 0) + 1

        raw, v1, v2 = map(np.array, (raw_e, v1_e, v2_e))
        hd = np.array(hdops)
        r = dict(
            scen=name, n=N,
            raw_p50=pct(raw, 50), raw_p90=pct(raw, 90), raw_p99=pct(raw, 99),
            v1_p50=pct(v1, 50), v1_p90=pct(v1, 90), v1_p99=pct(v1, 99), v1_avail=round(len(v1) / N, 3),
            v2_p50=pct(v2, 50), v2_p90=pct(v2, 90), v2_p99=pct(v2, 99), v2_avail=round(acc2 / N, 3),
            v2_raim=raim2, v2_rej=N - acc2,
            hdop_p50=pct(hd, 50), hdop_p99=pct(hd, 99),
            reasons=";".join("%s:%d" % (k, v) for k, v in sorted(reasons.items())),
        )
        rows.append(r)
        print("\n## " + name, flush=True)
        print("raw P50 %(raw_p50)s/P90 %(raw_p90)s/P99 %(raw_p99)s | v1 P90 %(v1_p90)s/P99 %(v1_p99)s av %(v1_avail)s | "
              "v2 P50 %(v2_p50)s/P90 %(v2_p90)s/P99 %(v2_p99)s av %(v2_avail)s RAIM %(v2_raim)d rej %(v2_rej)d %(reasons)s" % r,
              flush=True)

    csvp = os.path.join(HERE, "uwb_v2_results.csv")
    mdp = os.path.join(HERE, "uwb_v2_results.md")
    with open(csvp, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    cols = ["scen", "raw_p50", "raw_p90", "raw_p99", "v1_p90", "v1_p99", "v1_avail",
            "v2_p50", "v2_p90", "v2_p99", "v2_avail", "v2_raim", "v2_rej", "hdop_p99", "reasons"]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols)
    with open(mdp, "w") as f:
        f.write("# UWB 稳健定位 v2 对照（Huber+χ²+RAIM，N=%d）\n\n" % N)
        f.write("raw=网格+阻尼GN全量；v1=残差门限+RAIM(uwb_robust_demo)；v2=Huber IRLS+全局χ²+子集排除。\n\n")
        f.write(head + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
    print("\n[saved] " + csvp + "\n[saved] " + mdp, flush=True)


if __name__ == "__main__":
    run()
