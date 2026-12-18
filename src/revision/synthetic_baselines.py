"""
合成数据：常规方法与 PINN 在同一口径（原始传感点与日期、解析真值）下的导数误差
逐种子计算 RMSE，再对种子取 mean ± std；PINN 数值读取 dataonly_syn/*.json 的 obs_points
输出：results/revision/synthetic_obs_points.json
用法：python revision/synthetic_baselines.py [场景,...]
"""
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / 'revision'))
from run_experiments import load_hole, load_layout                 # noqa: E402
from synthetic import make_synthetic, SCENARIOS        # noqa: E402
from baselines import derivatives                      # noqa: E402

RES = SRC.parent / 'results' / 'revision'
SEEDS = range(3)
METHODS = ['fd', 'sg', 'spline', 'ls_eq6']


def rmse(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.sqrt(np.mean((x[m] - y[m]) ** 2)))


def ms(xs: list[float]) -> list[float]:
    return [float(np.mean(xs)), float(np.std(xs, ddof=1))]


def main() -> None:
    scs = sys.argv[1].split(',') if len(sys.argv) > 1 else ['S1', 'S2']
    out = {}
    for sc in scs:
        tmpl = load_layout(SCENARIOS[sc]['template'])
        per = {m: {'v': [], 'a': []} for m in METHODS + ['dataonly', 'main']}
        for s in SEEDS:
            df, _ = make_synthetic(tmpl, sc, seed=s)
            for m in METHODS:
                v, a = derivatives(df, m)
                per[m]['v'].append(rmse(v, df['true_v'].values))
                per[m]['a'].append(rmse(a, df['true_a'].values))
            for m in ('dataonly', 'main'):
                f = RES / 'dataonly_syn' / f'{m}_{sc}_s{s}.json'
                if f.exists():
                    r = json.loads(f.read_text())['obs_points']
                    per[m]['v'].append(r['v'])
                    per[m]['a'].append(r['a'])
        out[sc] = {m: {k: ms(v) for k, v in d.items() if len(v) == len(SEEDS)} for m, d in per.items()}
    (RES / 'synthetic_obs_points.json').write_text(json.dumps(out, indent=1))
    for sc, d in out.items():
        for m, e in d.items():
            if e:
                print(f"{sc} {m:9s} v={e['v'][0]:.4f}±{e['v'][1]:.4f}  a={e['a'][0]:.4f}±{e['a'][1]:.4f}")


if __name__ == '__main__':
    main()
