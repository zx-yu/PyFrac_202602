import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "cases"
OUT_DIR.mkdir(parents=True, exist_ok=True)

cfg = {
    # ---------------- domain / mesh ----------------
    "domain_side_m": 10.0,     # 10m x 10m, domain = [-5,5] x [-5,5]
    "nx": 101,
    "ny": 101,

    # ---------------- rock ----------------
    "rock_name": "sandstone",
    "E_Pa": 20.76e9,
    "nu": 0.20,
    "KIC_Pa_sqrt_m": 0.6e6,

    # 法向夹持应力（裂隙面法向应力）
    "sigma0_Pa": 2.0e6,        # 2 MPa

    "minimum_width_m": 1e-9,

    # ---------------- gravity ----------------
    # 假设裂隙面为竖直面，y 为竖直向上方向；PyFrac 的重力项沿 y 方向起作用
    "use_gravity": True,

    # ---------------- initial fracture ----------------
    "fracture_diam_m": 0.5,    # 初始圆形裂隙直径 0.5m -> 半径 0.25m

    # 静态初始化：净压力 = p_fluid - sigma0
    "net_pressure_init_Pa": 0.1e6,   # 0.1 MPa（低压休眠态）

    # ---------------- fluid + injection ----------------
    "T_END_s": 3600.0,
    "pause_dt_s": 30.0,

    "mu_schedule": {
        "t_s": [0.0, 300.0, 1800.0, 3600.0],
        "mu_Pa_s": [3.0, 5.0, 12.0, 18.0]
    },

    "fluid_density": 1800.0,

    "Q0_m3_s": 2.0e-6,
    "Q_eps_m3_s": 1.0e-10,
    "T_ramp_s": 30.0,

    # ---------------- stability ----------------
    # 强烈建议给一个固定时间步，避免一步跳到 1000s 造成“闭合+询问”问题
    "fixed_dt_s": 2.0
}

out = OUT_DIR / "case_circular_aam_sandstone.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)

print("Saved:", out)