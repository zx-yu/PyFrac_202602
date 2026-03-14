import sys, json
from pathlib import Path
import numpy as np

PYFRAC_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(PYFRAC_SRC))

from mesh import CartesianMesh
from properties import MaterialProperties, FluidProperties, InjectionProperties, SimulationProperties
from fracture_initialization import Geometry, InitializationParameters
from fracture import Fracture
from controller import Controller
from elasticity import load_isotropic_elasticity_matrix

from utils_profiles import mu_of_t_factory, make_injection_table
from utils_monitors import build_monitor_points, nearest_cell_indices, get_injection_pressure, read_monitors
from utils_viz import plot_three, save_png, place_windows


CASE_PATH = Path(__file__).resolve().parent / "cases" / "case_circular_aam_sandstone.json"
cfg = json.load(open(CASE_PATH, "r", encoding="utf-8"))

OUT_DIR = Path(__file__).resolve().parent / "1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- switches ----------------
ENABLE_LIVE_VIZ = False   # set True to show 3 live matplotlib windows during the run
SAVE_FINAL_PNGS = True    # save final front/fv/pn PNGs to ./1
SAVE_INITIAL_PNG = True   # save initial footprint PNG to ./1


# ---------------- domain / mesh ----------------
side = float(cfg["domain_side_m"])
Lx = Ly = side / 2.0
nx = int(cfg["nx"]); ny = int(cfg["ny"])
Mesh = CartesianMesh(Lx, Ly, nx, ny, symmetric=False)

# ---------------- rock ----------------
E = float(cfg["E_Pa"])
nu = float(cfg["nu"])
Eprime = E / (1.0 - nu**2)
KIC_bg = float(cfg["KIC_Pa_sqrt_m"])

sigma0 = float(cfg["sigma0_Pa"])
min_width = float(cfg["minimum_width_m"])

Solid = MaterialProperties(
    Mesh,
    Eprime,
    toughness=KIC_bg,
    confining_stress=sigma0,
    minimum_width=min_width
)

# ---------------- fluid ----------------
mu_of_t = mu_of_t_factory(cfg["mu_schedule"])
Fluid = FluidProperties(viscosity=mu_of_t(0.0),
                        density=float(cfg["fluid_density"]),
                        rheology="Newtonian")

# ---------------- injection ----------------
T_END = float(cfg["T_END_s"])
pause_dt = float(cfg["pause_dt_s"])
Q0 = float(cfg["Q0_m3_s"])
Q_eps = float(cfg["Q_eps_m3_s"])
T_ramp = float(cfg["T_ramp_s"])



inj_tbl = make_injection_table(T_END, Q0, Q_eps, T_ramp)
Injection = InjectionProperties(inj_tbl, Mesh, source_coordinates=[0.0, 0.0])

# ---------------- simulation properties ----------------
simulProp = SimulationProperties()
simulProp.finalTime = T_END
simulProp.frontAdvancing = "explicit"

# We use controller.output hook for logging; enable plotFigure ONLY to ensure controller.run() calls output.
# PyFrac internal plotting is disabled by leaving plotVar empty.
simulProp.plotFigure = True
simulProp.plotVar = []
simulProp.blockFigure = False

# Disable PyFrac internal saving/logging to speed up runs
simulProp.saveToDisk = False
simulProp.log2file = False

simulProp.symmetric = False

# gravity option
simulProp.gravity = bool(cfg["use_gravity"])

# save fv for final visualization (can set False for speed if you don't need fv plots)
simulProp.saveFluidVel = True
simulProp.saveFluidFlux = True

# avoid huge time jumps
fixed_dt = float(cfg.get("fixed_dt_s", 0.0))
if fixed_dt > 0:
    simulProp.fixedTmStp = fixed_dt

# ---------------- initialization: circular fracture with low net pressure ----------------
R_fr = float(cfg["fracture_diam_m"]) / 2.0
netp0 = float(cfg["net_pressure_init_Pa"])  # p_fluid - sigma0

C = load_isotropic_elasticity_matrix(Mesh, Solid.Eprime)

Fr_geometry = Geometry("radial", radius=R_fr)
init_param = InitializationParameters(
    Fr_geometry,
        regime="static",
    time=0.0,
    net_pressure=netp0,
    elasticity_matrix=C,
    tip_velocity=0.0
)

Fr = Fracture(Mesh, init_param, Solid, Fluid, Injection, simulProp)
controller = Controller(Fr, Solid, Fluid, Injection, simulProp)

# avoid interactive y/n if it ever closes
controller.PstvInjJmp = True

print(f"[CASE] domain={side}x{side}m, nx=ny={nx}, gravity={simulProp.gravity}")
print(f"[INIT] R_fr={R_fr} m, sigma0={sigma0/1e6:.2f} MPa, netp0={netp0/1e6:.2f} MPa")

# ---------------- monitors ----------------
monitor_pts = build_monitor_points()
monitor_elts = nearest_cell_indices(Mesh, monitor_pts)

# ---------------- visualization (optional) ----------------
# Live visualization can slow down the simulation; keep it OFF by default.
fig_front = fig_fv = fig_pn = None

if ENABLE_LIVE_VIZ:
    import matplotlib.pyplot as plt
    plt.ion()
    fig_front = plt.figure("Front / Footprint")
    fig_fv = plt.figure("Fluid velocity (fv)")
    fig_pn = plt.figure("Net pressure (pn)")
    place_windows([
        (fig_front, 20, 20, 640, 520),
        (fig_fv,   700, 20, 640, 520),
        (fig_pn,    20, 580, 640, 520),
    ])
    plt.show(block=False)

# save initial footprint png (no live windows required)
if SAVE_INITIAL_PNG:
    import matplotlib.pyplot as plt
    fig0_front = plt.figure("initial_front_saved"); fig0_front.clf(); fig0_front.add_subplot(111)
    fig0_fv = plt.figure("initial_fv_saved"); fig0_fv.clf(); fig0_fv.add_subplot(111)
    fig0_pn = plt.figure("initial_pn_saved"); fig0_pn.clf(); fig0_pn.add_subplot(111)
    plot_three(controller.fracture, fig0_front, fig0_fv, fig0_pn)
    save_png(fig0_front, OUT_DIR / "initial_front.png")
    plt.close(fig0_front); plt.close(fig0_fv); plt.close(fig0_pn)

# ---------------- data logging for future RL ----------------
records = []
last_pause_t = -1.0
next_pause = 0.0  # log from t=0
current_Q = float(Injection.injectionRate[1, -1])
Injection.injectionRate[1,-1]= 2 * current_Q # 注意，这里是为了改变Injection object。

#接下来要做的是加入随机岩石性质和深度学习的暂停-调整。
def rmax_from_elts(mesh, elts):
    elts = np.asarray(elts, dtype=int).ravel()
    if elts.size == 0:
        return 0.0
    pts = mesh.CenterCoor[elts, :]
    r = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2)
    return float(np.max(r))

def front_metrics(fr):
    R_fluid = rmax_from_elts(Mesh, getattr(fr, "EltChannel", []))
    R_frac  = rmax_from_elts(Mesh, getattr(fr, "EltCrack", []))
    return R_fluid, R_frac

def set_viscosity(ctrl, mu):
    ctrl.fluid_prop.viscosity = float(mu)
    ctrl.fluid_prop.muPrime = 12.0 * float(mu)
    try:
        ctrl.fracture.fluid_prop.viscosity = float(mu)
        ctrl.fracture.fluid_prop.muPrime = 12.0 * float(mu)
    except Exception:
        pass

def hooked_output(fr_advanced):
    global next_pause, last_pause_t, current_Q

    t = float(fr_advanced.time)
    if t + 1e-12 < next_pause:
        return

    # don’t “catch up” multiple pauses at the same t
    if abs(t - last_pause_t) < 1e-6:
        return
    last_pause_t = t
    next_pause = t + pause_dt

    # update viscosity at pause
    set_viscosity(controller, mu_of_t(t))

    P0 = get_injection_pressure(fr_advanced, controller)
    pf_list, conn = read_monitors(fr_advanced, monitor_elts, min_width)

    # store for RL
    rec = {
        "t": t,
        "Q": current_Q,
        "P0": P0,
    }

    R_fluid, R_frac = front_metrics(fr_advanced)
    rec["R_fluid_m"] = R_fluid
    rec["R_frac_m"]  = R_frac

    # flatten monitor data
    for i, p in enumerate(pf_list):
        rec[f"P_m{i}"] = p
    for i, c in enumerate(conn):
        rec[f"conn{i}"] = c
    records.append(rec)

    p0_mpa = (P0 / 1e6) if np.isfinite(P0) else np.nan
    print(f"[PAUSE] t={t:8.2f}s  mu={mu_of_t(t):6.2f} Pa*s  P0={p0_mpa:7.3f} MPa  Q={current_Q:.3e}")

    # update live plots (optional)
    if ENABLE_LIVE_VIZ and (fig_front is not None):
        plot_three(fr_advanced, fig_front, fig_fv, fig_pn)

controller.output = hooked_output

# ---------------- run ----------------

# controller.run()

t_end = T_END
pause_dt = pause_dt
next_log = 0.0

records = []
t_prev = 0.0
R_prev = 0.0

while controller.fracture.time < t_end - 1e-9:
    # 1) 推进一步（若 fixedTmStp=2s，会按这个步长）
    controller.advance_time_step()   # <- 如果报错，把 controller.py 对应函数名告诉我

    fr = controller.fracture
    t = float(fr.time)

    # 2) 每到日志时刻记录一次（从0开始）
    if t + 1e-12 >= next_log:
        next_log = t + pause_dt

        # 更新黏度（你原来在 pause 里做，现在放到这里）
        set_viscosity(controller, mu_of_t(t))

        P0 = get_injection_pressure(fr, controller)
        pf_list, conn = read_monitors(fr, monitor_elts, min_width)

        # 前缘半径（我们用 EltChannel / EltCrack）
        R_fluid, R_frac = front_metrics(fr)

        # 前缘速度（差分）
        dt = max(t - t_prev, 1e-12)
        v_fluid = (R_fluid - R_prev) / dt

        rec = {"t": t, "Q": current_Q, "P0": P0,
               "R_fluid_m": R_fluid, "R_frac_m": R_frac,
               "v_fluid_m_s": v_fluid}
        for i, p in enumerate(pf_list):
            rec[f"P_m{i}"] = p
        for i, c in enumerate(conn):
            rec[f"conn{i}"] = c
        records.append(rec)

        p0_mpa = (P0/1e6) if np.isfinite(P0) else np.nan
        print(f"[LOG] t={t:8.2f}s P0={p0_mpa:7.3f}MPa Rf={R_fluid:5.2f} Rc={R_frac:5.2f}")

        # 可视化更新（可选）
        plot_three(fr, fig_front, fig_fv, fig_pn)

        t_prev = t
        R_prev = R_fluid

# save final pngs (no live windows required)
if SAVE_FINAL_PNGS:
    import matplotlib.pyplot as plt
    figF = plt.figure("final_front_saved"); figF.clf(); figF.add_subplot(111)
    figV = plt.figure("final_fv_saved"); figV.clf(); figV.add_subplot(111)
    figP = plt.figure("final_pn_saved"); figP.clf(); figP.add_subplot(111)
    plot_three(controller.fracture, figF, figV, figP)
    save_png(figF, OUT_DIR / "final_front.png")
    save_png(figV, OUT_DIR / "final_fv.png")
    save_png(figP, OUT_DIR / "final_pn.png")
    plt.close(figF); plt.close(figV); plt.close(figP)

def save_summary_plots(df, out_dir: Path):
    import matplotlib.pyplot as plt
    import numpy as np

    t_min = df["t"].to_numpy() / 60.0
    P0_MPa = df["P0"].to_numpy() / 1e6
    Q_mL_s = df["Q"].to_numpy() * 1e6  # m^3/s -> mL/s

    # breakdown candidate: peak injection pressure
    i_peak = int(np.nanargmax(P0_MPa)) if np.isfinite(P0_MPa).any() else 0
    t_peak = float(t_min[i_peak]) if len(t_min) else float('nan')

    # 1) 注浆压力 + 注入流量（双y轴，单图）
    fig = plt.figure()
    ax1 = fig.add_subplot(111)
    ax1.plot(t_min, P0_MPa)
    ax1.set_xlabel("Time (min)")
    ax1.set_ylabel("Injection pressure P0 (MPa)")
    ax1.grid(True, which="both", linestyle="--", linewidth=0.5)

    ax2 = ax1.twinx()
    ax2.plot(t_min, Q_mL_s)
    ax2.set_ylabel("Injection rate Q (mL/s)")

    if np.isfinite(t_peak):
        ax1.axvline(t_peak, linestyle=":", linewidth=1.0)
    fig.suptitle("Injection pressure and rate vs time")
    fig.tight_layout()
    fig.savefig(str(out_dir / "ts_pressure_rate.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2) 前缘位置：R_fluid, R_frac
    if "R_fluid_m" in df.columns and "R_frac_m" in df.columns:
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot(t_min, df["R_fluid_m"].to_numpy(), label="R_fluid")
        ax.plot(t_min, df["R_frac_m"].to_numpy(), label="R_frac")
        ax.set_xlabel("Time (min)")
        ax.set_ylabel("Front radius (m)")
        ax.grid(True, which="both", linestyle="--", linewidth=0.5)
        if np.isfinite(t_peak):
            ax.axvline(t_peak, linestyle=":", linewidth=1.0)
        if np.isfinite(t_peak):
            ax.axvline(t_peak, linestyle=":", linewidth=1.0)
        ax.legend()
        fig.suptitle("Fluid and fracture front radius vs time")
        fig.tight_layout()
        fig.savefig(str(out_dir / "ts_front_radius.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

        # 3) 前缘速度（差分）
        t_s = df["t"].to_numpy()
        Rf = df["R_fluid_m"].to_numpy()
        Rc = df["R_frac_m"].to_numpy()

        # 用 numpy gradient 更平滑
        v_f = np.gradient(Rf, t_s)
        v_c = np.gradient(Rc, t_s)

        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.plot(t_min, v_f, label="v_fluid")
        ax.plot(t_min, v_c, label="v_frac")
        ax.set_xlabel("Time (min)")
        ax.set_ylabel("Front speed (m/s)")
        ax.grid(True, which="both", linestyle="--", linewidth=0.5)
        if np.isfinite(t_peak):
            ax.axvline(t_peak, linestyle=":", linewidth=1.0)
        ax.legend()
        fig.suptitle("Front speed vs time")
        fig.tight_layout()
        fig.savefig(str(out_dir / "ts_front_speed.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

# save records to CSV
import pandas as pd

csv_path = OUT_DIR / "obs_timeseries.csv"
df = pd.DataFrame(records)
df.to_csv(csv_path, index=False)
print(f"[DATA] saved: {csv_path}")
save_summary_plots(df, OUT_DIR)
print(f"[PLOTS] saved to: {OUT_DIR}")

print("Simulation finished.")