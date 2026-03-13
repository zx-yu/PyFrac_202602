import numpy as np

def mu_of_t_factory(mu_schedule: dict):
    tt = np.array(mu_schedule["t_s"], dtype=float)
    mm = np.array(mu_schedule["mu_Pa_s"], dtype=float)

    def mu_of_t(t: float) -> float:
        if t <= tt[0]:
            return float(mm[0])
        if t >= tt[-1]:
            return float(mm[-1])
        return float(np.interp(t, tt, mm))

    return mu_of_t

def make_injection_table(T_END: float, Q0: float, Q_eps: float, T_ramp: float):
    """
    InjectionProperties 需要 2xN 表：第一行时间，第二行流量
    用 Q_eps + ramp 避免 t=0 突然冲压
    """
    inj_tbl = np.array([
        [0.0,   float(T_ramp), float(T_END)],
        [float(Q_eps), float(Q0), float(Q0)]
    ], dtype=float)
    return inj_tbl