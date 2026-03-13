import numpy as np

def build_monitor_points():
    """
    2m、5m 两圈；每圈 4 个方向（±x、±y）=> 8 个点
    """
    pts = []
    for r in [2.0, 5.0]:
        pts += [[ r, 0.0], [-r, 0.0], [0.0,  r], [0.0, -r]]
    return np.array(pts, dtype=float)

def nearest_cell_indices(mesh, pts_xy):
    centers = mesh.CenterCoor  # (N,2)
    idxs = []
    for xy in pts_xy:
        d2 = np.sum((centers - xy[None, :])**2, axis=1)
        idxs.append(int(np.argmin(d2)))
    return idxs

def get_injection_pressure(fr, ctrl):
    """
    P0：源单元处的裂缝内流体压力（不是现场泵压）
    """
    pf = getattr(fr, "pFluid", None)
    if pf is None:
        return np.nan
    src = np.array(ctrl.injection_prop.sourceElem, dtype=int).ravel()
    if src.size == 0:
        return np.nan
    val = float(np.nanmean(np.asarray(pf)[src]))

    # 过滤发散值（避免打印/后续控制被污染）
    if (not np.isfinite(val)) or abs(val) > 1e9:
        return np.nan
    return val

def read_monitors(fr, monitor_elts, min_width):
    pf = getattr(fr, "pFluid", None)
    w = getattr(fr, "w", None)
    EltCrack = getattr(fr, "EltCrack", [])

    cracked = set(np.asarray(EltCrack, dtype=int).ravel().tolist()) if len(EltCrack) else set()

    pf_list = []
    conn = []

    for e in monitor_elts:
        in_crack = (e in cracked)

        # 贯通判据：在裂缝域内且开度超过阈值
        hit = False
        if w is not None and in_crack:
            ww = float(np.asarray(w)[e])
            if np.isfinite(ww) and ww > min_width:
                hit = True

        conn.append(1 if hit else 0)

        # 压力：未贯通时写 NaN，避免把“域外默认0”误当孔压
        if not hit or pf is None:
            pf_list.append(np.nan)
        else:
            v = float(np.asarray(pf)[e])
            if (not np.isfinite(v)) or abs(v) > 1e9:
                v = np.nan
            pf_list.append(v)

    return pf_list, conn