from pathlib import Path

def ensure_axes(fig):
    try:
        fig.clf()
    except Exception:
        pass
    fig.add_subplot(111)
    return fig

def save_png(fig, path: Path):
    try:
        fig.savefig(str(path), dpi=200, bbox_inches="tight")
        print(f"[PNG] saved: {path}")
    except Exception as e:
        print(f"[PNG] save failed: {path} ({type(e).__name__}: {e})")

def place_windows(figs):
    """
    尝试把窗口摆开（不同后端兼容性不同，失败就忽略）
    figs: list[(fig, x, y, w, h)]
    """
    for fig, x, y, w, h in figs:
        m = fig.canvas.manager
        try:
            m.window.wm_geometry(f"{w}x{h}+{x}+{y}")  # TkAgg
            continue
        except Exception:
            pass
        try:
            m.window.setGeometry(x, y, w, h)          # QtAgg
            continue
        except Exception:
            pass

def plot_three(fr, fig_front, fig_fv, fig_pn):
    """
    用 PyFrac 自带 plot_fracture 画：
      - footprint（前沿）
      - fv（流速）
      - pn（净压力，作为裂缝面应力响应 proxy）
    """
    import matplotlib.pyplot as plt

    # front
    ensure_axes(fig_front)
    Fig = fr.plot_fracture(variable="mesh", fig=fig_front, projection="2D")
    Fig = fr.plot_fracture(variable="footprint", fig=Fig, projection="2D")

    # fv
    try:
        ensure_axes(fig_fv)
        Fig = fr.plot_fracture(variable="fv", fig=fig_fv, projection="2D_clrmap")
        Fig = fr.plot_fracture(variable="footprint", fig=Fig, projection="2D")
    except Exception:
        ax = fig_fv.get_axes()[0]
        ax.clear()
        ax.text(0.5, 0.5, "fv not available", ha="center", va="center")
        ax.set_axis_off()

    # pn
    try:
        ensure_axes(fig_pn)
        Fig = fr.plot_fracture(variable="pn", fig=fig_pn, projection="2D_clrmap")
        Fig = fr.plot_fracture(variable="footprint", fig=Fig, projection="2D")
    except Exception:
        ax = fig_pn.get_axes()[0]
        ax.clear()
        ax.text(0.5, 0.5, "pn not available", ha="center", va="center")
        ax.set_axis_off()

    plt.pause(0.001)