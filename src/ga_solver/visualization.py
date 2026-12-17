import matplotlib.pyplot as plt
import numpy as np

from ga_solver.ga.algorithm import GAResult
from ga_solver.ga.fitness import Func


def plot_convergence(result: GAResult):
    fig, ax = plt.subplots()
    ax.plot(result.best_history, label="Best fitness")
    ax.plot(result.mean_history, label="Mean fitness")
    ax.set_xlabel("Thế hệ")
    ax.set_ylabel("Fitness")
    ax.set_title("Quá trình hội tụ")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def plot_function(f: Func, lower: float, upper: float,
                  roots: list[float] | None = None,
                  population: np.ndarray | None = None, n_points: int = 1000):
    x = np.linspace(lower, upper, n_points)
    with np.errstate(all="ignore"):
        y = np.asarray(f(x), dtype=float)
    y[~np.isfinite(y)] = np.nan

    fig, ax = plt.subplots()
    ax.plot(x, y, label="f(x)")
    ax.axhline(0, color="gray", linewidth=0.8)
    if population is not None:
        with np.errstate(all="ignore"):
            ax.scatter(population, f(population), s=10, alpha=0.4, label="Quần thể cuối")
    if roots:
        ax.scatter(roots, np.zeros(len(roots)), color="red", zorder=5, label="Nghiệm")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


# ---------------------------------------------------------------- đồ thị tương tác (Plotly) cho giao diện

PLOTLY_CONFIG = {
    "scrollZoom": True,  # lăn chuột để zoom
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def function_figure(f: Func, lower: float, upper: float,
                    roots: list[float] | None = None,
                    population: np.ndarray | None = None,
                    n_points: int = 4000, title: str | None = None):
    """Đồ thị f(x) zoom được: kéo chuột để phóng to một vùng, nháy đúp để về khung ban đầu."""
    import plotly.graph_objects as go

    x = np.linspace(lower, upper, n_points)
    with np.errstate(all="ignore"):
        y = np.broadcast_to(np.asarray(f(x), dtype=float), x.shape).copy()
    y[~np.isfinite(y)] = np.nan

    # Hàm có tiệm cận đứng (tan, 1/x, ...): khung ban đầu bỏ phần nhọn để vẫn thấy rõ nghiệm,
    # và ngắt nét tại chỗ nhảy dấu để không vẽ đường thẳng đứng nối hai nhánh.
    y_range = None
    fin = y[np.isfinite(y)]
    if fin.size >= 20:
        q05, q95 = np.percentile(fin, [5, 95])
        rspan = max(float(q95 - q05), 1.0)
        full = float(fin.max() - fin.min())
        if full > 25.0 * rspan and full > 100.0:
            y_range = [min(float(q05) - 0.25 * rspan, -1.0), max(float(q95) + 0.25 * rspan, 1.0)]
            with np.errstate(invalid="ignore"):
                jump = (np.abs(np.diff(y)) > 10.0 * rspan) & (np.sign(y[:-1]) != np.sign(y[1:]))
            y[1:][jump] = np.nan

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="f(x)", line=dict(color="#2563EB", width=2),
                             hovertemplate="x = %{x:.6g}<br>f(x) = %{y:.4g}<extra></extra>"))
    if population is not None and len(population):
        pop = np.asarray(population, dtype=float)
        with np.errstate(all="ignore"):
            pop_y = np.broadcast_to(np.asarray(f(pop), dtype=float), pop.shape)
        fig.add_trace(go.Scatter(x=pop, y=pop_y, mode="markers", name="Quần thể cuối",
                                 marker=dict(size=6, color="#F59E0B", opacity=0.5),
                                 hovertemplate="x = %{x:.6g}<extra>Quần thể</extra>"))
    if roots:
        fig.add_trace(go.Scatter(x=list(roots), y=[0.0] * len(roots), mode="markers", name="Nghiệm",
                                 marker=dict(size=10, color="#DC2626", line=dict(width=1, color="white")),
                                 hovertemplate="Nghiệm x = %{x:.10g}<extra></extra>"))
    fig.add_hline(y=0, line_width=1, line_color="gray")
    fig.update_layout(
        title=title or f"Đồ thị f(x) trên [{lower:g}, {upper:g}]",
        xaxis_title="x", yaxis_title="f(x)", height=420, hovermode="closest",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
    )
    if y_range is not None:
        fig.update_yaxes(range=y_range)
    return fig


def convergence_figure(result: GAResult, title: str = "Quá trình hội tụ"):
    """Best/Mean fitness theo thế hệ, zoom được."""
    import plotly.graph_objects as go

    gens = list(range(len(result.best_history)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=gens, y=result.best_history, mode="lines", name="Best fitness",
                             line=dict(color="#2563EB", width=2)))
    fig.add_trace(go.Scatter(x=gens, y=result.mean_history, mode="lines", name="Mean fitness",
                             line=dict(color="#F59E0B", width=2)))
    fig.update_traces(hovertemplate="%{y:.8g}")
    fig.update_layout(
        title=title, xaxis_title="Thế hệ", yaxis_title="Fitness", height=420, hovermode="x unified",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
    )
    return fig