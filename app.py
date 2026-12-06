"""Giao diện Streamlit giải phương trình một ẩn f(x) = 0 bằng Giải thuật Di truyền."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ga_solver.config import GAConfig, SolverConfig
from ga_solver.parser.expression import parse_function
from ga_solver.solver import SolveResult, find_roots
from ga_solver.visualization import plot_convergence, plot_function

DEFAULT_EXPR = "exp(-x) - sin(x)"

# (nhãn, chuỗi chèn hoặc mã điều khiển, độ dịch con trỏ sau khi chèn)
ZONE_NUM_KEYS = [
    [("7", "7", 1), ("8", "8", 1), ("9", "9", 1), ("÷", "/", 1), ("⌫", "__BS__", 0)],
    [("4", "4", 1), ("5", "5", 1), ("6", "6", 1), ("×", "*", 1), ("AC", "__AC__", 0)],
    [("1", "1", 1), ("2", "2", 1), ("3", "3", 1), ("−", "-", 1), ("←", "__LEFT__", 0)],
    [("0", "0", 1), (".", ".", 1), ("=", " = ", 3), ("+", "+", 1), ("→", "__RIGHT__", 0)],
]

ZONE_FUNC_KEYS = [
    [("x", "x", 1), ("π", "pi", 2), ("e", "e", 1), ("(", "(", 1), (")", ")", 1), ("|x|", "abs()", 4)],
    [("x²", "^2", 2), ("xⁿ", "^", 1), ("√", "sqrt()", 5), ("exp", "exp()", 4), ("ln", "ln()", 3), ("logₐ", "log(, )", 4)],
    [("sin", "sin()", 4), ("cos", "cos()", 4), ("tan", "tan()", 4), ("asin", "asin()", 5), ("acos", "acos()", 5), ("atan", "atan()", 5)],
    [("sinh", "sinh()", 5), ("cosh", "cosh()", 5), ("tanh", "tanh()", 5), (",", ", ", 2), ("%", "%", 1), ("x⁻¹", "^(-1)", 5)],
]

CSS = """
<style>
.block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1160px; }
[data-testid="stSidebar"] { border-right: 1px solid rgba(128,128,128,.2); }
.kb-title { font-size: .78rem; font-weight: 600; opacity: .75; margin-bottom: .4rem; padding-bottom: .25rem; border-bottom: 1px solid rgba(128,128,128,.22); }
.sb-lbl { font-size: .85rem; margin: .35rem 0 .1rem; }
div[data-testid="stVerticalBlockBorderWrapper"] .stButton > button {
    min-height: 2.3rem; padding: .2rem; font-size: .88rem; border-radius: 6px; white-space: nowrap;
}
.stButton > button[kind="primary"] { background-color: #2563EB; border-color: #2563EB; color: #FFF; font-weight: 600; }
.stButton > button[kind="primary"]:hover { background-color: #1D4ED8; border-color: #1D4ED8; color: #FFF; }
[data-baseweb="tab-highlight"] { background-color: #2563EB !important; }
button[role="tab"][aria-selected="true"] p { color: #2563EB !important; font-weight: 600; }
</style>
"""


def _init_state() -> None:
    defaults = {
        "expr_text": DEFAULT_EXPR,
        "expr_input": DEFAULT_EXPR,
        "cursor_pos": len(DEFAULT_EXPR),
        "show_keyboard": True,
        "last_payload": None,
        "x_min": -10.0,
        "x_max": 10.0,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def _sync_text() -> None:
    text = st.session_state.get("expr_input", "")
    st.session_state["expr_text"] = text
    st.session_state["cursor_pos"] = len(text)


def _press_key(action: str, offset: int) -> None:
    text = st.session_state["expr_text"]
    pos = max(0, min(st.session_state["cursor_pos"], len(text)))
    if action == "__AC__":
        st.session_state.update(expr_text="", expr_input="", cursor_pos=0, last_payload=None)
        return
    if action == "__LEFT__":
        st.session_state["cursor_pos"] = max(0, pos - 1)
        return
    if action == "__RIGHT__":
        st.session_state["cursor_pos"] = min(len(text), pos + 1)
        return
    if action == "__BS__":
        if pos > 0:
            text = text[: pos - 1] + text[pos:]
            pos -= 1
    else:
        text = text[:pos] + action + text[pos:]
        pos += offset
    st.session_state["expr_text"] = text
    st.session_state["expr_input"] = text
    st.session_state["cursor_pos"] = pos


def _slider_input(
    label: str,
    key: str,
    lo: int | float = 0,
    hi: int | float = 1,
    default: int | float = 0,
    step: int | float = 1,
    fmt: str | None = None,
    options: list[float] | None = None,
) -> int | float:
    """Thanh trượt đồng bộ hai chiều với ô nhập tay bên phải; ép về biên nếu nhập ngoài khoảng."""
    is_int = options is None and isinstance(default, int) and isinstance(lo, int) and isinstance(hi, int)
    s_key, t_key = f"_sl_{key}", f"_tx_{key}"

    def _fmt(v: int | float) -> str:
        if options is not None:
            return f"{v:.0e}"
        return str(int(v)) if is_int else (format(v, fmt.lstrip("%")) if fmt else f"{v:g}")

    st.session_state.setdefault(key, default)
    st.session_state.setdefault(s_key, st.session_state[key])
    st.session_state.setdefault(t_key, _fmt(st.session_state[key]))

    def _from_slider() -> None:
        v = st.session_state[s_key]
        st.session_state[key] = v
        st.session_state[t_key] = _fmt(v)

    def _from_text() -> None:
        raw = st.session_state[t_key].strip().replace(",", ".")
        try:
            v = float(raw)
        except ValueError:
            st.session_state[t_key] = _fmt(st.session_state[key])
            return
        if options is not None:
            lo_o, hi_o = min(options), max(options)
            if v <= lo_o:
                val: int | float = lo_o
            elif v >= hi_o:
                val = hi_o
            else:
                val = min(options, key=lambda o: abs(math.log10(v) - math.log10(o)))
        else:
            clamped = min(max(v, float(lo)), float(hi))
            val = int(round(clamped)) if is_int else round(clamped, 6)
        st.session_state[key] = val
        st.session_state[s_key] = val
        st.session_state[t_key] = _fmt(val)

    st.markdown(f'<div class="sb-lbl">{label}</div>', unsafe_allow_html=True)
    c_sl, c_tx = st.columns([1.9, 1.0], gap="small", vertical_alignment="center")
    if options is not None:
        c_sl.select_slider(label, options, key=s_key, label_visibility="collapsed", format_func=lambda v: f"{v:.0e}", on_change=_from_slider)
    else:
        c_sl.slider(label, lo, hi, step=step, key=s_key, label_visibility="collapsed", format=fmt, on_change=_from_slider)
    c_tx.text_input(label, key=t_key, label_visibility="collapsed", on_change=_from_text)
    return st.session_state[key]


def _render_sidebar() -> tuple[GAConfig | None, SolverConfig, str | None]:
    with st.sidebar:
        st.header("Cấu hình thuật toán")
        c1, c2 = st.columns(2)
        x_min = c1.number_input("x min", key="x_min", step=1.0, format="%.4g")
        x_max = c2.number_input("x max", key="x_max", step=1.0, format="%.4g")
        bounds_err = "x min phải nhỏ hơn x max." if x_min >= x_max else None
        if bounds_err:
            st.error(bounds_err)

        st.divider()
        pop_size = int(_slider_input("Kích thước quần thể (pop_size)", "pop_size", 20, 500, 100, 10))
        generations = int(_slider_input("Số thế hệ tối đa (generations)", "generations", 50, 1000, 200, 25))
        crossover_rate = float(_slider_input("Xác suất lai ghép (crossover)", "crossover_rate", 0.0, 1.0, 0.9, 0.05, "%.2f"))
        mutation_rate = float(_slider_input("Xác suất đột biến (mutation)", "mutation_rate", 0.0, 1.0, 0.2, 0.05, "%.2f"))
        mutation_scale = float(_slider_input("Biên độ đột biến", "mutation_scale", 0.001, 0.1, 0.01, 0.001, "%.3f"))
        tournament_k = int(_slider_input("Tournament k", "tournament_k", 2, 10, 3, 1))
        elite_size = int(_slider_input("Elitism", "elite_size", 0, 10, 2, 1))

        use_seed = st.checkbox("Cố định seed ngẫu nhiên", value=True)
        seed = int(st.number_input("Seed", 0, 999999, 42, 1)) if use_seed else None

        with st.expander("Tham số nâng cao (Dừng sớm & Solver)"):
            tol = float(_slider_input("Ngưỡng dừng GA", "tol", default=1e-8, options=[1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]))
            patience = int(_slider_input("Patience", "patience", 10, 200, 50, 5))
            n_sub = int(_slider_input("Số khoảng con ban đầu", "n_sub", 1, 100, 20, 1))
            root_tol = float(_slider_input("Ngưỡng nhận nghiệm", "root_tol", default=1e-6, options=[1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]))
            excl = float(_slider_input("Bán kính tách nghiệm", "excl", default=1e-4, options=[1e-2, 1e-3, 1e-4, 1e-5]))
            retries = int(_slider_input("Số lần thử lại khi đổi dấu", "retries", 0, 10, 3, 1))

    solver_cfg = SolverConfig(n_subintervals=n_sub, root_tolerance=root_tol, exclusion_radius=excl, max_retries=retries)
    if bounds_err:
        return None, solver_cfg, bounds_err

    ga_cfg = GAConfig(
        pop_size=pop_size, generations=generations, crossover_rate=crossover_rate,
        mutation_rate=mutation_rate, mutation_scale=mutation_scale, tournament_k=tournament_k,
        elite_size=elite_size, lower_bound=float(x_min), upper_bound=float(x_max),
        tolerance=tol, patience=patience, seed=seed,
    )
    return ga_cfg, solver_cfg, None


def _render_keyboard() -> None:
    with st.container(border=True):
        col_num, col_func = st.columns([1.0, 1.32], gap="medium")
        with col_num:
            #st.markdown('<div class="kb-title">Số, phép toán & điều hướng</div>', unsafe_allow_html=True)
            for r, row in enumerate(ZONE_NUM_KEYS):
                for c, (col, (lbl, act, off)) in enumerate(zip(st.columns(len(row), gap="small"), row)):
                    col.button(lbl, key=f"kn_{r}_{c}", width="stretch", on_click=_press_key, args=(act, off))
        with col_func:
            #st.markdown('<div class="kb-title">Hàm lượng giác, hằng số & phép biến đổi</div>', unsafe_allow_html=True)
            for r, row in enumerate(ZONE_FUNC_KEYS):
                for c, (col, (lbl, tok, off)) in enumerate(zip(st.columns(len(row), gap="small"), row)):
                    col.button(lbl, key=f"kf_{r}_{c}", width="stretch", on_click=_press_key, args=(tok, off))


def _render_results(f, ga_cfg: GAConfig, result: SolveResult) -> None:
    st.subheader("Kết quả")
    max_err = max((r.error for r in result.roots), default=None)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Số nghiệm", len(result.roots))
    m2.metric("Thời gian", f"{result.elapsed_time * 1000:.1f} ms" if result.elapsed_time < 1 else f"{result.elapsed_time:.3f} s")
    m3.metric("Số lần chạy GA", len(result.runs))
    m4.metric("Sai số lớn nhất", f"{max_err:.2e}" if max_err is not None else "—")

    if result.found:
        df = pd.DataFrame([
            {"STT": i, "Nghiệm x": f"{r.x:.10g}", "Sai số |f(x)|": f"{r.error:.3e}", "Số thế hệ": r.generations}
            for i, r in enumerate(result.roots, 1)
        ])
        st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.warning("Không tìm thấy nghiệm thực thỏa mãn ngưỡng sai số trong khoảng đã chọn.")

    c_plot, c_conv = st.columns(2, gap="medium")
    with c_plot: #vẽ đồ thị fx và các nghiệm màu đỏ, tự đồng scale nếu có tiệm cận đứng
        pop = result.runs[0].final_population if len(result.runs) == 1 else None
        fig = plot_function(f, ga_cfg.lower_bound, ga_cfg.upper_bound, roots=result.root_values or None, population=pop)
        ax = fig.axes[0]
        if ax.lines:
            y = np.asarray(ax.lines[0].get_ydata(), dtype=float)
            fin = y[np.isfinite(y)]
            if fin.size >= 20:
                q05, q95 = np.percentile(fin, [5, 95])
                rspan = max(float(q95 - q05), 1.0)
                if float(fin.max() - fin.min()) > 25.0 * rspan and float(fin.max() - fin.min()) > 100.0:
                    ax.set_ylim(min(float(q05) - 0.25 * rspan, -1.0), max(float(q95) + 0.25 * rspan, 1.0))
        ax.set_title(f"Đồ thị f(x) trên [{ga_cfg.lower_bound:g}, {ga_cfg.upper_bound:g}]")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with c_conv: #vẽ quá trình hội tụ cho từng khoảng chia, mặc định hiển thị lần có error bé nhất
        if result.runs:
            default_idx = int(np.argmin([r.best_error for r in result.runs]))
            idx = st.session_state.get("conv_run_idx", default_idx)
            if not (0 <= idx < len(result.runs)):
                idx = default_idx
                st.session_state["conv_run_idx"] = idx
            fig_c = plot_convergence(result.runs[idx])
            fig_c.tight_layout()
            st.pyplot(fig_c, width="stretch")
            plt.close(fig_c)
            if len(result.runs) > 1:
                st.selectbox(
                    "Khoảng con xem hội tụ", range(len(result.runs)), key="conv_run_idx",
                    format_func=lambda i: f"Lần {i+1} [{result.intervals[i][0]:.3g}, {result.intervals[i][1]:.3g}] | min = {result.runs[i].best_error:.2e}",
                )


def _render_solver_tab(ga_cfg: GAConfig | None, solver_cfg: SolverConfig, bounds_err: str | None) -> None:
    c_in, c_kb = st.columns([6.4, 1.6], gap="small")
    c_in.text_input(
        "Phương trình f(x) = 0", key="expr_input", label_visibility="collapsed",
        placeholder="Nhập phương trình, VD: 2x^2 + sin(x) = 3 hoặc log(x, 3) = 2",
        on_change=_sync_text,
    )
    if c_kb.button("Ẩn bàn phím" if st.session_state["show_keyboard"] else "Hiện bàn phím", width="stretch"):
        st.session_state["show_keyboard"] = not st.session_state["show_keyboard"]
        st.rerun()

    expr = st.session_state.get("expr_input", st.session_state["expr_text"])
    st.session_state["expr_text"] = expr

    parse_err = None
    if expr.strip():
        try:
            parse_function(expr)
        except ValueError as e:
            parse_err = str(e)
            st.caption(f":red[Lỗi cú pháp: {parse_err}]")

    if st.session_state["show_keyboard"]:
        _render_keyboard()

    st.write("")
    if st.button("Giải phương trình", type="primary", width="stretch"):
        if bounds_err:
            st.error(bounds_err)
        elif not expr.strip():
            st.warning("Vui lòng nhập phương trình trước khi giải.")
        elif parse_err:
            st.error(parse_err)
        elif ga_cfg is not None:
            with st.spinner("Đang chạy giải thuật di truyền..."):
                f = parse_function(expr)
                res = find_roots(f, ga_cfg, solver_cfg)
                st.session_state["last_payload"] = (f, ga_cfg, res, expr)
                if res.runs:
                    st.session_state["conv_run_idx"] = int(np.argmin([r.best_error for r in res.runs]))

        payload = st.session_state["last_payload"]
        if payload is not None:
            st.divider()
            f, cfg, res, solved_expr = payload
            if solved_expr.strip() != expr.strip():  # không để kết quả cũ nằm dưới phương trình mới
                st.info(f"Phương trình đã thay đổi. Bấm **Giải phương trình** để xem kết quả mới "
                        f"(kết quả trước là của `{solved_expr}`).")
            else:
                _render_results(f, cfg, res)


def _render_guide_tab() -> None:
    st.markdown(
        """
### 1. Các phương trình hệ thống có thể giải
Hệ thống tìm **nghiệm thực** của phương trình một ẩn $f(x) = 0$ trên đoạn $[x_{\\min}, x_{\\max}]$ bằng **Giải thuật Di truyền** kết hợp **chia đệ quy khoảng**, không cần đạo hàm hay điểm xuất phát:

| Nhóm phương trình | Ví dụ nhập | Khoảng gợi ý |
|---|---|---|
| Đa thức | `x^3 - 2x^2 - 5x + 6 = 0` | `[-10, 10]` |
| Lượng giác | `sin(10x) = 0` | `[-10, 10]` |
| Siêu việt (mũ, lượng giác) | `exp(-x) = sin(x)` | `[0, 10]` |
| Logarit nhiều cơ số | `ln(x) + x = 2`, `log(x, 3) = 2`, `log5(x + 1) = 1` | `[-5, 10]` |
| Hàm gián đoạn / có tiệm cận | `tan(x) = x` | `[-10, 10]` |
| Hyperbolic & trị tuyệt đối | `cosh(x) = 3` hoặc `abs(x^2 - 4) = 2` | `[-10, 10]` |
| Nghiệm kép (không đổi dấu) | `sin(x)^2 = 0` hoặc `(x - 1)^2 = 0` | `[-5, 5]` |

### 2. Cú pháp nhập biểu thức
- Nhập `f(x)` (hiểu $f(x) = 0$) hoặc `VT = VP` (tự chuyển thành `VT - VP = 0`).
- **Biến & hằng số**: `x`, `pi`, `e` (không phân biệt hoa/thường).
- **Toán tử**: `+`, `-`, `*`, `/`, `%`, `^` hoặc `**`, ngoặc `( )`, hỗ trợ nhân ngầm (`2x`, `3x^2`, `2sin(x)`, `(x+1)(x-1)`), dấu `,` trong số thập phân (`2,5`) tự đổi sang `.`.
- **Logarit nhiều cơ số**: dùng `log(biểu_thức, cơ_số)` (ví dụ `log(x, 3)`, `log(x, 0.5)`, `log(2, 5)`) hoặc viết gọn `logN(x)` với cơ số nguyên dương (ví dụ `log2(x)`, `log3(x)`, `log10(x)`). `ln(x)` và `log(x)` mặc định là cơ số $e$.
- **Hàm khác**: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `exp`, `sqrt`, `abs`.

### 3. Hướng dẫn sử dụng & giới hạn
1. Nhập trực tiếp bằng **bàn phím máy** hoặc bấm **bàn phím ảo** (nút `⌫` xoá 1 ký tự, `AC` xoá tất cả, `←`/`→` di chuyển con trỏ); bấm **Giải phương trình**.
2. Điều chỉnh `x min`, `x max` và các tham số GA ở **Sidebar** bên trái. Nếu hàm dao động dày hoặc có nhiều nghiệm, tăng `pop_size` hoặc `Số khoảng con ban đầu`.
3. **Giới hạn**: Chỉ tìm nghiệm thực trong $[x_{\\min}, x_{\\max}]$; hai nghiệm cách nhau dưới `exclusion_radius` ($10^{-4}$) sẽ được gộp thành một.
        """
    )


def main() -> None:
    st.set_page_config(page_title="Giải phương trình bằng Giải thuật Di truyền", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    _init_state()
    ga_cfg, solver_cfg, bounds_err = _render_sidebar()

    st.title("Giải phương trình bằng Giải thuật Di truyền")
    st.markdown('<p class="app-subtitle">Tìm nghiệm thực phương trình một ẩn f(x) = 0 trên khoảng [x_min, x_max].</p>', unsafe_allow_html=True)

    tab_solve, tab_guide = st.tabs(["Giải phương trình", "Hướng dẫn sử dụng"])
    with tab_solve:
        _render_solver_tab(ga_cfg, solver_cfg, bounds_err)
    with tab_guide:
        _render_guide_tab()


if __name__ == "__main__":
    main()
