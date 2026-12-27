"""Giao diện Streamlit giải phương trình một ẩn f(x) = 0 bằng Giải thuật Di truyền."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ga_solver.config import GAConfig, SolverConfig
from ga_solver.parser.expression import parse_function
from ga_solver.solver import SolveResult, find_roots
from ga_solver.visualization import PLOTLY_CONFIG, convergence_figure, function_figure

DEFAULT_EXPR = "exp(-x) - sin(x)"

# Tham số dừng sớm và solver: cố định, người dùng chỉ chỉnh tham số GA
FIXED_TOLERANCE = 1e-8   # ngưỡng dừng GA
FIXED_PATIENCE = 30      # số thế hệ liên tiếp không cải thiện thì dừng
FIXED_SOLVER = dict(
    n_subintervals=20,       # số khoảng con ban đầu
    root_tolerance=1e-6,     # ngưỡng nhận nghiệm
    exclusion_radius=1e-4,   # bán kính tách nghiệm
    max_retries=3,           # số lần thử lại khi khoảng con có đổi dấu
)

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
        "eval_expr": DEFAULT_EXPR,
        "eval_x": "0",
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
        pop_size = int(_slider_input("Kích thước quần thể (pop_size)", "pop_size", 20, 200, 100, 10))
        generations = int(_slider_input("Số thế hệ tối đa (generations)", "generations", 50, 200, 100, 25))
        crossover_rate = float(_slider_input("Xác suất lai ghép (crossover)", "crossover_rate", 0.7, 0.95, 0.8, 0.05, "%.2f"))
        mutation_rate = float(_slider_input("Xác suất đột biến (mutation)", "mutation_rate", 0.1, 0.25, 0.15, 0.01, "%.2f"))
        mutation_scale = float(_slider_input("Biên độ đột biến", "mutation_scale", 0.001, 0.1, 0.01, 0.001, "%.3f"))
        tournament_k = int(_slider_input("Tournament k", "tournament_k", 2, 10, 3, 1))
        elite_size = int(_slider_input("Elitism", "elite_size", 0, 10, 2, 1))

        use_seed = st.checkbox("Cố định seed ngẫu nhiên", value=True)
        seed = int(st.number_input("Seed", 0, 999999, 42, 1)) if use_seed else None

        st.caption(
            f"Cố định (không chỉnh): ngưỡng dừng GA {FIXED_TOLERANCE:.0e}, patience {FIXED_PATIENCE}, "
            f"{FIXED_SOLVER['n_subintervals']} khoảng con, ngưỡng nhận nghiệm {FIXED_SOLVER['root_tolerance']:.0e}, "
            f"bán kính tách {FIXED_SOLVER['exclusion_radius']:.0e}, thử lại {FIXED_SOLVER['max_retries']} lần khi đổi dấu."
        )

    solver_cfg = SolverConfig(**FIXED_SOLVER)
    if bounds_err:
        return None, solver_cfg, bounds_err

    ga_cfg = GAConfig(
        pop_size=pop_size, generations=generations, crossover_rate=crossover_rate,
        mutation_rate=mutation_rate, mutation_scale=mutation_scale, tournament_k=tournament_k,
        elite_size=elite_size, lower_bound=float(x_min), upper_bound=float(x_max),
        tolerance=FIXED_TOLERANCE, patience=FIXED_PATIENCE, seed=seed,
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

    st.caption("Kéo chuột để phóng to một vùng, lăn chuột để zoom, nháy đúp để về khung ban đầu.")
    c_plot, c_conv = st.columns(2, gap="medium")
    with c_plot: #vẽ đồ thị fx và các nghiệm màu đỏ, tự đồng scale nếu có tiệm cận đứng
        pop = result.runs[0].final_population if len(result.runs) == 1 else None
        fig = function_figure(f, ga_cfg.lower_bound, ga_cfg.upper_bound, roots=result.root_values or None, population=pop)
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)

    with c_conv: #vẽ quá trình hội tụ cho từng khoảng chia, mặc định hiển thị lần có error bé nhất
        if result.runs:
            default_idx = int(np.argmin([r.best_error for r in result.runs]))
            idx = st.session_state.get("conv_run_idx", default_idx)
            if not (0 <= idx < len(result.runs)):
                idx = default_idx
                st.session_state["conv_run_idx"] = idx
            a, b = result.intervals[idx]
            fig_c = convergence_figure(result.runs[idx], title=f"Quá trình hội tụ – khoảng [{a:.3g}, {b:.3g}]")
            st.plotly_chart(fig_c, width="stretch", config=PLOTLY_CONFIG)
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
                st.session_state["last_payload"] = (f, ga_cfg, solver_cfg, res, expr)
                if res.runs:
                    st.session_state["conv_run_idx"] = int(np.argmin([r.best_error for r in res.runs]))

    payload = st.session_state["last_payload"]
    if payload is not None:
        st.divider()
        f, cfg, solved_solver_cfg, res, solved_expr = payload
        if solved_expr.strip() != expr.strip():  # không để kết quả cũ nằm dưới phương trình mới
            st.info(f"Phương trình đã thay đổi. Bấm **Giải phương trình** để xem kết quả mới "
                    f"(kết quả trước là của `{solved_expr}`).")
        elif cfg != ga_cfg or solved_solver_cfg != solver_cfg:  # tham số/khoảng đổi: kết quả cũ hết hiệu lực
            st.info("Tham số GA hoặc khoảng [x min, x max] đã thay đổi. "
                    "Bấm **Giải phương trình** để chạy lại GA với tham số mới.")
        else:
            _render_results(f, cfg, res)


def _parse_x_value(text: str) -> float:
    """Đọc ô giá trị x bằng parser: nhận số (2.5, 2,5, -1e-3) hoặc biểu thức hằng (pi/2, sqrt(2), e^2)."""
    if "=" in text:
        raise ValueError("Ô giá trị x không được chứa dấu '='.")
    try:
        g = parse_function(text)
    except ValueError as e:
        raise ValueError(f"Giá trị x không hợp lệ: {e}") from None
    v0, v1 = g(0.0), g(1.0)
    if not (v0 == v1 or (math.isnan(v0) and math.isnan(v1))):  # giá trị đổi theo x -> có chứa biến x
        raise ValueError("Ô giá trị x chỉ nhận số hoặc biểu thức hằng (VD: 2.5, pi/2, sqrt(2)), không chứa biến x.")
    if math.isnan(v0):
        raise ValueError("Giá trị x không xác định.")
    return v0


def _fmt_value(v: float) -> str:
    return "Không xác định" if math.isnan(v) else f"{v:.10g}"


def _render_eval_tab() -> None:
    st.caption("Nhập biểu thức và giá trị x, hệ thống dùng bộ phân tích biểu thức để tính f(x). Nhấn Enter để tính.")
    c_expr, c_x = st.columns([3.0, 1.2], gap="small")
    expr = c_expr.text_input("Biểu thức f(x)", key="eval_expr", placeholder="VD: 2x^2 + sin(x) hoặc ln(x) + x = 2")
    x_text = c_x.text_input("Giá trị x", key="eval_x", placeholder="VD: 2.5, -1, pi/2")

    if not expr.strip() or not x_text.strip():
        st.info("Nhập đủ biểu thức và giá trị x để tính f(x).")
        return
    try:
        f = parse_function(expr)
    except ValueError as e:
        st.error(f"Lỗi cú pháp biểu thức: {e}")
        return
    try:
        x = _parse_x_value(x_text)
    except ValueError as e:
        st.error(str(e))
        return

    fx = f(x)
    is_equation = "=" in expr
    c1, c2 = st.columns(2)
    c1.metric("x", f"{x:.10g}")
    c2.metric("f(x) = VT − VP" if is_equation else "f(x)", _fmt_value(fx))
    if is_equation:  # phương trình VT = VP: hiện thêm giá trị từng vế
        left, right = expr.split("=")
        c3, c4 = st.columns(2)
        c3.metric("Vế trái VT(x)", _fmt_value(parse_function(left)(x)))
        c4.metric("Vế phải VP(x)", _fmt_value(parse_function(right)(x)))

    tol = FIXED_SOLVER["root_tolerance"]
    if math.isnan(fx):
        st.warning(f"f(x) không xác định tại x = {x:.10g}.")
    elif abs(fx) < tol:
        st.success(f"x = {x:.10g} được coi là nghiệm: |f(x)| = {abs(fx):.3e} < {tol:.0e} (ngưỡng nhận nghiệm của bộ giải).")
    else:
        st.caption(f"|f(x)| = {abs(fx):.6e}")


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
2. Điều chỉnh `x min`, `x max` và các tham số GA ở **Sidebar** bên trái. Nếu GA bỏ sót nghiệm, tăng `pop_size` hoặc `Số thế hệ tối đa`.
3. Tab **Tính giá trị f(x)**: nhập biểu thức và giá trị `x` (số như `2.5`, `2,5` hoặc biểu thức hằng như `pi/2`, `sqrt(2)`) để tính $f(x)$, dùng để kiểm tra lại một nghiệm.
4. **Giới hạn**: Chỉ tìm nghiệm thực trong $[x_{\\min}, x_{\\max}]$; hai nghiệm cách nhau dưới `exclusion_radius` ($10^{-4}$) sẽ được gộp thành một.
        """
    )


def main() -> None:
    st.set_page_config(page_title="Giải phương trình bằng Giải thuật Di truyền", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    _init_state()
    ga_cfg, solver_cfg, bounds_err = _render_sidebar()

    st.title("Giải phương trình bằng Giải thuật Di truyền")
    st.markdown('<p class="app-subtitle">Tìm nghiệm thực phương trình một ẩn f(x) = 0 trên khoảng [x_min, x_max].</p>', unsafe_allow_html=True)

    tab_solve, tab_eval, tab_guide = st.tabs(["Giải phương trình", "Tính giá trị f(x)", "Hướng dẫn sử dụng"])
    with tab_solve:
        _render_solver_tab(ga_cfg, solver_cfg, bounds_err)
    with tab_eval:
        _render_eval_tab()
    with tab_guide:
        _render_guide_tab()


if __name__ == "__main__":
    main()