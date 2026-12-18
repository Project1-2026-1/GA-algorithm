import heapq
import time
from dataclasses import dataclass, field, replace

import numpy as np

from ga_solver.config import GAConfig, SolverConfig
from ga_solver.ga.algorithm import GAResult, run_ga
from ga_solver.ga.fitness import Func


@dataclass
class Root:
    """Lưu một nghiệm tìm được gồm tọa độ x, sai số |f(x)| và số thế hệ đã chạy."""
    x: float
    error: float
    generations: int


@dataclass
class SolveResult:
    """Lưu toàn bộ kết quả của quá trình giải phương trình."""
    roots: list[Root] = field(default_factory=list)
    runs: list[GAResult] = field(default_factory=list)
    intervals: list[tuple[float, float]] = field(default_factory=list)
    elapsed_time: float = 0.0

    @property
    def root_values(self) -> list[float]:
        """Trả về danh sách giá trị x của các nghiệm."""
        result: list[float] = []
        for r in self.roots:
            result.append(r.x)
        return result

    @property
    def found(self) -> bool:
        """Trả về True nếu tìm được ít nhất một nghiệm."""
        return len(self.roots) > 0


def _analyze_interval(
    f: Func,
    lo: float,
    hi: float,
    n_points: int,
    root_tolerance: float,
) -> tuple[int, bool]:
    """Đếm số lần đổi dấu trên đoạn [lo, hi] và kiểm tra f có tiệm cận y = 0 trên [lo,hi] không"""
    x = np.linspace(lo, hi, n_points)
    with np.errstate(all="ignore"):
        try:
            y = np.broadcast_to(np.asarray(f(x), dtype=float), x.shape)
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return 0, False

    y_fin = y[np.isfinite(y)]
    if len(y_fin) == 0:
        return 0, False

    n_flips = 0
    has_zero = False
    max_abs = 0.0 #|f| lớn nhất trên đoạn để so sánh với tol
    prev_sign = 0

    for val in y_fin:
        abs_val = abs(float(val))
        if abs_val > max_abs:
            max_abs = abs_val

        if val == 0.0:
            has_zero = True
        else:
            if val > 0.0:
                cur_sign = 1
            else:
                cur_sign = -1

            if prev_sign != 0 and cur_sign != prev_sign:
                n_flips += 1
            prev_sign = cur_sign

    # Không đổi dấu và mọi điểm mẫu đều nhỏ hơn ngưỡng -> vùng phẳng / tiệm cận ngang y = 0
    if n_flips == 0 and max_abs < root_tolerance:
        return 0, True

    score = n_flips
    if has_zero:
        score += 1
    return score, False


def _is_valid_root(
    f: Func,
    x_star: float,
    err: float,
    lo: float,
    hi: float,
    global_lo: float,
    global_hi: float,
    root_tolerance: float,
) -> bool:
    """Kiểm tra ứng viên có phải nghiệm thật (đổi dấu hoặc cực tiểu nội tại), loại điểm giả trên tiệm cận ngang."""
    d = 0.1 * (hi - lo)
    if d > 0.05:
        d = 0.05
    if d < 1e-5:
        d = 1e-5

    xl = max(global_lo, x_star - d) #tránh tràn mảng
    xr = min(global_hi, x_star + d)

    with np.errstate(all="ignore"):
        try:
            yl = float(f(xl))
            yr = float(f(xr))
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return True

    if not np.isfinite(yl) or not np.isfinite(yr):
        return err <= root_tolerance

    # Nghiệm cắt trục hoành (đổi dấu qua x_star)
    if (yl > 0.0 and yr < 0.0) or (yl < 0.0 and yr > 0.0):
        return True

    # Nghiệm kép / tiếp xúc (không đổi dấu nhưng |f| tăng lên ở cả hai phía)
    if xl < x_star < xr:
        if abs(yl) > err and abs(yr) > err and max(abs(yl), abs(yr)) > root_tolerance:
            return True

    # Nghiệm nằm đúng biên ngoài cùng của toàn khoảng tìm kiếm
    if x_star <= global_lo + 1e-9 or x_star >= global_hi - 1e-9:
        if err <= root_tolerance:
            return True

    return False


def _push_interval(
    pq: list[tuple[int, int, float, float]],#-score, seg, lo, hi
    seq: int,
    f: Func,
    lo: float,
    hi: float,
    sc: SolverConfig,
) -> int:
    """Phân tích đoạn [lo, hi] và đưa vào hàng đợi ưu tiên nếu hợp lệ; trả về seq tiếp theo."""
    if hi - lo < sc.min_width:
        return seq

    score, is_flat = _analyze_interval(f, lo, hi, sc.sign_check_points, sc.root_tolerance)
    if is_flat:
        return seq

    # Dùng -score để min-heap lấy đoạn có số lần đổi dấu lớn nhất trước; seq tăng dần để giữ thứ tự FIFO khi hòa
    heapq.heappush(pq, (-score, seq, lo, hi))
    return seq + 1


def find_roots(
    f: Func,
    ga_config: GAConfig | None = None,
    solver_config: SolverConfig | None = None,
) -> SolveResult:
    """Tìm tất cả nghiệm thực của f(x) = 0 trên [lower_bound, upper_bound] bằng GA kết hợp hàng đợi ưu tiên."""
    if ga_config is None:
        ga_config = GAConfig()
    if solver_config is None:
        sc = SolverConfig()
    else:
        sc = solver_config

    start = time.perf_counter()
    global_lo = ga_config.lower_bound
    global_hi = ga_config.upper_bound

    pq: list[tuple[int, int, float, float]] = []
    seq = 0

    edges = np.linspace(global_lo, global_hi, sc.n_subintervals + 1)
    for i in range(sc.n_subintervals):
        lo_i = float(edges[i])
        hi_i = float(edges[i + 1])
        seq = _push_interval(pq, seq, f, lo_i, hi_i, sc)

    roots: list[Root] = []
    runs: list[GAResult] = []
    intervals: list[tuple[float, float]] = []

    while len(pq) > 0 and len(runs) < sc.max_ga_runs:
        neg_score, _, lo, hi = heapq.heappop(pq)
        score = -neg_score

        if score > 0:
            attempts = 1 + sc.max_retries
        else:
            attempts = 1

        root: Root | None = None
        for _ in range(attempts):
            if ga_config.seed is None:
                seed = None
            else:
                seed = ga_config.seed + len(runs)

            sub_cfg = replace(ga_config, lower_bound=lo, upper_bound=hi, seed=seed)
            res = run_ga(f, sub_cfg)
            runs.append(res)
            intervals.append((lo, hi))

            if res.best_error < sc.root_tolerance:
                root = Root(res.best_x, res.best_error, res.n_generations)
                break

        # Nếu đoạn có đổi dấu mà GA vẫn không hội tụ thì chia đôi đoạn để thu hẹp vùng tìm kiếm
        if root is None:
            if score > 0 and hi - lo >= 2.0 * sc.min_width:
                mid = 0.5 * (lo + hi)
                seq = _push_interval(pq, seq, f, lo, mid, sc)
                seq = _push_interval(pq, seq, f, mid, hi, sc)
            continue

        if not _is_valid_root(f, root.x, root.error, lo, hi, global_lo, global_hi, sc.root_tolerance):
            continue

        # Chỉ kiểm tra trùng với các nghiệm nằm ngay sát [lo, hi] để tránh lặp vùng phẳng hoặc trùng pha ở xa
        duplicate = False
        near_lo = lo - 2.0 * sc.exclusion_radius
        near_hi = hi + 2.0 * sc.exclusion_radius
        for idx in range(len(roots)):
            existing = roots[idx]
            a = min(root.x, existing.x)
            b = max(root.x, existing.x)
            is_close = (b - a) < sc.exclusion_radius
            is_near_flat = (near_lo <= existing.x <= near_hi) and is_same_root(f, a, b, sc.root_tolerance)
            if is_close or is_near_flat:
                if root.error < existing.error:
                    roots[idx] = root
                duplicate = True
                break

        if duplicate:
            continue

        roots.append(root)
        seq = _push_interval(pq, seq, f, lo, root.x - sc.exclusion_radius, sc)
        seq = _push_interval(pq, seq, f, root.x + sc.exclusion_radius, hi, sc)

    merged = merge_roots(f, roots, sc.exclusion_radius, sc.root_tolerance)
    elapsed = time.perf_counter() - start
    return SolveResult(roots=merged, runs=runs, intervals=intervals, elapsed_time=elapsed)


def has_sign_change(f: Func, lo: float, hi: float, n_points: int) -> bool:
    """Kiểm tra hàm f có đổi dấu hoặc chạm 0 trên đoạn [lo, hi] hay không."""
    x = np.linspace(lo, hi, n_points)
    with np.errstate(all="ignore"):
        try:
            y = np.broadcast_to(np.asarray(f(x), dtype=float), x.shape)
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return False

    s = np.sign(y[np.isfinite(y)])
    if np.any(s == 0):
        return True
    return bool(np.any(s[1:] != s[:-1]))


def is_same_root(f: Func, a: float, b: float, root_tolerance: float, n_points: int = 20) -> bool:
    """Kiểm tra đoạn [a, b] có phẳng sát 0 (|f(x)| < root_tolerance) để xác định cùng một vùng nghiệm."""
    x = np.linspace(a, b, n_points)
    with np.errstate(all="ignore"):
        try:
            y = np.abs(np.broadcast_to(np.asarray(f(x), dtype=float), x.shape))
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return False
    return bool(np.all(np.isfinite(y)) and np.all(y < root_tolerance))


def merge_roots(f: Func, roots: list[Root], min_gap: float, root_tolerance: float) -> list[Root]:
    """Sắp xếp nghiệm theo x tăng dần, gộp các nghiệm trùng hoặc cùng vùng phẳng và giữ sai số nhỏ nhất."""
    def _root_x(r: Root) -> float:
        return r.x

    groups: list[list[Root]] = []
    for r in sorted(roots, key=_root_x):
        if len(groups) > 0:
            last = groups[-1][-1]
            same_group = (r.x - last.x < min_gap) or is_same_root(f, last.x, r.x, root_tolerance)
            if same_group:
                groups[-1].append(r)
                continue
        groups.append([r])

    merged: list[Root] = []
    for g in groups:
        best = g[0]
        for r in g[1:]:
            if r.error < best.error:
                best = r
        merged.append(best)
    return merged
