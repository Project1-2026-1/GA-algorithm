"""Chuyển chuỗi người dùng nhập thành hàm f(x) (nhận số hoặc mảng numpy).

Cách dùng:
    from ga_solver.parser.expression import parse_function
    f = parse_function("2x^2 + sin(x)")
    f(3)                        # -> 18.141120008059868 (float)
    f(np.linspace(-1, 1, 5))    # -> mảng numpy cùng kích thước (vectorized)

Quy ước:
  * x là số -> trả về float; x là mảng numpy -> trả về mảng float cùng shape (dùng được với GA/solver).
  * Nếu biểu thức không xác định tại x (chia 0, ln(-1), sqrt(-4), tràn số, kết quả phức)
    thì giá trị đó là nan (kiểm tra bằng math.isnan / np.isnan), không ném lỗi. inf cũng được đổi thành nan.
  * Chuỗi nhập sai (cú pháp, tên lạ, ký tự lạ) thì parse_function ném ValueError với thông báo tiếng Việt.
  * Nếu chuỗi có dấu '=' thì hiểu là phương trình và f(x) = VT - VP.
  * Tự phân tích cú pháp bằng đệ quy xuống (Recursive Descent) dựng cây biểu thức và tự đánh giá,
    hoàn toàn không dùng eval, compile hay ast của Python.

Cú pháp hỗ trợ:
  * Toán tử: + - * / % ^ (hoặc **), ngoặc ( ), dấu trừ đơn ngôi, ^ kết hợp phải (2^3^2 = 2^9)
  * Nhân ngầm: 2x, 3x^2, 2sin(x), x(x+1), (x+1)(x-1), 2pi, xsin(x)
  * Hàm: sin cos tan asin acos atan sinh cosh tanh exp ln log log10 log2 sqrt abs  (log = ln)
  * Logarit cơ số bất kỳ: log(x, 3), log(x, 0.5) hoặc viết gọn logN(x) với N nguyên dương: log3(x), log5(x+1)
  * Hằng số: pi, e. Biến: x. Không phân biệt hoa/thường.
  * Số: 3, 2.5, 2,5 (dấu phẩy thập phân), .5, 1e-3, 2E5
    Dấu phẩy nằm GIỮA HAI CHỮ SỐ là dấu thập phân (2,5 = 2.5), còn lại là dấu ngăn tham số:
    log(x, 3) là log cơ số 3, nhưng log(2,5) = ln(2.5). Muốn log 2 cơ số 5 thì viết log(2, 5).
"""
from dataclasses import dataclass
import math
import re
from typing import Callable

import numpy as np

__all__ = ["parse_function"]

MAX_LEN = 1000
MAX_DEPTH = 100


def _log(x, base=None):
    """log(x) = ln x; log(x, b) = log cơ số b của x."""
    if base is None:
        return np.log(x)
    return np.log(x) / np.log(base)


FUNCS: dict[str, Callable] = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "log": _log, "ln": np.log,
    "log10": np.log10, "log2": np.log2,
    "sqrt": np.sqrt, "abs": np.abs,
}
CONSTS = {"pi": math.pi, "e": math.e}
TWO_ARG_FUNCS = {"log"}                                        # các hàm nhận 1 hoặc 2 tham số
_LOG_N = re.compile(r"log([0-9]+)")                            # log3, log5, ... (log2, log10 đã có sẵn)
_NAMES = sorted([*FUNCS, *CONSTS, "x"], key=len, reverse=True)   # khớp tên dài trước (log10 trước log)

_TOKEN = re.compile(
    r"(?P<num>(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:e[+-]?[0-9]+)?)"
    r"|(?P<word>[a-z]+[0-9]*)"
    r"|(?P<op>\*\*|[-+*/%^(),])"
)


# ------------------------------------------------------------------ Cây biểu thức tự định nghĩa

@dataclass(frozen=True, slots=True)
class Num:
    value: float


@dataclass(frozen=True, slots=True)
class Var:
    pass


@dataclass(frozen=True, slots=True)
class Unary:
    op: str
    operand: "Node"


@dataclass(frozen=True, slots=True)
class BinOp:
    op: str
    left: "Node"
    right: "Node"


@dataclass(frozen=True, slots=True)
class Call:
    func: Callable
    args: tuple["Node", ...]


Node = Num | Var | Unary | BinOp | Call


# ------------------------------------------------------------------ Tách token & chèn nhân ngầm

def _split_word(w: str):
    """Tách 'xsin' -> [x, sin], 'x2' -> [x, 2], 'log10' -> [log10]. Trả về None nếu có phần không nhận ra."""
    if not w:
        return []
    if w.isdigit():
        return [("num", w)]
    m = _LOG_N.match(w)
    if m and m.group() not in FUNCS:                           # log3(x) -> hàm log cơ số 3
        rest = _split_word(w[m.end():])
        if rest is not None:
            return [("func", m.group())] + rest
    for name in _NAMES:
        if w.startswith(name):
            rest = _split_word(w[len(name):])
            if rest is not None:
                return [("func" if name in FUNCS else "name", name)] + rest
    return None


def _tokenize(s: str) -> list[tuple[str, str]]:
    tokens, pos = [], 0
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = _TOKEN.match(s, pos)
        if not m:
            raise ValueError(f"Ký tự không hợp lệ: '{s[pos]}'")
        pos = m.end()
        if m.lastgroup == "word":
            parts = _split_word(m.group())
            if parts is None:
                raise ValueError(f"Tên không hợp lệ: '{m.group()}' "
                                 f"(chỉ dùng x, pi, e và các hàm: {', '.join(sorted(FUNCS))})")
            tokens += parts
        else:
            val = "^" if m.group() == "**" else m.group()
            tokens.append((m.lastgroup, val))
    return tokens


def _insert_implicit_mul(tokens: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Chèn toán tử '*' cho phép nhân ngầm (2x, 2sin(x), (x+1)(x-1)...) và kiểm tra ngoặc sau hàm."""
    if not tokens:
        raise ValueError("Biểu thức trống")
    out, prev = [], None
    for i, (kind, val) in enumerate(tokens):
        if kind == "func" and not (i + 1 < len(tokens) and tokens[i + 1] == ("op", "(")):
            raise ValueError(f"Hàm '{val}' phải có ngoặc, ví dụ {val}(x)")
        starts_value = kind in ("num", "name", "func") or val == "("
        ends_value = prev is not None and (prev[0] in ("num", "name") or prev[1] == ")")
        if ends_value and starts_value:
            out.append(("op", "*"))
        out.append((kind, val))
        prev = (kind, val)
    return out


def _resolve_func(name: str) -> Callable:
    """Ánh xạ tên hàm (kể cả logN) sang hàm tính toán tương ứng."""
    if name in FUNCS:
        return FUNCS[name]
    m = _LOG_N.fullmatch(name)
    if m:
        base = float(m.group(1))
        return lambda x, b=base: _log(x, b)
    raise ValueError(f"Hàm không được hỗ trợ: '{name}'")


# ------------------------------------------------------------------ Phân tích cú pháp đệ quy xuống

class _Parser:
    """Phân tích danh sách token thành cây biểu thức theo đúng thứ tự ưu tiên toán học:
        expr    := term (('+' | '-') term)*
        term    := unary (('*' | '/' | '%') unary)*
        unary   := ('+' | '-') unary | power
        power   := primary ('^' unary)?          (kết hợp phải: 2^3^2 = 2^(3^2))
        primary := num | x | pi | e | '(' expr ')' | func '(' expr (',' expr)* ')'
    """

    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0
        self.depth = 0

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> Node:
        node = self._expr()
        extra = self._peek()
        if extra is not None:
            if extra == ("op", ","):
                raise ValueError("Dấu ',' chỉ dùng trong log(x, cơ_số) hoặc số thập phân như 2,5")
            raise ValueError("Sai cú pháp biểu thức (kiểm tra ngoặc và toán tử)")
        return node

    def _expr(self) -> Node:
        node = self._term()
        while (tok := self._peek()) is not None and tok[0] == "op" and tok[1] in ("+", "-"):
            op = self._consume()[1]
            node = BinOp(op, node, self._term())
        return node

    def _term(self) -> Node:
        node = self._unary()
        while (tok := self._peek()) is not None and tok[0] == "op" and tok[1] in ("*", "/", "%"):
            op = self._consume()[1]
            node = BinOp(op, node, self._unary())
        return node

    def _unary(self) -> Node:
        neg = False
        while (tok := self._peek()) is not None and tok[0] == "op" and tok[1] in ("+", "-"):
            if self._consume()[1] == "-":
                neg = not neg
        node = self._power()
        return Unary("-", node) if neg else node

    def _power(self) -> Node:
        base = self._primary()
        if self._peek() == ("op", "^"):
            self._consume()
            return BinOp("^", base, self._unary())
        return base

    def _primary(self) -> Node:
        tok = self._peek()
        if tok is None:
            raise ValueError("Sai cú pháp biểu thức (kiểm tra ngoặc và toán tử)")
        kind, val = tok

        if kind == "num":
            self._consume()
            return Num(float(val))

        if kind == "name":
            self._consume()
            return Var() if val == "x" else Num(CONSTS[val])

        if kind == "func":
            return self._call()

        if (kind, val) == ("op", "("):
            self._consume()
            self.depth += 1
            if self.depth > MAX_DEPTH:
                raise ValueError("Biểu thức lồng ngoặc quá sâu")
            if self._peek() == ("op", ")"):
                raise ValueError("Biểu thức trống trong cặp ngoặc '()'")
            node = self._expr()
            if self._peek() != ("op", ")"):
                raise ValueError("Thiếu dấu đóng ngoặc ')'")
            self._consume()
            self.depth -= 1
            return node

        if (kind, val) == ("op", ","):
            raise ValueError("Thiếu tham số quanh dấu ',' (ví dụ đúng: log(x, 3))")
        raise ValueError("Sai cú pháp biểu thức (kiểm tra ngoặc và toán tử)")

    def _call(self) -> Node:
        name = self._consume()[1]
        if self._peek() != ("op", "("):
            raise ValueError(f"Hàm '{name}' phải có ngoặc, ví dụ {name}(x)")
        self._consume()
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise ValueError("Biểu thức lồng ngoặc quá sâu")

        args: list[Node] = []
        if self._peek() != ("op", ")"):
            args.append(self._expr())
            while self._peek() == ("op", ","):
                self._consume()
                if self._peek() in (None, ("op", ")"), ("op", ",")):
                    raise ValueError("Thiếu tham số quanh dấu ',' (ví dụ đúng: log(x, 3))")
                args.append(self._expr())

        if self._peek() != ("op", ")"):
            raise ValueError("Thiếu dấu đóng ngoặc ')'")
        self._consume()
        self.depth -= 1

        max_args = 2 if name in TWO_ARG_FUNCS else 1
        if not 1 <= len(args) <= max_args:
            hint = "log(x) hoặc log(x, cơ_số)" if max_args == 2 else f"{name}(x)"
            raise ValueError(f"Hàm '{name}' nhận sai số tham số, viết dạng {hint}")

        return Call(_resolve_func(name), tuple(args))


def _parse_side(side: str) -> Node:
    tokens = _insert_implicit_mul(_tokenize(side))
    try:
        return _Parser(tokens).parse()
    except RecursionError:
        raise ValueError("Biểu thức lồng quá sâu")


# ------------------------------------------------------------------ Tự tính giá trị cây biểu thức

def _eval_node(node: Node, x):
    """Duyệt cây biểu thức và thay trực tiếp x (số hoặc mảng numpy) vào tính toán."""
    if isinstance(node, Num):
        return node.value
    if isinstance(node, Var):
        return x
    if isinstance(node, Unary):
        val = _eval_node(node.operand, x)
        return -val if node.op == "-" else val
    if isinstance(node, BinOp):
        a = _eval_node(node.left, x)
        b = _eval_node(node.right, x)
        op = node.op
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            return a / b
        if op == "%":
            return a % b
        if op == "^":
            return a ** b
    if isinstance(node, Call):
        return node.func(*(_eval_node(arg, x) for arg in node.args))
    raise ValueError("Nút biểu thức không hợp lệ")


def parse_function(text: str):
    """Chuỗi -> hàm f(x) trả về float (nan nếu không xác định tại x). Ném ValueError nếu chuỗi sai."""
    if not isinstance(text, str):
        raise ValueError("Đầu vào phải là chuỗi")
    if len(text) > MAX_LEN:
        raise ValueError(f"Biểu thức quá dài (tối đa {MAX_LEN} ký tự)")
    s = text.lower().replace("×", "*").replace("÷", "/").replace("−", "-")
    s = re.sub(r"(?<=[0-9]),(?=[0-9])", ".", s)          # 2,5 -> 2.5; còn lại "," là dấu ngăn tham số
    if s.count("=") > 1:
        raise ValueError("Chỉ được có tối đa một dấu '='")
    if "=" in s:
        left, right = s.split("=")
        tree: Node = BinOp("-", _parse_side(left), _parse_side(right))
    else:
        tree = _parse_side(s)

    def f(x):
        try:
            arr = np.asarray(x, dtype=float)
        except (TypeError, ValueError):
            return math.nan
        scalar = arr.ndim == 0
        try:
            with np.errstate(all="ignore"):               # chia 0, log(-1)... -> nan/inf, không ném lỗi
                v = _eval_node(tree, arr[()] if scalar else arr)
            if np.iscomplexobj(v):
                raise ValueError
            out = np.broadcast_to(np.asarray(v, dtype=float), arr.shape).copy()
        except (ValueError, ZeroDivisionError, OverflowError, TypeError, RecursionError):
            out = np.full(arr.shape, np.nan)
        out[~np.isfinite(out)] = np.nan                   # inf cũng coi là không xác định
        return float(out) if scalar else out

    return f


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print('Dùng: python -m ga_solver.parser.expression "<biểu thức>" <x>')
    else:
        print(parse_function(sys.argv[1])(float(sys.argv[2])))
