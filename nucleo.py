"""Núcleo matemático del Explorador interactivo de funciones.

Contiene: lector seguro de expresiones, secantes, límites laterales,
asíntotas, casos de prueba y utilidades de graficación (matplotlib).
No depende de Streamlit, por lo que se puede probar con `python pruebas.py`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from matplotlib.figure import Figure

HS = [0.1, 0.01, 1e-3, 1e-4, 1e-5, 1e-6]          # incrementos de las tablas
VERDE, VERDE_CLARO, AMBAR = "#0b5d45", "#10b981", "#f59e0b"
ROJO, MORADO, AZUL = "#dc2626", "#7c3aed", "#2563eb"


# ----------------------------------------------------------------- formato
def fmt(v) -> str:
    """Número legible: +∞, −∞, indefinido o 6 cifras significativas."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "indefinido"
    if v == np.inf:
        return "+∞"
    if v == -np.inf:
        return "−∞"
    return f"{float(v):.6g}"


# ------------------------------------------------- lector de expresiones
class ErrorExpresion(ValueError):
    """La expresión escrita por el usuario no es válida."""


_FUNCIONES = {"sqrt": "np.sqrt", "abs": "np.abs", "exp": "np.exp", "ln": "np.log",
              "sin": "np.sin", "cos": "np.cos", "tan": "np.tan"}
_CONSTANTES = {"pi": "np.pi", "e": "np.e"}
SINTAXIS = ("x^2, sqrt(x), abs(x), exp(x), ln(x), sin(x), cos(x), tan(x), "
            "pi, e; se admite la multiplicación implícita (2x).")


def compilar(texto: str, var: str = "x"):
    """Convierte un texto en una función f(var) vectorizada.

    Solo se aceptan números, la variable, + - * / ^ ( ), las funciones de
    SINTAXIS y las constantes pi y e. Nada más llega a `eval`.
    """
    s = re.sub(r"\s+", "", texto.strip().lower().replace(",", "."))
    if not s:
        raise ErrorExpresion("La expresión está vacía.")
    patron = re.compile(r"\d+\.?\d*|\.\d+|sqrt|abs|exp|ln|sin|cos|tan|pi|e|"
                        + re.escape(var) + r"|\*\*|[-+*/^()]")
    tokens = patron.findall(s)
    if "".join(tokens).replace("**", "^") != s.replace("**", "^"):
        raise ErrorExpresion("Símbolo no admitido o mal escrito.")

    def termina(t):    # un token que puede ser el final de un factor
        return bool(re.match(r"[\d.)]", t)) or t in _CONSTANTES or t == var

    def empieza(t):    # un token que puede iniciar un factor
        return bool(re.match(r"[\d.]", t)) or t in _CONSTANTES or t == var \
            or t == "(" or t in _FUNCIONES

    codigo, previo = [], None
    for t in tokens:
        t = "**" if t == "^" else t
        if previo is not None and termina(previo) and empieza(t):
            codigo.append("*")                      # 2x -> 2*x
        codigo.append("_v" if t == var else _CONSTANTES.get(t) or _FUNCIONES.get(t, t))
        previo = t
    try:
        fn = eval("lambda _v: " + "".join(codigo), {"np": np, "__builtins__": {}})
        with np.errstate(all="ignore"):
            fn(np.float64(1.1))
    except Exception as exc:                        # sintaxis o tipos
        raise ErrorExpresion("Expresión inválida (revisa paréntesis y operadores).") from exc

    def f(x):
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            r = np.broadcast_to(np.asarray(fn(x), dtype=float), x.shape).copy()
        return float(r) if r.ndim == 0 else r
    return f


def evaluar(texto: str) -> float:
    """Evalúa una constante escrita como texto (por ejemplo 'pi/2')."""
    try:
        return float(compilar(texto, "q")(0.0))
    except ErrorExpresion:
        return float("nan")


# ------------------------------------------------------- límites laterales
@dataclass
class Lado:
    tipo: str                 # 'fin' | 'inf' | 'nodom' | 'osc'
    valor: float = float("nan")
    signo: int = 0

    def texto(self) -> str:
        if self.tipo == "fin":
            return fmt(round(self.valor, 4))
        if self.tipo == "inf":
            return "+∞" if self.signo > 0 else "−∞"
        if self.tipo == "nodom":
            return "sin datos (fuera del dominio)"
        return "no converge"


def clasificar_lado(vals) -> Lado:
    """Decide hacia dónde tienden 6 valores calculados con h cada vez menor."""
    v = [float(x) for x in vals]
    if sum(np.isfinite(v)) < 4 or not (np.isfinite(v[5]) and np.isfinite(v[4])):
        return Lado("nodom")
    ult, pen = v[5], v[4]
    if abs(ult) > 1e4 and abs(ult) > 3 * abs(v[3]):
        return Lado("inf", signo=int(np.sign(ult)))
    d = np.sign(ult - pen)
    monotono = all(np.sign(b - a) == d for a, b in zip(v[:-1], v[1:]))
    if monotono and abs(ult - pen) > 1 and abs(ult) > 5 \
            and abs(ult - pen) >= 0.5 * abs(v[3] - v[2]):
        return Lado("inf", signo=int(np.sign(ult)))
    if abs(ult - pen) < 1e-3 * (1 + abs(ult)):
        return Lado("fin", valor=ult)
    return Lado("osc")


def pendientes(f, a: float, signo: int):
    """Pendientes (f(a+h)-f(a))/h con h = signo*k, para k en HS."""
    fa = f(a)
    return [(f(a + signo * k) - fa) / (signo * k) for k in HS]


# ---------------------------------------------------------------- secante
@dataclass
class Secante:
    ok: bool
    mensajes: list
    a: float
    h: float
    x: float
    fa: float
    fx: float
    m_x: float       # modo 1: (f(x)-f(a))/(x-a)
    m_h: float       # modo 2: (f(a+h)-f(a))/h

    @property
    def coinciden(self) -> bool:
        return self.ok and abs(self.m_x - self.m_h) <= 1e-9 * (1 + abs(self.m_x))


def secante(f, a: float, h: float) -> Secante:
    x, fa = a + h, f(a)
    fx = f(x) if np.isfinite(x) else float("nan")
    msg = []
    if not np.isfinite(fa):
        msg.append(f"A no está en el dominio: f({fmt(a)}) no está definida "
                   "(posible hueco o asíntota). Elige otro a.")
    if h == 0:
        msg.append("h = 0 (x = a): no se puede calcular la secante (0/0).")
    elif not np.isfinite(fx):
        msg.append(f"B está fuera del dominio: f({fmt(x)}) no está definida.")
    if 0 < abs(h) < 1e-6:
        msg.append("|h| < 10⁻⁶: riesgo de error de redondeo por cancelación.")
    ok = bool(np.isfinite(fa) and np.isfinite(fx) and h != 0)
    mx = (fx - fa) / (x - a) if ok and x != a else float("nan")
    mh = (f(a + h) - fa) / h if ok else float("nan")
    return Secante(ok, msg, a, h, x, fa, fx, mx, mh)


@dataclass
class Analisis:
    izq: Lado
    der: Lado
    color: str                 # 'verde' | 'amarillo' | 'rojo'
    mensaje: str
    tangente: float | None     # pendiente estimada, o None


def analizar(f, a: float) -> Analisis:
    fa = f(a)
    izq, der = clasificar_lado(pendientes(f, a, -1)), clasificar_lado(pendientes(f, a, 1))
    if not np.isfinite(fa):
        return Analisis(izq, der, "amarillo", "A fuera del dominio", None)
    if izq.tipo == "fin" and der.tipo == "fin":
        if abs(izq.valor - der.valor) < 1e-2 * (1 + abs(izq.valor)):
            m = (izq.valor + der.valor) / 2
            return Analisis(izq, der, "verde", f"ambos lados tienden a {fmt(round(m, 4))}", m)
        return Analisis(izq, der, "rojo", f"los límites laterales discrepan "
                        f"({izq.texto()} ≠ {der.texto()}): no hay derivada", None)
    partes = ""
    if "nodom" in (izq.tipo, der.tipo):
        lado = "derecho" if izq.tipo == "nodom" else "izquierdo"
        partes = f"solo hay un lado del dominio ({lado}); "
    partes += ("pendientes sin cota, no hay derivada finita"
               if "inf" in (izq.tipo, der.tipo) else "evidencia insuficiente")
    return Analisis(izq, der, "amarillo", partes, None)


# ---------------------------------------------------------------- asíntotas
def asintota_vertical(f, c: float) -> dict:
    fc = f(c)
    izq = clasificar_lado([f(c - k) for k in HS])
    der = clasificar_lado([f(c + k) for k in HS])
    d = {"tipo": "ninguna", "limite": None, "izq": izq, "der": der}
    if "inf" in (izq.tipo, der.tipo):
        d["tipo"] = "asv"
        d["texto"] = f"posible asíntota vertical x = {fmt(c)} (izq: {izq.texto()}, der: {der.texto()})"
    elif izq.tipo == "fin" and der.tipo == "fin" \
            and abs(izq.valor - der.valor) < 1e-3 * (1 + abs(izq.valor)):
        lim = (izq.valor + der.valor) / 2
        if not np.isfinite(fc):
            d.update(tipo="hueco", limite=lim,
                     texto=f"hueco en x = {fmt(c)} con límite ≈ {fmt(round(lim, 4))} (no es asíntota)")
        else:
            d["texto"] = f"sin asíntota vertical en x = {fmt(c)} (función continua ahí)"
    else:
        d["texto"] = f"sin asíntota vertical evidente en x = {fmt(c)} ({izq.texto()} / {der.texto()})"
    return d


def asintota_horizontal(f, sg: int) -> dict:
    xs = np.array([10, 1e2, 1e3, 1e4, 1e5, 1e6]) * sg
    vals = np.asarray(f(xs), dtype=float)
    d = {"tipo": "ninguna", "L": None, "xs": xs, "vals": vals}
    if abs(vals[5]) == np.inf and not np.isnan(vals).any():
        d.update(tipo="inf", texto=f"sin asíntota horizontal ({'+∞' if vals[5] > 0 else '−∞'})")
    elif np.isfinite(vals).sum() < 5:
        d.update(tipo="nodom", texto="fuera del dominio")
    else:
        ult, pen = vals[5], vals[4]
        crece = all(np.sign(b - a) == np.sign(ult - pen) for a, b in zip(vals[:-1], vals[1:]))
        if abs(ult - pen) < 1e-3 * (1 + abs(ult)) and abs(ult) < 1e4:
            d.update(tipo="fin", L=float(ult), texto=f"y = {fmt(round(float(ult), 4))}")
        elif abs(ult) > 1e4 or abs(ult) > 2 * abs(vals[3]) + 1 \
                or (crece and abs(ult - pen) > 1 and abs(ult) > 5):
            d.update(tipo="inf", texto=f"sin asíntota horizontal ({'+∞' if ult > 0 else '−∞'})")
        else:
            d["texto"] = "sin límite evidente"
    return d


# ------------------------------------------------------- casos de prueba
PRESETS = {
    "x², a = 1": dict(f="x^2", a=1, w=(-3, 3, -1, 6), h=1, c=0,
        an="f′(x) = 2x ⇒ f′(1) = 2; tangente y = 2x − 1. Por límite: lím (2h + h²)/h = 2."),
    "|x|, a = 0": dict(f="abs(x)", a=0, w=(-3, 3, -1, 3), h=0.5, c=0,
        an="lím h→0⁻ |h|/h = −1 y lím h→0⁺ |h|/h = 1. Los laterales difieren: f′(0) no existe."),
    "1/x": dict(f="1/x", a=1, w=(-5, 5, -5, 5), h=0.5, c=0,
        an="lím x→0⁺ 1/x = +∞, lím x→0⁻ 1/x = −∞ (AV x = 0); lím x→±∞ 1/x = 0 (AH y = 0). f′(1) = −1."),
    "(x²−1)/(x−1)": dict(f="(x^2-1)/(x-1)", a=2, w=(-3, 4, -2, 6), h=0.5, c=1,
        an="Para x ≠ 1, f(x) = x + 1, luego lím x→1 f(x) = 2. Hueco en (1, 2), no asíntota. f′(2) = 1."),
    "√x, a = 0": dict(f="sqrt(x)", a=0, w=(-1, 4, -1, 3), h=0.5, c=0,
        an="Solo existe el lado derecho: lím h→0⁺ √h/h = lím 1/√h = +∞. No hay derivada bilateral finita."),
}


def slider_a_h(s: float) -> float:
    """Control no lineal: mucha resolución cerca de h = 0."""
    return float(np.sign(s) * (abs(s) / 1000) ** 3 * 2)


def h_a_slider(h: float) -> int:
    return int(np.clip(np.sign(h) * np.cbrt(abs(h) / 2) * 1000, -1000, 1000))


# ------------------------------------------------------------- graficación
def _curva(f, xmin, xmax, ymin, ymax, n=2500):
    xs = np.linspace(xmin, xmax, n)
    ys = np.asarray(f(xs), dtype=float)
    ys[~np.isfinite(ys) | (np.abs(ys) > 1e9)] = np.nan
    salto = np.where(np.abs(np.diff(ys)) > 1.2 * (ymax - ymin))[0] + 1   # no unir ramas
    return np.insert(xs, salto, np.nan), np.insert(ys, salto, np.nan)


def grafica(f, ventana, *, puntos=(), rectas=(), verticales=(), horizontales=(),
            huecos=(), xlabel="x", ylabel="f(x)") -> Figure:
    """puntos: (x, y, color, etiqueta) · rectas: (m, x0, y0, color, estilo, etiqueta)
    verticales/horizontales: (valor, color, etiqueta) · huecos: (x, y)."""
    xmin, xmax, ymin, ymax = ventana
    fig = Figure(figsize=(7, 4.2), layout="constrained")
    ax = fig.subplots()
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.grid(color="#e3eee9")
    ax.axhline(0, color="#0f2a22", lw=1)
    ax.axvline(0, color="#0f2a22", lw=1)
    for v, col, et in verticales:
        ax.axvline(v, color=col, ls="--", lw=1.5, label=et)
    for v, col, et in horizontales:
        ax.axhline(v, color=col, ls="--", lw=1.5, label=et)
    x, y = _curva(f, xmin, xmax, ymin, ymax)
    ax.plot(x, y, color=VERDE, lw=2.5, label=ylabel)
    xx = np.array([xmin, xmax])
    for m, x0, y0, col, estilo, et in rectas:
        ax.plot(xx, y0 + m * (xx - x0), color=col, ls=estilo, lw=2, label=et)
    for hx, hy in huecos:
        ax.plot(hx, hy, "o", mfc="white", mec=VERDE, ms=9, mew=2, label="hueco")
    for px, py, col, et in puntos:
        if np.isfinite(py):
            ax.plot(px, py, "o", color=col, ms=8)
            ax.annotate(et, (px, py), textcoords="offset points", xytext=(7, 7),
                        color=col, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    h, l = ax.get_legend_handles_labels()
    if h:
        ax.legend(h, l, loc="best", fontsize=8)
    return fig


# --------------------------------------------------------- módulo multimedia
MODELOS = [
    ("Uniforme (velocidad constante)", "1.5*t", "1.5"),
    ("Aceleración constante", "0.25*t^2", "0.5*t"),
    ("Suavizado ease in-out", "10*(3*(t/6)^2-2*(t/6)^3)", "10*(6*(t/6)-6*(t/6)^2)/6"),
    ("Oscilante (ida y vuelta)", "5+4*sin(t)", "4*cos(t)"),
]


def velocidad_numerica(s, t: float, e: float = 1e-5) -> float:
    return float((s(t + e) - s(t - e)) / (2 * e))


def escena(s, t: float) -> Figure:
    fig = Figure(figsize=(7, 1.6), layout="constrained")
    ax = fig.subplots()
    pos = float(np.clip(s(t), 0, 10))
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-1, 1)
    ax.axhline(-0.4, color=VERDE, lw=3)
    ax.set_yticks([])
    ax.set_xticks(range(11))
    ax.set_xticklabels([f"{i} m" for i in range(11)], fontsize=8)
    ax.plot(pos, 0, "o", ms=26, color=VERDE_CLARO, mec="white", mew=2)
    ax.text(pos, 0.55, f"s = {fmt(round(float(s(t)), 3))} m", ha="center", fontweight="bold")
    return fig
