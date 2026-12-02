"""Pruebas del núcleo: casos mínimos de la guía. Ejecutar: python pruebas.py"""
import numpy as np
import nucleo as n


def caso(nombre, expr, a, c=0.0):
    f = n.compilar(expr)
    an = n.analizar(f, a)
    print(f"\n# {nombre}   (a = {a})")
    print("  izq:", an.izq.texto(), "|", [n.fmt(v) for v in n.pendientes(f, a, -1)])
    print("  der:", an.der.texto(), "|", [n.fmt(v) for v in n.pendientes(f, a, 1)])
    print("  semáforo:", an.color, "-", an.mensaje)
    return f, an


# x², a = 1: pendientes -> 2 en ambos modos, tangente y = 2x - 1
f, an = caso("x^2", "x^2", 1.0)
assert an.color == "verde" and abs(an.tangente - 2) < 1e-3
s = n.secante(f, 1.0, 0.37)
assert s.coinciden and abs(s.m_x - 2.37) < 1e-9
assert abs((2 * 1 - 1) - f(1.0)) < 1e-12   # la tangente y = 2x - 1 pasa por (1, 1)

# |x|, a = 0: laterales -1 y 1, sin derivada
f, an = caso("|x|", "abs(x)", 0.0)
assert an.color == "rojo" and an.izq.valor == -1 and an.der.valor == 1 and an.tangente is None

# 1/x: AV x = 0 y AH y = 0
f = n.compilar("1/x")
av = n.asintota_vertical(f, 0.0)
assert av["tipo"] == "asv" and av["izq"].signo == -1 and av["der"].signo == 1
assert n.asintota_horizontal(f, 1)["tipo"] == "fin" and n.asintota_horizontal(f, -1)["tipo"] == "fin"
print("\n# 1/x ->", av["texto"], "| AH+:", n.asintota_horizontal(f, 1)["texto"])

# (x²-1)/(x-1): hueco en x = 1, límite 2
f = n.compilar("(x^2-1)/(x-1)")
av = n.asintota_vertical(f, 1.0)
assert av["tipo"] == "hueco" and abs(av["limite"] - 2) < 1e-3
print("# hueco ->", av["texto"])

# √x, a = 0: solo lado derecho, pendientes sin cota
f, an = caso("sqrt(x)", "sqrt(x)", 0.0)
assert an.izq.tipo == "nodom" and an.der.tipo == "inf" and an.tangente is None

# expresiones inválidas y sintaxis
for mala in ["x^2+", "", "hola(x)", "2**", "sinx"]:
    try:
        n.compilar(mala)
        raise SystemExit(f"debió fallar: {mala!r}")
    except n.ErrorExpresion as e:
        print(f"# inválida {mala!r}: {e}")
assert abs(n.compilar("2x+3(x+1)")(2.0) - 13) < 1e-12 and abs(n.compilar("-x^2")(3.0) + 9) < 1e-12

# h = 0 y punto fuera del dominio
assert not n.secante(n.compilar("x^2"), 1.0, 0.0).ok
assert not n.secante(n.compilar("sqrt(x)"), 0.0, -1.0).ok

# Multimedia: derivada analítica vs numérica
for nom, s_txt, v_txt in n.MODELOS:
    s, v = n.compilar(s_txt, "t"), n.compilar(v_txt, "t")
    for t in (0.5, 2.0, 3.0, 5.5):
        assert abs(v(t) - n.velocidad_numerica(s, t)) < 1e-5, (nom, t)
print("\n¡Todas las pruebas pasaron!")
