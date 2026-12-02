"""Explorador interactivo de funciones (interfaz web con Streamlit).

Ejecutar:  streamlit run explorador.py
"""
import time

import numpy as np
import pandas as pd
import streamlit as st

import nucleo as n

st.set_page_config(page_title="Explorador interactivo de funciones", page_icon="📐", layout="wide")

ETIQUETA = {"num": "🟧 Estimación numérica", "ana": "🟩 Resultado analítico (demostrado)"}
SEMAFORO = {"verde": "🟢", "amarillo": "🟡", "rojo": "🔴"}

# --------------------------------------------------------------- estado
for k, v in dict(fx="x^2", a="1", xmin=-3.0, xmax=3.0, ymin=-1.0, ymax=6.0,
                 c="0", sl=500, bx_txt="", caso="Libre", caso_activo="x², a = 1").items():
    st.session_state.setdefault(k, v)


def cargar_caso():
    nombre = st.session_state.caso
    if nombre == "Libre":
        st.session_state.caso_activo = None
        return
    p = n.PRESETS[nombre]
    st.session_state.update(fx=p["f"], a=str(p["a"]), c=str(p["c"]), bx_txt="",
                            sl=n.h_a_slider(p["h"]), caso_activo=nombre,
                            **dict(zip(("xmin", "xmax", "ymin", "ymax"), map(float, p["w"]))))


def tabla(titulo, filas, cols):
    st.markdown(f"**{titulo}**")
    st.dataframe(pd.DataFrame(filas, columns=cols), hide_index=True, use_container_width=True)


# ------------------------------------------------------------ módulo 1
def modulo1():
    st.header("🧮 Módulo 1 · Calculadora interactiva")
    st.caption("Escribe f(x), elige el punto fijo A (x = a) y mueve el punto B. "
               "Sintaxis: " + n.SINTAXIS)

    c1, c2 = st.columns([3, 1])
    c1.text_input("f(x)", key="fx")
    c2.text_input("a (punto fijo A)", key="a")
    v = st.columns(4)
    v[0].number_input("x mín", key="xmin")
    v[1].number_input("x máx", key="xmax")
    v[2].number_input("y mín", key="ymin")
    v[3].number_input("y máx", key="ymax")
    st.selectbox("Casos de prueba de la guía", ["Libre"] + list(n.PRESETS), key="caso",
                 on_change=cargar_caso)

    try:
        f = n.compilar(st.session_state.fx)
    except n.ErrorExpresion as e:
        st.error(f"⚠ {e} Sintaxis admitida: {n.SINTAXIS}")
        return
    a, c = n.evaluar(st.session_state.a), n.evaluar(st.session_state.c)
    w = (st.session_state.xmin, st.session_state.xmax, st.session_state.ymin, st.session_state.ymax)
    if not np.isfinite([a, c]).all() or w[0] >= w[1] or w[2] >= w[3]:
        st.error("⚠ Revisa a, c y la ventana (el mínimo debe ser menor que el máximo).")
        return

    col_g, col_r = st.columns([3, 2])
    with col_g:
        modo = st.radio("Modo de aproximación", ["Modo 1 · mediante x", "Modo 2 · mediante h"],
                        horizontal=True)
        st.slider("Mover B (h = x − a)", -1000, 1000, key="sl", label_visibility="collapsed")
        h = n.slider_a_h(st.session_state.sl)
        en_x = modo.startswith("Modo 1")
        txt = st.text_input("…o escribe " + ("x" if en_x else "h") + " (opcional)", key="bx_txt")
        if txt.strip() and np.isfinite(n.evaluar(txt)):
            h = n.evaluar(txt) - a if en_x else n.evaluar(txt)

        sec = n.secante(f, a, h)
        an = n.analizar(f, a)
        av = n.asintota_vertical(f, c)
        ah = [n.asintota_horizontal(f, 1), n.asintota_horizontal(f, -1)]

        rectas, puntos = [], [(a, sec.fa, n.VERDE, "A")]
        if sec.ok:
            rectas.append((sec.m_h, a, sec.fa, n.AMBAR, "-", "secante"))
            puntos.append((sec.x, sec.fx, "#d97706", "B"))
        if an.tangente is not None:
            rectas.append((an.tangente, a, sec.fa, n.VERDE_CLARO, "--", "tangente estimada"))
        vert = [(c, n.MORADO, f"x = {n.fmt(c)}")] if av["tipo"] == "asv" else []
        hor = [(q["L"], n.AZUL, f"y = {n.fmt(round(q['L'], 4))}") for q in ah if q["tipo"] == "fin"]
        huecos = [(c, av["limite"])] if av["tipo"] == "hueco" else []
        st.pyplot(n.grafica(f, w, puntos=puntos, rectas=rectas, verticales=vert,
                            horizontales=hor, huecos=huecos))

    with col_r:
        st.subheader("Resultados")
        for m in sec.mensajes:
            st.warning(m)
        st.markdown(f"**A** = ({n.fmt(a)}; {n.fmt(sec.fa)})  ·  **B** = ({n.fmt(sec.x)}; {n.fmt(sec.fx)})")
        st.markdown(ETIQUETA["num"])
        st.markdown(f"**Modo 1 (x):** m = [f(x) − f(a)]/(x − a) = **{n.fmt(sec.m_x)}**")
        st.markdown(f"**Modo 2 (h = {n.fmt(h)}):** m = [f(a+h) − f(a)]/h = **{n.fmt(sec.m_h)}**")
        if sec.ok:
            st.markdown("✅ Ambos modos dan la misma pendiente" if sec.coinciden
                        else "⚠ Difieren por redondeo (h muy pequeño)")
            st.markdown(f"Secante: y = {n.fmt(round(sec.m_h, 5))}·(x − {n.fmt(a)}) + {n.fmt(sec.fa)}")
        st.markdown(f"Límite por izquierda: **{an.izq.texto()}** · por derecha: **{an.der.texto()}**")
        st.info(f"{SEMAFORO[an.color]} {an.mensaje}")
        if an.tangente is not None:
            st.markdown(f"Tangente estimada: y = {n.fmt(round(an.tangente, 4))}·(x − {n.fmt(a)}) + {n.fmt(sec.fa)}")
        else:
            st.caption("No se dibuja tangente de pendiente finita.")
        p = n.PRESETS.get(st.session_state.caso_activo or "")
        if p and p["f"] == st.session_state.fx and str(p["a"]) == st.session_state.a:
            st.markdown(ETIQUETA["ana"])
            st.success(p["an"])
        else:
            st.caption("Para funciones libres la app entrega estimaciones numéricas; "
                       "el resultado analítico debe demostrarse a mano.")

    st.subheader("Límites laterales y derivada por límite")
    t1, t2 = st.columns(2)
    with t1:
        tabla("Por la izquierda (h < 0)",
              [(n.fmt(-k), n.fmt(a - k), n.fmt(m)) for k, m in zip(n.HS, n.pendientes(f, a, -1))],
              ["h", "x = a + h", "m"])
    with t2:
        tabla("Por la derecha (h > 0)",
              [(n.fmt(k), n.fmt(a + k), n.fmt(m)) for k, m in zip(n.HS, n.pendientes(f, a, 1))],
              ["h", "x = a + h", "m"])
    st.markdown(f"{ETIQUETA['num']} · izquierda {an.izq.texto()} vs derecha {an.der.texto()}.")

    st.subheader("Asíntotas")
    st.text_input("Candidato vertical x = c", key="c")
    t3, t4 = st.columns(2)
    with t3:
        st.markdown(ETIQUETA["num"])
        tabla(f"Vertical x = {n.fmt(c)}",
              [(n.fmt(c - k), n.fmt(f(c - k)), n.fmt(c + k), n.fmt(f(c + k))) for k in n.HS],
              ["c − h", "f", "c + h", "f"])
        st.write(av["texto"] + ". " + (f"f(c) = {n.fmt(f(c))}" if np.isfinite(f(c)) else "f(c) no está definida."))
    with t4:
        st.markdown(ETIQUETA["num"])
        tabla("Horizontales (x → ±∞)",
              [(n.fmt(-x), n.fmt(vm), n.fmt(x), n.fmt(vp))
               for x, vm, vp in zip(ah[0]["xs"], ah[1]["vals"], ah[0]["vals"])],
              ["x → −∞", "f", "x → +∞", "f"])
        st.write(f"Izquierda: {ah[1]['texto']}  \nDerecha: {ah[0]['texto']}")
    st.caption("Las tablas son evidencia numérica, no demostración de un límite.")

    st.subheader("Conclusión")
    if an.color == "verde":
        res = (f"la secante se aproxima a la tangente de pendiente ≈ **{n.fmt(round(an.tangente, 4))}**; "
               "la derivada existe (estimación numérica).")
    elif an.color == "rojo":
        res = (f"las pendientes laterales son **{an.izq.texto()}** y **{an.der.texto()}**; "
               "la función no es derivable en a (no hay tangente).")
    else:
        res = f"no hay evidencia de una derivada finita: {an.mensaje}."
    st.write(f"Para f(x) = {st.session_state.fx} en a = {n.fmt(a)}: {res} Asíntotas: {av['texto']}; "
             f"horizontales: izquierda {ah[1]['texto']}, derecha {ah[0]['texto']}.")
    st.caption("Distinción: lo que sale de las tablas es aproximación numérica; solo el análisis "
               "algebraico con límites demuestra el resultado.")


# ------------------------------------------------------------ módulo 2
def modulo2():
    st.header("🎬 Módulo 2 · Movimiento y velocidad en animación digital")
    st.caption("La derivada permite calcular velocidades de objetos animados. "
               "Unidades: s en metros (m), t en segundos (s).")
    nombres = [m[0] for m in n.MODELOS]
    idx = nombres.index(st.selectbox("Modelo de movimiento", nombres))
    _, s_def, v_def = n.MODELOS[idx]
    s_txt = st.text_input("s(t) =", value=s_def, key=f"st_{idx}")
    try:
        s = n.compilar(s_txt, "t")
        v = n.compilar(v_def, "t") if s_txt == s_def else None
    except n.ErrorExpresion as e:
        st.error(f"⚠ {e} Usa t como variable.")
        return

    T = st.slider("Tiempo t (s)", 0.0, 6.0, 0.0, 0.05)
    escena_ph = st.empty()
    if st.button("▶ Reproducir"):
        for tt in np.linspace(0, 6, 40):
            escena_ph.pyplot(n.escena(s, float(tt)))
            time.sleep(0.05)
        T = 6.0
    escena_ph.pyplot(n.escena(s, T))
    st.markdown(f"t = **{n.fmt(T)} s** · posición = **{n.fmt(round(float(s(T)), 3))} m**")

    t1, t2 = st.columns(2)
    ta = t1.slider("t₁", 0.0, 6.0, 1.0, 0.05)
    tb = t2.slider("t₂", 0.0, 6.0, 3.0, 0.05)
    ts = np.linspace(0, 6, 400)
    sv = np.asarray(s(ts), dtype=float)
    lo, hi = np.nanmin(sv), np.nanmax(sv)
    pad = (hi - lo) * 0.15 or 1.0
    ventana = (-0.2, 6.2, lo - pad, hi + pad)
    m12 = (s(tb) - s(ta)) / (tb - ta) if ta != tb else float("nan")
    vi = float(v(T)) if v else n.velocidad_numerica(s, T)
    rectas = [(vi, T, float(s(T)), n.VERDE_CLARO, "--", "tangente (v instantánea)")]
    if np.isfinite(m12):
        rectas.insert(0, (m12, ta, float(s(ta)), n.AMBAR, "-", "secante (v media)"))
    puntos = [(ta, float(s(ta)), "#d97706", "t₁"), (tb, float(s(tb)), "#d97706", "t₂"),
              (T, float(s(T)), n.VERDE, "t")]
    g, r = st.columns([3, 2])
    g.pyplot(n.grafica(s, ventana, puntos=puntos, rectas=rectas, xlabel="t (s)", ylabel="s (m)"))
    with r:
        st.markdown(f"**Velocidad media** en [{n.fmt(ta)}, {n.fmt(tb)}] = "
                    f"[s(t₂) − s(t₁)]/(t₂ − t₁) = **{n.fmt(m12)} m/s**")
        if v:
            st.markdown("🟩 Derivada analítica del modelo: v(t) = " + v_def +
                        f" → **{n.fmt(float(v(T)))} m/s**")
        st.markdown(f"🟧 Estimación numérica (diferencia central): **{n.fmt(n.velocidad_numerica(s, T))} m/s**")
        tabla("v media en [t, t + h] → v(t)",
              [(n.fmt(k), n.fmt((s(T + k) - s(T)) / k)) for k in (1, .5, .1, .01, .001)],
              ["h (s)", "v media (m/s)"])

    st.subheader("Comparación de transiciones")
    q = st.columns(4)
    a1, a2 = q[0].number_input("A: de", value=0.5), q[1].number_input("A: a", value=1.5)
    b1, b2 = q[2].number_input("B: de", value=4.0), q[3].number_input("B: a", value=5.0)
    if a1 != a2 and b1 != b2:
        vA, vB = (s(a2) - s(a1)) / (a2 - a1), (s(b2) - s(b1)) / (b2 - b1)
        st.markdown(f"**A:** v media = {n.fmt(vA)} m/s · **B:** v media = {n.fmt(vB)} m/s")
        if abs(abs(vA) - abs(vB)) < 1e-6:
            st.write("Ambas transiciones tienen la misma rapidez.")
        else:
            st.write(("La transición B" if abs(vB) > abs(vA) else "La transición A")
                     + " es más rápida: su secante tiene mayor pendiente.")
        st.pyplot(n.grafica(s, ventana, xlabel="t (s)", ylabel="s (m)",
                            puntos=[(a1, float(s(a1)), n.AZUL, "A"), (a2, float(s(a2)), n.AZUL, ""),
                                    (b1, float(s(b1)), n.MORADO, "B"), (b2, float(s(b2)), n.MORADO, "")],
                            rectas=[(vA, a1, float(s(a1)), n.AZUL, "-", "secante A"),
                                    (vB, b1, float(s(b1)), n.MORADO, "-", "secante B")]))
    else:
        st.warning("Cada transición necesita dos instantes distintos.")

    st.subheader("Interpretación para Ingeniería Multimedia")
    st.markdown(
        "- **Animación 2D y 3D:** la pendiente de s(t) es la velocidad; curvas de aceleración y frenado dan peso al movimiento.\n"
        "- **Transiciones:** las curvas ease-in/ease-out tienen pendiente cero al inicio y al final, y evitan saltos bruscos.\n"
        "- **Trayectorias:** el vector velocidad es tangente a la trayectoria del objeto.\n"
        "- **Fluidez:** una v(t) con cambios bruscos se percibe como tirón; derivar permite detectarlos.\n"
        "- **Simulación:** los motores calculan la velocidad como cociente de cambios con un intervalo muy pequeño "
        "(el paso de fotograma), la misma idea del límite.")


# -------------------------------------------------------------- portada
st.title("📐 Explorador interactivo de funciones")
st.caption("De la recta secante a la recta tangente · Cálculo Diferencial")
tab1, tab2 = st.tabs(["🧮 Calculadora interactiva", "🎬 Aplicación en Multimedia"])
with tab1:
    modulo1()
with tab2:
    modulo2()
