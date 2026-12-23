"""App del ACA 1: predicción de fuga de clientes (Telco Customer Churn, IBM)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

RAIZ = Path(__file__).parent
COLOR = {"Regresión logística": "#257de0", "XGBoost": "#f47230", "Red neuronal MLP": "#00b894"}
COLUMNA = {"Regresión logística": "p_logistica", "XGBoost": "p_xgboost", "Red neuronal MLP": "p_red"}
AZUL, GRIS = "#257de0", "#b9b9b9"
NOMBRES = {
    "contrato": "Tipo de contrato", "referidos": "Personas referidas", "antiguedad_meses": "Antigüedad", "edad": "Edad",
    "dependientes": "Dependientes", "cargo_mensual": "Cargo mensual", "ciudad": "Ciudad", "casado": "Casado", "internet": "Tipo de internet",
    "pago": "Forma de pago", "oferta": "Oferta aceptada", "gb_mes": "Consumo de datos (GB)", "larga_distancia_mes": "Larga distancia",
    "reembolsos": "Reembolsos", "cargos_datos_extra": "Cargos por datos extra", "poblacion_zona": "Población de la zona",
    "n_servicios": "Número de servicios", "cargo_por_servicio": "Cargo por servicio", "cliente_nuevo": "Cliente nuevo", "telefono": "Telefonía",
    "varias_lineas": "Varias líneas", "factura_digital": "Factura digital", "seguridad_online": "Seguridad en línea",
    "respaldo_online": "Respaldo en línea", "proteccion_equipos": "Protección de equipos", "soporte_premium": "Soporte premium",
    "tv": "TV", "peliculas": "Películas", "musica": "Música", "datos_ilimitados": "Datos ilimitados",
}

st.set_page_config(page_title="Fuga de clientes · Telco", page_icon="📡", layout="wide")


@st.cache_resource
def cargar_modelos():
    paquete = joblib.load(RAIZ / "modelos" / "modelos.joblib")
    return paquete["modelos"], paquete["umbrales"]


@st.cache_data
def cargar_datos():
    info = json.loads((RAIZ / "modelos" / "info.json").read_text(encoding="utf-8"))
    return info, pd.read_csv(RAIZ / "datos" / "predicciones_prueba.csv"), pd.read_csv(RAIZ / "datos" / "ejemplo_lote.csv")


def predecir(X):
    return {n: m.predict_proba(X)[:, 1] for n, m in modelos.items()}


def contribuciones(fila):
    """Aporte de cada variable a la predicción de XGBoost, sumando las columnas one-hot de una misma variable."""
    tuberia = modelos["XGBoost"]
    prep, modelo = tuberia.named_steps["prep"], tuberia.named_steps["modelo"]
    aportes = modelo.get_booster().predict(xgb.DMatrix(prep.transform(fila)), pred_contribs=True)[0][:-1]
    suma = {}
    for columna, valor in zip(prep.get_feature_names_out(), aportes):
        grupo, resto = columna.split("__", 1)
        if grupo == "cat":
            resto = next(c for c in ("contrato", "internet", "pago", "oferta", "ciudad") if resto.startswith(c))
        suma[resto] = suma.get(resto, 0) + float(valor)
    return pd.Series(suma)


def estilo(fig, alto=340):
    fig.update_layout(height=alto, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25), separators=",.")
    return fig


def pct(x, d=1):
    return f"{x * 100:.{d}f} %".replace(".", ",")


def miles(x):
    return f"{x:,.0f}".replace(",", ".")


modelos, umbrales = cargar_modelos()
info, pred, ejemplo = cargar_datos()
R = info["resumen"]

st.title("📡 ¿Qué clientes se van a ir?")
st.caption("Estima la probabilidad de que un cliente de telefonía e internet cancele su servicio. "
           "ACA 1 · Aprendizaje Automático · CUN · Yohan Sebastian Osorio Gil")

with st.sidebar:
    st.header("Configuración")
    activo = st.radio("Modelo principal", list(modelos), index=1,
                      help="XGBoost es el modelo recomendado: tuvo el mejor desempeño en la prueba.")
    umbral = st.slider("Umbral de alerta (%)", 5, 90, round(umbrales[activo] * 100), key=f"umbral_{activo}",
                       help="Desde qué probabilidad se marca a un cliente como en riesgo. El valor inicial maximiza F1 en validación cruzada.") / 100
    st.caption("Un umbral más bajo detecta más fugas y genera más falsas alarmas.")

t_sim, t_lote, t_comp, t_datos = st.tabs(["🎯 Simular un cliente", "📋 Lista de clientes", "📊 Comparar modelos", "🔎 Datos"])

# ------------------------------------------------------------------ Simulador
with t_sim:
    izq, der = st.columns([1, 1], gap="large")
    with izq:
        st.subheader("Cliente")
        contratos = ["Mes a mes", "Un año", "Dos años"]
        contrato = st.segmented_control("Contrato", contratos, default="Mes a mes", required=True)
        a, b = st.columns(2)
        antiguedad = a.number_input("Antigüedad (meses)", 1, 72, 5)
        cargo = b.number_input("Cargo mensual (USD)", 18.0, 120.0, 80.0, step=5.0)
        internet = a.selectbox("Internet", ["Fibra óptica", "Cable", "DSL", "Sin internet"])
        pago = b.selectbox("Forma de pago", info["categorias"]["pago"])
        edad = a.number_input("Edad", 18, 100, 45)
        referidos = b.number_input("Personas que ha referido", 0, 11, 0)
        servicios = st.multiselect("Servicios adicionales de internet", info["servicios"], default=["datos_ilimitados"], format_func=lambda x: NOMBRES[x],
                                   disabled=internet == "Sin internet")
        with st.expander("Más detalles"):
            a, b = st.columns(2)
            telefono = a.toggle("Telefonía", True)
            lineas = b.toggle("Varias líneas", False, disabled=not telefono)
            casado = a.toggle("Casado", False)
            digital = b.toggle("Factura digital", True)
            dependientes = a.number_input("Dependientes", 0, 9, 0)
            gb = b.number_input("Consumo de datos (GB al mes)", 0, 85, 20, disabled=internet == "Sin internet")
            ciudad = a.selectbox("Ciudad", ["Otra"] + info["categorias"]["ciudad"])
            oferta = b.selectbox("Oferta aceptada", info["categorias"]["oferta"], index=info["categorias"]["oferta"].index("Sin oferta"))

    red = internet != "Sin internet"
    activos = {x: int(red and x in servicios) for x in info["servicios"]}
    if not telefono and not red:
        telefono = True
        izq.caption("Sin internet, el cliente debe tener telefonía; se calcula con telefonía activa.")
    n_serv = sum(activos.values()) + int(telefono) + int(telefono and lineas) + int(red)

    def armar(tipo):
        return pd.DataFrame([{**info["medianas"], **activos, "contrato": tipo, "antiguedad_meses": antiguedad, "cargo_mensual": cargo,
            "internet": internet, "pago": pago, "edad": edad, "referidos": referidos, "telefono": int(telefono), "varias_lineas": int(telefono and lineas),
            "larga_distancia_mes": info["medianas"]["larga_distancia_mes"] if telefono else 0, "casado": int(casado), "factura_digital": int(digital),
            "dependientes": dependientes, "gb_mes": gb if red else 0, "ciudad": ciudad, "oferta": oferta, "n_servicios": n_serv,
            "cargo_por_servicio": cargo / n_serv, "cliente_nuevo": int(antiguedad <= 6)}])[info["variables"]]

    fila = armar(contrato)
    p = {n: float(v[0]) for n, v in predecir(fila).items()}

    with der:
        st.subheader("Resultado")
        riesgo = p[activo]
        if riesgo >= umbral:
            st.error(f"**En riesgo: {pct(riesgo, 0)}** de probabilidad de cancelar. Conviene contactar al cliente pronto.", icon="🚨")
        else:
            st.success(f"**Riesgo bajo: {pct(riesgo, 0)}** de probabilidad de cancelar. No supera el umbral de {pct(umbral, 0)}.", icon="✅")
        fig = go.Figure(go.Bar(y=list(p)[::-1], x=[p[n] * 100 for n in list(p)[::-1]], orientation="h", width=.5,
                               marker_color=[COLOR[n] for n in list(p)[::-1]], text=[pct(p[n]) for n in list(p)[::-1]],
                               textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.1f} %<extra></extra>"))
        fig.add_vline(x=umbral * 100, line_dash="dash", line_color=GRIS)
        fig.update_layout(title="Probabilidad según cada modelo (línea: umbral)")
        fig.update_xaxes(range=[0, 112], ticksuffix=" %", tickvals=[0, 25, 50, 75, 100])
        st.plotly_chart(estilo(fig, 240), width="stretch")

        c = contribuciones(fila)
        c = c.reindex(c.abs().sort_values(ascending=False).index).head(6)[::-1]
        fig = go.Figure(go.Bar(y=[NOMBRES.get(i, i) for i in c.index], x=c.values, orientation="h", width=.55,
                               marker_color=["#ec4647" if v > 0 else AZUL for v in c.values],
                               hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
        fig.update_layout(title="¿Por qué? Rojo sube el riesgo, azul lo baja")
        fig.update_xaxes(title="Aporte a la predicción de XGBoost (log-odds)")
        st.plotly_chart(estilo(fig, 300), width="stretch")

    st.subheader("¿Y si tuviera otro contrato?")
    for col, tipo in zip(st.columns(3), contratos):
        col.metric(tipo + (" (actual)" if tipo == contrato else ""), pct(float(modelos[activo].predict_proba(armar(tipo))[0, 1]), 0))
    st.caption("Compara a clientes parecidos con distinto contrato. No garantiza que cambiar el contrato retenga al cliente.")

# ------------------------------------------------------------------ Lote
with t_lote:
    st.subheader("Priorizar una lista de clientes")
    st.write("Sube un CSV con las mismas columnas del ejemplo, o usa los 200 clientes de muestra.")
    archivo = st.file_uploader("Archivo CSV", type="csv")
    st.download_button("Descargar CSV de ejemplo", ejemplo.to_csv(index=False).encode("utf-8"), "ejemplo_lote.csv", "text/csv")
    lote = ejemplo
    if archivo is not None:
        try:
            lote = pd.read_csv(archivo)
        except Exception:
            st.error("No se pudo leer el archivo. Revisa que sea un CSV separado por comas.")
            st.stop()
    faltan = [v for v in info["variables"] if v not in lote]
    if faltan or lote.empty:
        st.error("Al archivo le faltan columnas: " + ", ".join(faltan) if faltan else "El archivo no tiene filas.")
    else:
        try:
            riesgos = modelos[activo].predict_proba(lote[info["variables"]])[:, 1]
        except ValueError:
            st.error("Hay texto en columnas que deben ser numéricas. Compara tu archivo con el CSV de ejemplo.")
        else:
            tabla = lote.assign(riesgo=riesgos * 100, alerta=np.where(riesgos >= umbral, "En riesgo", ""),
                                valor_en_riesgo=riesgos * lote.cargo_mensual).sort_values("riesgo", ascending=False)
            orden = st.radio("Ordenar por", ["Riesgo", "Facturación en riesgo"], horizontal=True,
                             help="La facturación en riesgo es la probabilidad de cancelar multiplicada por el cargo mensual.")
            if orden != "Riesgo":
                tabla = tabla.sort_values("valor_en_riesgo", ascending=False)
            a, b, c = st.columns(3)
            a.metric("Clientes", miles(len(tabla)))
            b.metric("En riesgo", miles((riesgos >= umbral).sum()))
            c.metric("Facturación mensual en riesgo", f"${miles(tabla.valor_en_riesgo.sum())}")
            primeras = [x for x in ("cliente", "riesgo", "alerta", "valor_en_riesgo", "cargo_mensual", "contrato", "antiguedad_meses", "internet", "referidos") if x in tabla]
            st.dataframe(tabla[primeras], hide_index=True, width="stretch", column_config={
                "cliente": "Cliente", "alerta": "Alerta", "contrato": "Contrato", "antiguedad_meses": "Meses", "internet": "Internet", "referidos": "Referidos",
                "valor_en_riesgo": st.column_config.NumberColumn("En riesgo (USD)", format="%.0f"),
                "cargo_mensual": st.column_config.NumberColumn("Cargo (USD)", format="%.2f"),
                "riesgo": st.column_config.ProgressColumn("Riesgo", format="%.1f %%", min_value=0, max_value=100)})
            st.download_button("Descargar lista priorizada", tabla.to_csv(index=False).encode("utf-8"), "clientes_priorizados.csv", "text/csv")

# ------------------------------------------------------------------ Comparación
with t_comp:
    st.subheader("Desempeño en clientes que los modelos nunca vieron")
    st.caption(f"{miles(R['n_prueba'])} clientes reservados para la prueba. {pct(R['tasa_prueba'])} canceló el servicio.")
    M = pd.DataFrame(info["metricas"]).T
    st.dataframe(M[["ROC-AUC", "PR-AUC", "Precisión", "Recall", "F1", "Brier"]].astype(float).map(
        lambda v: "–" if np.isnan(v) else f"{v:.3f}".replace(".", ",")), width="stretch")
    st.info("XGBoost es el mejor: separa mejor a los clientes y detecta más fugas. Su ventaja en PR-AUC se mantiene al remuestrear la prueba. "
            "La regresión logística y la red neuronal quedan empatadas.")

    y = pred.fuga.to_numpy()
    st.subheader("Efecto del umbral")
    z = pred[COLUMNA[activo]].to_numpy() >= umbral
    vp, fp, fn = int((z & (y == 1)).sum()), int((z & (y == 0)).sum()), int((~z & (y == 1)).sum())
    a, b, c, d = st.columns(4)
    a.metric("Clientes por contactar", miles(z.sum()))
    b.metric("Fugas detectadas", miles(vp), pct(vp / (vp + fn)) + " del total", delta_color="off", delta_arrow="off")
    c.metric("Falsas alarmas", miles(fp))
    d.metric("Precisión", pct(vp / max(vp + fp, 1)))
    st.caption(f"Con {activo} y un umbral de {pct(umbral, 0)}. Cámbialo en el panel izquierdo.")

    st.subheader("Capacidad de contacto")
    k = st.slider("¿A qué porcentaje de clientes puede contactar el equipo?", 1, 100, 20)
    fig, x = go.Figure(), np.arange(0, 101)
    alcance = {}
    for n, col in COLUMNA.items():
        acum = np.concatenate([[0], np.cumsum(y[np.argsort(-pred[col].to_numpy(), kind="stable")])]) / y.sum() * 100
        curva = acum[(x * len(y) / 100).astype(int)]
        alcance[n] = curva[k]
        fig.add_trace(go.Scatter(x=x, y=curva, name=n, line=dict(color=COLOR[n], width=2), hovertemplate="%{y:.1f} %"))
    fig.add_trace(go.Scatter(x=x, y=x, name="Al azar", line=dict(color=GRIS, dash="dash", width=1), hovertemplate="%{y:.0f} %"))
    fig.add_vline(x=k, line_color=GRIS)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="% de clientes contactados", ticksuffix=" %")
    fig.update_yaxes(title="% de fugas alcanzadas", ticksuffix=" %")
    st.write(f"Contactando al **{k} %** de mayor riesgo con {activo} se alcanza al **{pct(alcance[activo] / 100)}** de los que se iban a ir.")
    st.plotly_chart(estilo(fig, 400), width="stretch")

# ------------------------------------------------------------------ Datos
with t_datos:
    a, b, c = st.columns(3)
    a.metric("Clientes analizados", miles(R["clientes"]))
    b.metric("Cancelaron el servicio", pct(R["tasa"]))
    c.metric("Facturación mensual perdida", f"${miles(R['facturacion_perdida'])}", pct(R["pct_facturacion"]) + " del total", delta_color="off", delta_arrow="off")
    cols = st.columns(2, gap="large")
    for i, (clave, titulo, eje) in enumerate((("contrato", "Fuga según el contrato", ""), ("antiguedad", "Fuga según la antigüedad", "Meses como cliente"),
                                              ("internet", "Fuga según el tipo de internet", ""), ("referidos", "Fuga según los referidos", "Personas que ha referido"))):
        s = pd.Series(info[clave])
        fig = go.Figure(go.Bar(x=s.index, y=s.values, marker_color=AZUL, width=.55, text=[pct(v / 100) for v in s], textposition="outside",
                               cliponaxis=False, hovertemplate="%{x}: %{y:.1f} %<extra></extra>"))
        fig.update_layout(title=titulo)
        fig.update_xaxes(title=eje, type="category"); fig.update_yaxes(ticksuffix=" %")
        cols[i % 2].plotly_chart(estilo(fig, 320), width="stretch")
    s = pd.Series(info["importancia"])[::-1]
    fig = go.Figure(go.Bar(y=[NOMBRES.get(i, i) for i in s.index], x=s.values, orientation="h", marker_color=AZUL, width=.6,
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(title="Variables que más usa XGBoost")
    fig.update_xaxes(title="Caída del PR-AUC al desordenar la variable")
    st.plotly_chart(estilo(fig, 380), width="stretch")
    st.caption("Fuente: IBM Sample Data Sets, Telco Customer Churn. Datos de demostración de una empresa ficticia de California.")
