import streamlit as st
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

st.set_page_config(
    page_title="LogistiX - Predictor de Error en Packing",
    page_icon="📦",
    layout="centered"
)

COLUMNAS_NUM = [
    "unidades",
    "carga_bodega_pct",
    "stock_disponible",
    "tiempo_picking_min"
]
COLUMNAS_CAT = ["prioridad"]
FEATURES = COLUMNAS_NUM + COLUMNAS_CAT


@st.cache_resource
def obtener_modelo():
    # Si existe un .joblib compatible en el mismo entorno, se usa; si falla por versión, se entrena aquí mismo
    ruta_joblib = "modelo_packing_logistix.joblib"
    if os.path.exists(ruta_joblib):
        try:
            return joblib.load(ruta_joblib)
        except Exception:
            pass

    df = pd.read_excel("LogistiX.xlsx", sheet_name="LogistiX")
    X = df[FEATURES]
    y = df["error_preparacion"]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocesador = ColumnTransformer(
        transformers=[
            ("num", "passthrough", COLUMNAS_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), COLUMNAS_CAT)
        ]
    )

    spw = (y_train == 0).sum() / (y_train == 1).sum()

    modelo_xgb = XGBClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=42
    )

    pipeline = Pipeline(steps=[
        ("preprocesamiento", preprocesador),
        ("clasificador", modelo_xgb)
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


modelo = obtener_modelo()

st.title("📦 LogistiX — Predictor de Error en Packing")
st.caption("Prototipo 1 (XGBoost) · Evaluación del riesgo de error durante la preparación de pedidos.")

with st.container(border=True):
    col1, col2 = st.columns(2)
    with col1:
        unidades = st.number_input("Unidades del pedido", min_value=1, max_value=120, value=60, step=1)
        carga_bodega_pct = st.number_input("Carga de bodega (%)", min_value=45, max_value=100, value=75, step=1)
    with col2:
        stock_disponible = st.number_input("Stock disponible (unidades)", min_value=0, max_value=250, value=120, step=1)
        tiempo_picking_min = st.number_input("Tiempo de picking (min)", min_value=2.0, max_value=35.0, value=16.0, step=0.5)

    prioridad = st.radio("Prioridad del pedido", options=["Normal", "Alta", "Urgente"], horizontal=True)

    predecir = st.button("Predecir error en packing", type="primary", use_container_width=True)

if predecir:
    datos_entrada = pd.DataFrame([{
        "unidades": int(unidades),
        "carga_bodega_pct": int(carga_bodega_pct),
        "stock_disponible": int(stock_disponible),
        "tiempo_picking_min": float(tiempo_picking_min),
        "prioridad": str(prioridad)
    }])

    prediccion = modelo.predict(datos_entrada)[0]
    probabilidad = float(modelo.predict_proba(datos_entrada)[0][1]) * 100

    st.divider()
    if prediccion == 1:
        st.error("**Predicción: SÍ habrá error en la preparación (Packing)**")
        st.info("Acción sugerida: aplicar doble verificación de escaneo y conteo antes de sellar el pedido.")
    else:
        st.success("**Predicción: NO habrá error en la preparación (Packing)**")
        st.info("Acción sugerida: continuar con el flujo estándar de despacho.")

    st.metric(label="Probabilidad estimada de error en packing", value=f"{probabilidad:.1f}%")
    st.progress(max(0, min(int(round(probabilidad)), 100)))
