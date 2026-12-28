# -*- coding: utf-8 -*-
import uuid
from datetime import datetime
import pandas as pd
import requests
import streamlit as st

WEBHOOK_URL = "https://script.google.com/macros/s/AKfycbxJU8Ttz8XmHAflHu14xFw65aZ0ot0yKxl1u_g1kgBX6hvAjYJxSE4tKG7lUJ--blV7/exec"
ARCHIVO_LOG = "registro_uso.csv"

COLUMNAS = [
    "fecha_hora",
    "sesion_id",
    "usuario",
    "evento",
    "plan",
    "continuidad",
    "num_asegurados",
    "edades",
    "prima_total",
    "num_cuotas",
    "financiamiento",
    "cuota_mensual",
    "detalle",
]


def registrar_evento(evento, sesion_id="", usuario="", **datos):
    fila = {c: "" for c in COLUMNAS}
    fila.update({k: v for k, v in datos.items() if k in COLUMNAS})
    fila["fecha_hora"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fila["sesion_id"] = sesion_id or st.session_state.get("session_id", "")
    fila["usuario"] = usuario or st.session_state.get("usuario_actual", "")
    fila["evento"] = evento
    try:
        res = requests.post(WEBHOOK_URL, json=fila, timeout=15)
        if res.status_code != 200 or "OK" not in res.text:
            st.error(f"⚠️ Google rechazó el registro (HTTP {res.status_code}): {res.text[:200]}")
            return False
        return True
    except Exception as e:
        st.error(f"⚠️ Error de conexión con Google Sheet: {e}")
        return False


def leer_log():
    try:
        res = requests.get(WEBHOOK_URL, timeout=15).json()
        if len(res) <= 1:
            return pd.DataFrame(columns=COLUMNAS)
        return pd.DataFrame(res[1:], columns=res[0])
    except Exception:
        return pd.DataFrame(columns=COLUMNAS)


def exigir_login():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]

    if "usuario_actual" not in st.session_state:
        st.session_state.usuario_actual = None
