import uuid
from datetime import datetime
import streamlit as st
import gspread
from google.oauth2.service_account import Credentials

NOMBRE_GOOGLE_SHEET = "Logs_Sistema_Pacifico"

def conectar_google_sheet():
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive"
    ]
    creds_dict = dict(st.secrets["gcp_service_account"])
    creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    cliente = gspread.authorize(creds)
    return cliente.open(NOMBRE_GOOGLE_SHEET).sheet1

def registrar_evento(
    usuario,
    evento,
    plan="",
    continuidad="",
    num_asegurados="",
    edades="",
    prima_total="",
    num_cuotas="",
    financiamiento="",
    cuota_mensual="",
    detalle=""
):
    try:
        hoja = conectar_google_sheet()
        fecha_hora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        sesion_id = st.session_state.get("session_id", "sin_sesion")
        
        fila = [
            fecha_hora,
            sesion_id,
            usuario,
            evento,
            plan,
            continuidad,
            num_asegurados,
            edades,
            prima_total,
            num_cuotas,
            financiamiento,
            cuota_mensual,
            detalle
        ]
        hoja.append_row(fila, value_input_option="USER_ENTERED")
    except Exception as e:
        st.error(f"Error al guardar en Google Sheets: {type(e).__name__}: {e}")

def exigir_login():
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]

    if "usuario_actual" not in st.session_state:
        st.session_state.usuario_actual = None

    if st.session_state.usuario_actual is None:
        st.markdown("### Identificación de Asesor")
        st.info("Ingresa tu usuario o correo corporativo para acceder.")
        with st.form("form_login"):
            usuario_input = st.text_input("Usuario / Correo").strip().lower()
            if st.form_submit_button("Ingresar", type="primary"):
                if len(usuario_input) >= 3:
                    st.session_state.usuario_actual = usuario_input
                    registrar_evento(
                        usuario=usuario_input,
                        evento="INGRESO_SISTEMA",
                        detalle="Inicio de sesión"
                    )
                    st.rerun()
                else:
                    st.error("Ingresa un usuario válido.")
        st.stop()
