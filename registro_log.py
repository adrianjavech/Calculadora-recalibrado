import uuid
from datetime import datetime
import streamlit as st
import gspread
from google.oauth2.service_account import Credentials

NOMBRE_GOOGLE_SHEET = "Logs_Sistema_Pacifico"

@st.cache_resource
def conectar_google_sheet():
    try:
        scopes = [
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive"
        ]
        creds_dict = dict(st.secrets["gcp_service_account"])
        creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
        cliente = gspread.authorize(creds)
        return cliente.open(NOMBRE_GOOGLE_SHEET).sheet1
    except Exception as e:
        print(f"Error conectando con Google Sheets: {e}")
        return None

def registrar_evento(usuario, accion, detalle=""):
    try:
        hoja = conectar_google_sheet()
        if hoja is not None:
            fecha_actual = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            session_id = st.session_state.get("session_id", "sin_sesion")
            hoja.append_row([fecha_actual, usuario, session_id, accion, detalle], value_input_option="USER_ENTERED")
    except Exception as e:
        print(f"Error al escribir log: {e}")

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
                    registrar_evento(usuario_input, "INGRESO_SISTEMA", f"Sesion: {st.session_state.session_id}")
                    st.rerun()
                else:
                    st.error("Ingresa un usuario válido.")
        st.stop()
