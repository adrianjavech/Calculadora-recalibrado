# -*- coding: utf-8 -*-
"""
Aplicación Streamlit: Sistema de Recomendación y Cotización de Seguros Integrales (Lima Metropolitana).
Integra el motor predictivo calibrado ('modelo_lima_granular.joblib') con validación normativa
de continuidad, filtro determinístico de red de clínicas ('Red de Cobertura_Clinicas.xlsx'),
diferenciación por tarifa base ('tarifario_base.xlsx'), calculadora financiera de cuotas,
campañas vigentes, recursos comerciales y sistema de logs en Google Sheets.
"""

import os
import base64
import unicodedata
import uuid
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import gspread
from google.oauth2.service_account import Credentials

# ==================== SISTEMA DE LOGS EN GOOGLE SHEETS ====================

NOMBRE_GOOGLE_SHEET = "Logs_Sistema_Pacifico"

@st.cache_resource
def conectar_google_sheet():
    """Establece conexión persistente con Google Sheets."""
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
        st.error(f"⚠️ Error conectando con Google Sheets: {e}")
        return None

def registrar_evento(usuario, accion, detalle=""):
    """Envía una nueva fila con el evento directamente a Google Sheets."""
    try:
        hoja = conectar_google_sheet()
        if hoja is not None:
            fecha_actual = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            session_id = st.session_state.get("session_id", "sin_sesion")
            fila = [fecha_actual, usuario, session_id, accion, detalle]
            hoja.append_row(fila, value_input_option="USER_ENTERED")
    except Exception as e:
        print(f"Error al escribir en Google Sheets: {e}")

def obtener_resumen_logs():
    """Descarga todos los registros de Google Sheets como DataFrame."""
    try:
        hoja = conectar_google_sheet()
        if hoja is not None:
            datos = hoja.get_all_records()
            return pd.DataFrame(datos)
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error al leer logs: {e}")
        return pd.DataFrame()

# ==================== CONFIGURACIÓN DE LA PÁGINA ====================

st.set_page_config(
    page_title="Sistema de Recomendación de Productos - Lima",
    page_icon="🏥",
    layout="wide"
)

# ==================== INICIALIZACIÓN DE SESSION STATE ====================

if 'recomendacion_generada' not in st.session_state:
    st.session_state.recomendacion_generada = False

if 'plan_recomendado' not in st.session_state:
    st.session_state.plan_recomendado = None

if 'edad_titular' not in st.session_state:
    st.session_state.edad_titular = 30

if 'numero_afiliados' not in st.session_state:
    st.session_state.numero_afiliados = 1

if 'tiene_continuidad' not in st.session_state:
    st.session_state.tiene_continuidad = "No"

if 'distrito_cliente' not in st.session_state:
    st.session_state.distrito_cliente = "Santiago de Surco"

if 'sexo_cliente' not in st.session_state:
    st.session_state.sexo_cliente = "Masculino"

if 'presupuesto_mensual' not in st.session_state:
    st.session_state.presupuesto_mensual = 0.0

if 'clinicas_preferidas' not in st.session_state:
    st.session_state.clinicas_preferidas = []

if 'session_id' not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

if 'usuario_actual' not in st.session_state:
    st.session_state.usuario_actual = None

# Pantalla de identificación rápida antes de cargar el sistema
if st.session_state.usuario_actual is None:
    st.markdown("### 🔐 Identificación de Asesor")
    st.info("Por favor, ingresa tu usuario o correo corporativo para acceder al sistema.")

    with st.form("form_login"):
        usuario_input = st.text_input("Usuario / Correo (ej. jperez@pacifico.com.pe)").strip().lower()
        submit_login = st.form_submit_button("Ingresar al Sistema", type="primary")

        if submit_login:
            if len(usuario_input) >= 3:
                st.session_state.usuario_actual = usuario_input
                registrar_evento(usuario_input, "INGRESO_SISTEMA", f"Sesión: {st.session_state.session_id}")
                st.rerun()
            else:
                st.error("⚠️ Por favor ingresa un usuario o correo válido.")
    st.stop()

# ==================== CONSTANTES Y MOTOR PREDICTIVO ML ====================

PLANES_CATALOGO = ['MINT', 'MNAC', 'MSLD', 'AM05', 'AM18', 'AM17', 'AM15']

NOMBRES_COMERCIALES_PLAN = {
    'MINT': 'Medicvida Internacional (MINT)',
    'MNAC': 'Medicvida Nacional',
    'MSLD': 'Multisalud',
    'AM05': 'Red Preferente',
    'AM18': 'Multisalud Base',
    'AM17': 'Salud Esencial Plus',
    'AM15': 'Salud Esencial',
}

DISTRITOS_LIMA_UI = [
    "San Isidro", "Miraflores", "Barranco",
    "Santiago de Surco", "La Molina", "San Borja",
    "Magdalena del Mar", "Jesús María", "Lince", "Pueblo Libre", "San Miguel", "Surquillo",
    "Cercado de Lima", "Chorrillos", "Ate", "La Victoria", "Breña", "San Luis",
    "Los Olivos", "San Martín de Porres", "Comas", "Independencia", "Puente Piedra", "Carabayllo",
    "San Juan de Lurigancho", "Santa Anita", "El Agustino", "San Juan de Miraflores",
    "Villa María del Triunfo", "Villa El Salvador",
    "Callao", "Bellavista", "La Perla", "Ventanilla", "Rímac", "Otro Distrito Lima"
]

LIMA_PRIME = {'SAN ISIDRO', 'MIRAFLORES', 'BARRANCO'}
LIMA_TOP_RESIDENCIAL = {
    'SANTIAGO DE SURCO', 'LA MOLINA', 'SAN BORJA',
    'SANTA MARIA DEL MAR', 'PUNTA HERMOSA', 'SAN BARTOLO', 'LA PUNTA'
}
LIMA_MODERNA = {
    'MAGDALENA DEL MAR', 'LINCE', 'JESUS MARIA',
    'PUEBLO LIBRE', 'SAN MIGUEL', 'SURQUILLO'
}
LIMA_CENTRO_INTERMEDIA = {
    'LIMA', 'CHORRILLOS', 'LA VICTORIA', 'ATE', 'SAN LUIS',
    'BRENA', 'LA PERLA', 'BELLAVISTA', 'CHACLACAYO', 'CIENEGUILLA'
}
LIMA_NORTE = {
    'LOS OLIVOS', 'SAN MARTIN DE PORRES', 'COMAS', 'INDEPENDENCIA',
    'PUENTE PIEDRA', 'CARABAYLLO', 'ANCON', 'SANTA ROSA'
}

def normalizar_texto(texto):
    """Normaliza texto eliminando tildes y convirtiendo a mayúsculas."""
    texto_sin_tildes = ''.join(
        c for c in unicodedata.normalize('NFD', str(texto))
        if unicodedata.category(c) != 'Mn'
    )
    return texto_sin_tildes.strip().upper()

def obtener_sector_lima(muni_norm):
    if muni_norm in LIMA_PRIME:
        return '1_Lima_Prime'
    if muni_norm in LIMA_TOP_RESIDENCIAL:
        return '2_Lima_Top_Residencial'
    if muni_norm in LIMA_MODERNA:
        return '3_Lima_Moderna'
    if muni_norm in LIMA_CENTRO_INTERMEDIA:
        return '4_Lima_Centro_Intermedia'
    if muni_norm in LIMA_NORTE:
        return '5_Lima_Norte'
    return '6_Lima_Este_Sur_Callao'

def obtener_tramo_etario(edad):
    if edad <= 29:
        return '18-29'
    if edad <= 39:
        return '30-39'
    if edad <= 49:
        return '40-49'
    if edad <= 60:
        return '50-60'
    if edad <= 65:
        return '61-65'
    return '66+'

@st.cache_resource
def cargar_modelo_ml():
    """Carga el artefacto ML entrenado en memoria caché."""
    try:
        return joblib.load('modelo_lima_granular.joblib')
    except FileNotFoundError:
        st.error("⚠️ No se encontró 'modelo_lima_granular.joblib'. Ejecuta primero 'entrenar_modelo_lima.py'.")
        return None
    except Exception as e:
        st.error(f"⚠️ Error al cargar el modelo predictivo: {str(e)}")
        return None

def validar_edad_sin_continuidad(plan, edad):
    """
    Valida si la edad es aceptable para el plan cuando NO hay continuidad:
- MSLD, MINT, MNAC, AM05: máximo 65 años
- AM18, AM17, AM15: máximo 60 años
    """
    planes_65 = ['MSLD', 'MINT', 'MNAC', 'AM05']
    planes_60 = ['AM18', 'AM17', 'AM15']

    if plan in planes_65 and edad > 65:
        return False, f"⚠️ Sin continuidad, la edad máxima para {plan} es 65 años"
    elif plan in planes_60 and edad > 60:
        return False, f"⚠️ Sin continuidad, la edad máxima para {plan} es 60 años"
    return True, ""

def obtener_ranking_ml(edad, num_afiliados, tiene_hijo_menor, sexo, distrito_norm, tiene_continuidad):
    """
    Calcula las probabilidades del modelo, aplica la calibración por Índice de Afinidad (alpha=0.72),
    filtra los planes según las reglas normativas de continuidad y devuelve el ranking completo válido.
    """
    artefacto = cargar_modelo_ml()
    if artefacto is None:
        return [("MSLD", 0.0), ("AM05", 0.0), ("MNAC", 0.0)], False

    pipeline = artefacto['pipeline']
    distritos_principales = artefacto['distritos_principales']
    priors = artefacto['priors']
    alpha = artefacto['alpha']

    sector = obtener_sector_lima(distrito_norm)
    dist_granular = distrito_norm if distrito_norm in distritos_principales else f"OTRO_{sector}"

    X_cliente = pd.DataFrame([{
        'Edad_Titular': edad,
        'Total_Afiliados_Poliza': num_afiliados,
        'Tiene_Hijo_Menor': 1 if tiene_hijo_menor == "Si" else 0,
        'Sexo_Titular': 'M' if sexo == "Masculino" else 'F',
        'Tramo_Etario': obtener_tramo_etario(edad),
        'Sector_Lima': sector,
        'Distrito_Granular': dist_granular
    }])

    probs_crudas = pipeline.predict_proba(X_cliente)[0]
    scores_afinidad = probs_crudas / (priors ** alpha)
    scores_norm = scores_afinidad / scores_afinidad.sum()

    ranking = sorted(zip(pipeline.classes_, scores_norm), key=lambda x: x[1], reverse=True)

    hubo_ajuste_edad = False
    validos = []
    for idx_r, (plan_cod, score) in enumerate(ranking):
        es_valido, _ = validar_edad_sin_continuidad(plan_cod, edad)
        if tiene_continuidad == "Sí" or es_valido:
            validos.append((plan_cod, float(score)))
        elif idx_r == 0:
            hubo_ajuste_edad = True

    if not validos:
        validos = [("MSLD", 0.0)]

    return validos, hubo_ajuste_edad

# ==================== CARGA Y LIMPIEZA DE TARIFAS, CLÍNICAS Y CAMPAÑAS ====================

def cargar_tarifas():
    """
    Carga las tarifas base anuales desde 'tarifario_base.xlsx'.
    Compatible tanto con el formato actualizado ('Nombre alterno' + fila subencabezado 'Rango Edad')
    como con el formato anterior ('RangoEtario').
    """
    try:
        df_raw = pd.read_excel('tarifario_base.xlsx')
        df_raw.columns = [str(c).strip() for c in df_raw.columns]

        if 'RangoEtario' in df_raw.columns:
            df_tarifas = df_raw.copy()
        else:
            primera_col = df_raw.columns[0]
            df_tarifas = df_raw.rename(columns={primera_col: 'RangoEtario'}).copy()
            if not df_tarifas.empty:
                primer_val = normalizar_texto(df_tarifas['RangoEtario'].iloc[0])
                if 'RANGO' in primer_val and 'EDAD' in primer_val:
                    df_tarifas = df_tarifas.iloc[1:].reset_index(drop=True)

        df_tarifas['RangoEtario'] = df_tarifas['RangoEtario'].astype(str).str.strip()
        df_tarifas = df_tarifas[
            df_tarifas['RangoEtario'].notna() &
            (df_tarifas['RangoEtario'] != '') &
            (df_tarifas['RangoEtario'].str.lower() != 'nan')
        ].copy()

        for col in df_tarifas.columns:
            if col != 'RangoEtario':
                df_tarifas[col] = pd.to_numeric(df_tarifas[col], errors='coerce')

        planes_encontrados = [c for c in df_tarifas.columns if c in PLANES_CATALOGO]
        if not planes_encontrados:
            st.error("⚠️ El archivo 'tarifario_base.xlsx' no contiene columnas de planes válidas (MINT, MNAC, MSLD, AM05, AM18, AM17, AM15).")
            return None

        return df_tarifas.reset_index(drop=True)
    except FileNotFoundError:
        st.error("⚠️ No se encontró el archivo 'tarifario_base.xlsx'")
        return None
    except Exception as e:
        st.error(f"⚠️ Error al cargar tarifas: {str(e)}")
        return None

def buscar_archivo_red_clinicas():
    """Localiza el Excel de cobertura de clínicas (con espacios o guiones bajos)."""
    candidatos = [
        "Red de Cobertura_Clinicas.xlsx",
        "Red_de_Cobertura_Clinicas.xlsx",
        "red_cobertura_clinicas.xlsx"
    ]
    for ruta in candidatos:
        if os.path.exists(ruta):
            return ruta
    return None

def cargar_red_clinicas():
    """
    Carga la matriz de cobertura por clínica desde 'Red de Cobertura_Clinicas.xlsx'.
    Retorna un DataFrame limpio con columna 'Clinica' y una columna por cada código de plan.
    """
    ruta = buscar_archivo_red_clinicas()
    if not ruta:
        return None
    try:
        df_raw = pd.read_excel(ruta)
        df_raw.columns = [str(c).strip() for c in df_raw.columns]
        primera_col = df_raw.columns[0]
        df_red = df_raw.rename(columns={primera_col: 'Clinica'}).copy()

        if not df_red.empty:
            primer_val = normalizar_texto(df_red['Clinica'].iloc[0])
            if 'CLINICA' in primer_val and 'CENTRO' in primer_val:
                df_red = df_red.iloc[1:].reset_index(drop=True)

        df_red['Clinica'] = df_red['Clinica'].astype(str).str.strip()
        df_red = df_red[
            df_red['Clinica'].notna() &
            (df_red['Clinica'] != '') &
            (df_red['Clinica'].str.lower() != 'nan')
        ].copy()

        for col in df_red.columns:
            if col != 'Clinica':
                df_red[col] = df_red[col].fillna('-').astype(str).str.strip()

        return df_red.reset_index(drop=True)
    except Exception as e:
        st.warning(f"⚠️ No se pudo leer la red de clínicas: {str(e)}")
        return None

def _extraer_numero_red(red_texto):
    """Extrae el número entero de red (1 a 8) desde cadenas como 'Red 2'. Menor número = menor copago."""
    digitos = ''.join(ch for ch in str(red_texto) if ch.isdigit())
    return int(digitos) if digitos else None

def evaluar_cobertura_clinicas(plan, clinicas_seleccionadas, df_red_clinicas):
    """
    Evalúa cuántas de las clínicas seleccionadas cubre un plan, su nivel de Red (1 a 8)
    y el nivel promedio de Red para identificar ventajas de menor copago.
    """
    if not clinicas_seleccionadas or df_red_clinicas is None or plan not in df_red_clinicas.columns:
        return {
            'cubiertas': 0,
            'total': len(clinicas_seleccionadas) if clinicas_seleccionadas else 0,
            'cubre_todas': True,
            'detalle_redes': [],
            'faltantes': [],
            'red_promedio': None,
            'resumen_texto': ''
        }

    sub = df_red_clinicas[df_red_clinicas['Clinica'].isin(clinicas_seleccionadas)]
    mapa_red = dict(zip(sub['Clinica'], sub[plan]))

    detalle_redes = []
    numeros_red = []
    faltantes = []
    for clin in clinicas_seleccionadas:
        red_val = str(mapa_red.get(clin, '-')).strip()
        if red_val not in ('-', '', 'nan', 'None'):
            detalle_redes.append((clin, red_val))
            num_r = _extraer_numero_red(red_val)
            if num_r is not None:
                numeros_red.append(num_r)
        else:
            faltantes.append(clin)

    total = len(clinicas_seleccionadas)
    cubiertas = len(detalle_redes)
    cubre_todas = (cubiertas == total)
    red_promedio = (sum(numeros_red) / len(numeros_red)) if numeros_red else None

    if total == 1:
        if cubre_todas:
            resumen = f"🏥 {detalle_redes[0][0]}: {detalle_redes[0][1]}"
        else:
            resumen = f"❌ No cubre {faltantes[0]}"
    else:
        partes = [f"{c} ({r})" for c, r in detalle_redes]
        if cubre_todas:
            resumen = f"🏥 {cubiertas}/{total} cubiertas: " + " · ".join(partes)
        elif cubiertas > 0:
            resumen = f"⚠️ {cubiertas}/{total} cubiertas: " + " · ".join(partes)
        else:
            resumen = f"❌ No cubre ninguna de las {total} clínicas elegidas"

    return {
        'cubiertas': cubiertas,
        'total': total,
        'cubre_todas': cubre_todas,
        'detalle_redes': detalle_redes,
        'faltantes': faltantes,
        'red_promedio': red_promedio,
        'resumen_texto': resumen
    }

def cargar_campanas():
    """Carga las campañas activas desde archivo Excel o retorna campañas por defecto."""
    try:
        return pd.read_excel('campanas.xlsx')
    except Exception:
        return pd.DataFrame({
            'Nombre': ['Campaña ESENCIAL', 'Campaña CONTINUIDAD'],
            'Fecha_Inicio': [datetime(2024, 10, 20), datetime(2024, 10, 20)],
            'Fecha_Fin': [datetime(2027, 12, 31), datetime(2027, 12, 31)],
            'Tipo_Campana': ['General', 'Continuidad'],
            'MSLD': [33, 15], 'AM18': [33, 15],
            'MINT': [25, 15], 'MNAC': [25, 15], 'AM05': [25, 15],
            'AM15': [25, 15], 'AM17': [25, 15]
        })

def calcular_pago_financiado(valor_presente, tasa_anual, num_cuotas):
    """Calcula el pago periódico usando la fórmula financiera equivalente a PAGO()."""
    if num_cuotas == 1:
        return valor_presente
    tasa_mensual = tasa_anual / 12
    if tasa_mensual == 0:
        return valor_presente / num_cuotas
    factor = (1 + tasa_mensual) ** num_cuotas
    return valor_presente * (tasa_mensual * factor) / (factor - 1)

def _rango_etario_tarifario(edad, es_hijo=False):
    """Mapea edad y parentesco a la etiqueta exacta de 'RangoEtario' en tarifario_base.xlsx."""
    if es_hijo:
        if edad <= 17:
            return 'Hijos 0 - 17 años'
        if edad <= 25:
            return 'Hijos 18 - 25 años'
        if edad == 26:
            return 'Hijos 26 años'
    if edad <= 17:
        return '0 - 17 años'
    if edad <= 25:
        return '18 - 25 años'
    if edad <= 70:
        return f'{edad} años'
    if edad <= 75:
        return '71 a 75 años'
    if edad <= 80:
        return '76 a 80 años'
    return '81 años a más'

def obtener_tarifa_base(df_tarifas, plan, edad, es_hijo=False):
    """Obtiene la tarifa base anual según plan, edad y parentesco."""
    if df_tarifas is None:
        return None
    if plan not in df_tarifas.columns:
        st.warning(f"⚠️ El plan {plan} no existe en el tarifario")
        return None

    rango = _rango_etario_tarifario(edad, es_hijo=es_hijo)

    try:
        fila = df_tarifas[df_tarifas['RangoEtario'] == rango]
        if not fila.empty and plan in fila.columns:
            tarifa = fila[plan].values[0]
            return float(tarifa) if pd.notna(tarifa) else None
        return None
    except Exception as e:
        st.error(f"Error al obtener tarifa: {str(e)}")
        return None

def estimar_tarifa_base_recomendador(df_tarifas, plan, edad_titular, num_afiliados, tiene_hijo_menor):
    """
    Calcula la tarifa base anual referencial y su equivalente mensual (Anual / 12) SIN campañas:
- 1 afiliado: tarifa base exacta del titular según edad marcada.
- >1 afiliados CON hijo menor:
  - 2 afiliados: Titular (edad marcada) + 1 Hijo menor (0–17 años).
  - 3+ afiliados: Titular (edad marcada) + 1 adulto de edad similar al titular + hijos menores restantes (0–17 años).
- >1 afiliados SIN hijo menor:
  - Todos los afiliados se estiman con la edad similar a la del titular marcada.
    """
    if df_tarifas is None:
        return None

    tarifa_titular = obtener_tarifa_base(df_tarifas, plan, edad_titular, es_hijo=False)
    if tarifa_titular is None:
        return None

    total_af = max(1, int(num_afiliados))
    dependientes = total_af - 1
    es_estimado_familiar = dependientes > 0
    tiene_menor = (tiene_hijo_menor == "Si")

    if dependientes == 0:
        prima_anual = tarifa_titular
        detalle_composicion = f"1 titular ({edad_titular} años)"
    elif tiene_menor:
        t_hijo = obtener_tarifa_base(df_tarifas, plan, 10, es_hijo=True)
        if t_hijo is None:
            return None
        if dependientes == 1:
            prima_anual = tarifa_titular + t_hijo
            detalle_composicion = f"1 titular ({edad_titular} años) + 1 hijo menor (0–17 años)"
        else:
            num_hijos = dependientes - 1
            prima_anual = (2 * tarifa_titular) + (num_hijos * t_hijo)
            etiqueta_hijos = "1 hijo menor" if num_hijos == 1 else f"{num_hijos} hijos menores"
            detalle_composicion = f"1 titular ({edad_titular} años) + 1 adulto de edad similar ({edad_titular} años) + {etiqueta_hijos} (0–17 años)"
    else:
        prima_anual = total_af * tarifa_titular
        detalle_composicion = f"{total_af} afiliados de edad similar a la marcada ({edad_titular} años)"

    return {
        'prima_anual_base': prima_anual,
        'cuota_mensual_base': prima_anual / 12.0,
        'es_estimado_familiar': es_estimado_familiar,
        'detalle_composicion': detalle_composicion
    }

def enriquecer_y_ordenar_con_criterios(
    ranking_valido,
    df_tarifas,
    df_red_clinicas,
    edad,
    num_afiliados,
    tiene_hijo_menor,
    clinicas_seleccionadas=None,
    presupuesto_mensual=0.0
):
    """
    Aplica las capas determinísticas sobre el ranking ML (sin alterar los porcentajes de afinidad):
1. Cobertura de clínica(s) preferida(s) desde 'Red de Cobertura_Clinicas.xlsx'.
2. Tarifa base referencial (sin campañas) y filtro opcional de presupuesto desde 'tarifario_base.xlsx'.
    """
    clinicas_seleccionadas = clinicas_seleccionadas or []

    items = []
    for plan_cod, score in ranking_valido:
        tarifa_info = estimar_tarifa_base_recomendador(
            df_tarifas, plan_cod, edad, num_afiliados, tiene_hijo_menor
        )
        clin_info = evaluar_cobertura_clinicas(plan_cod, clinicas_seleccionadas, df_red_clinicas)
        items.append({
            'plan': plan_cod,
            'afinidad': score,
            'prima_anual_base': tarifa_info['prima_anual_base'] if tarifa_info else None,
            'cuota_mensual_base': tarifa_info['cuota_mensual_base'] if tarifa_info else None,
            'es_estimado_familiar': tarifa_info['es_estimado_familiar'] if tarifa_info else False,
            'detalle_composicion': tarifa_info['detalle_composicion'] if tarifa_info else '',
            'clinicas_cubiertas': clin_info['cubiertas'],
            'clinicas_total': clin_info['total'],
            'cubre_todas_clinicas': clin_info['cubre_todas'],
            'red_promedio': clin_info['red_promedio'],
            'cobertura_texto': clin_info['resumen_texto'],
            'clinicas_faltantes': clin_info['faltantes'],
            'es_menor_red': False,
        })

    plan_ml_top1 = items[0] if items else None
    meta = {
        'plan_ml_top1': plan_ml_top1,
        'hubo_filtro_clinica': False,
        'ninguno_cubre_todas': False,
        'planes_descartados_clinica': [],
        'hubo_ajuste_presupuesto': False,
        'ninguno_en_presupuesto': False,
        'plan_post_clinica_top1': plan_ml_top1,
    }

    if clinicas_seleccionadas and df_red_clinicas is not None:
        con_todas = [x for x in items if x['cubre_todas_clinicas']]
        descartados = [x['plan'] for x in items if not x['cubre_todas_clinicas']]
        if con_todas:
            pool = con_todas
            meta['planes_descartados_clinica'] = descartados
            if plan_ml_top1 and pool[0]['plan'] != plan_ml_top1['plan']:
                meta['hubo_filtro_clinica'] = True
        else:
            pool = sorted(items, key=lambda d: (-d['clinicas_cubiertas'], -d['afinidad']))
            meta['ninguno_cubre_todas'] = True
            if plan_ml_top1 and pool[0]['plan'] != plan_ml_top1['plan']:
                meta['hubo_filtro_clinica'] = True
    else:
        pool = list(items)

    meta['plan_post_clinica_top1'] = pool[0] if pool else None

    if presupuesto_mensual and presupuesto_mensual > 0 and any(x['cuota_mensual_base'] is not None for x in pool):
        dentro = [
            x for x in pool
            if x['cuota_mensual_base'] is not None and x['cuota_mensual_base'] <= presupuesto_mensual
        ]
        fuera = sorted(
            [x for x in pool if x['cuota_mensual_base'] is not None and x['cuota_mensual_base'] > presupuesto_mensual],
            key=lambda d: (d['cuota_mensual_base'] - presupuesto_mensual, -d['afinidad'])
        )
        sin_tarifa = [x for x in pool if x['cuota_mensual_base'] is None]
        ordenado = dentro + fuera + sin_tarifa
        meta['ninguno_en_presupuesto'] = (len(dentro) == 0)
        if ordenado and meta['plan_post_clinica_top1'] and ordenado[0]['plan'] != meta['plan_post_clinica_top1']['plan']:
            meta['hubo_ajuste_presupuesto'] = True
    else:
        ordenado = list(pool)

    cuota_top1 = ordenado[0]['cuota_mensual_base'] if ordenado else None
    plan_top1_nombre = ordenado[0]['plan'] if ordenado else ""

    for idx, item in enumerate(ordenado):
        cuota = item['cuota_mensual_base']
        if cuota is None:
            item['dif_vs_top1'] = None
            item['etiqueta_precio'] = "Tarifa base no disponible"
            item['en_presupuesto'] = None
            continue

        item['dif_vs_top1'] = (cuota - cuota_top1) if cuota_top1 is not None else 0.0

        if presupuesto_mensual and presupuesto_mensual > 0:
            if cuota <= presupuesto_mensual:
                holgura = presupuesto_mensual - cuota
                item['en_presupuesto'] = True
                item['etiqueta_precio'] = f"✅ Dentro de presupuesto (margen: S/ {holgura:,.2f}/mes)"
            else:
                exceso = cuota - presupuesto_mensual
                item['en_presupuesto'] = False
                item['etiqueta_precio'] = f"⬆️ +S/ {exceso:,.2f}/mes sobre presupuesto"
        else:
            item['en_presupuesto'] = None
            if idx == 0:
                item['etiqueta_precio'] = "Referencia base principal"
            else:
                dif = item['dif_vs_top1']
                signo = "+" if dif >= 0 else "-"
                item['etiqueta_precio'] = f"{signo}S/ {abs(dif):,.2f}/mes frente a {plan_top1_nombre}"

    meta['hay_diferencia_red'] = False
    meta['planes_menor_red'] = []
    if clinicas_seleccionadas and df_red_clinicas is not None and ordenado:
        max_cubiertas = max(x['clinicas_cubiertas'] for x in ordenado)
        comparables = [
            x for x in ordenado
            if x['clinicas_cubiertas'] == max_cubiertas and x['red_promedio'] is not None
        ]
        if len(comparables) >= 2:
            redes_vals = [x['red_promedio'] for x in comparables]
            min_red = min(redes_vals)
            max_red = max(redes_vals)
            if min_red < max_red:
                meta['hay_diferencia_red'] = True
                for x in comparables:
                    if abs(x['red_promedio'] - min_red) < 1e-9:
                        x['es_menor_red'] = True
                        meta['planes_menor_red'].append(x['plan'])

    return ordenado, meta

def aplicar_descuento_campana(df_campanas, plan, tarifa_base, tiene_continuidad):
    """Aplica descuento de campaña vigente según continuidad."""
    if df_campanas is None or df_campanas.empty:
        return tarifa_base, 0, None

    fecha_actual = datetime.now()
    tipo_campana = 'Continuidad' if tiene_continuidad == "Sí" else 'General'

    campanas_vigentes = df_campanas[
        (df_campanas['Fecha_Inicio'] <= fecha_actual) &
        (df_campanas['Fecha_Fin'] >= fecha_actual) &
        (df_campanas['Tipo_Campana'] == tipo_campana)
    ]

    if campanas_vigentes.empty and tipo_campana == 'Continuidad':
        campanas_vigentes = df_campanas[
            (df_campanas['Fecha_Inicio'] <= fecha_actual) &
            (df_campanas['Fecha_Fin'] >= fecha_actual) &
            (df_campanas['Tipo_Campana'] == 'General')
        ]

    if campanas_vigentes.empty:
        return tarifa_base, 0, None

    campana = campanas_vigentes.iloc[0]
    if plan in campana and pd.notna(campana[plan]):
        descuento_pct = float(campana[plan])
        tarifa_con_descuento = tarifa_base * (1 - descuento_pct / 100)
        return tarifa_con_descuento, descuento_pct, campana['Nombre']

    return tarifa_base, 0, campana['Nombre']

def buscar_archivo_cartilla():
    """Localiza el PDF de la cartilla comparativa (con guiones bajos o espacios)."""
    candidatos = [
        "Cartilla_Comparativa_Seguros_Integrales_2024.pdf",
        "Cartilla Comparativa Seguros Integrales_2024.pdf"
    ]
    for ruta in candidatos:
        if os.path.exists(ruta):
            return ruta
    return None

def mostrar_pdf(archivo_pdf):
    """Muestra un PDF embebido en Streamlit."""
    if not archivo_pdf or not os.path.exists(archivo_pdf):
        st.warning("La cartilla comparativa en PDF no está disponible.")
        return False
    try:
        with open(archivo_pdf, "rb") as f:
            base64_pdf = base64.b64encode(f.read()).decode('utf-8')
        pdf_display = f"<embed src='data:application/pdf;base64,{base64_pdf}' width='100%' height='600' type='application/pdf'>"
        st.markdown(pdf_display, unsafe_allow_html=True)
        return True
    except Exception as e:
        st.error(f"Error al cargar el PDF: {str(e)}")
        return False

def crear_boton_descarga_pdf(archivo_pdf):
    """Crea un botón para descargar la cartilla PDF."""
    if not archivo_pdf or not os.path.exists(archivo_pdf):
        return False
    try:
        with open(archivo_pdf, "rb") as pdf_file:
            PDFbyte = pdf_file.read()
        st.download_button(
            label="📄 Descargar Cartilla Comparativa",
            data=PDFbyte,
            file_name="Cartilla_Comparativa_Seguros_Integrales.pdf",
            mime='application/octet-stream',
            help="Haz clic para descargar la cartilla comparativa completa"
        )
        return True
    except Exception:
        return False

# ==================== HEADER ====================

if os.path.exists("pacifico.png"):
    st.image("pacifico.png", width=200)
else:
    st.markdown(
        "<div style='text-align:center; background-color:#00BFFF; color:white; padding:20px; border-radius:10px; margin-bottom:20px;'><h2>🏥 PACÍFICO SEGUROS</h2></div>",
        unsafe_allow_html=True
    )

st.title("Sistema de recomendación productos integrales")

df_tarifas = cargar_tarifas()
df_red_clinicas = cargar_red_clinicas()
df_campanas = cargar_campanas()

# ==================== MENÚ DE NAVEGACIÓN ====================

st.sidebar.markdown(f"👤 **Asesor:** `{st.session_state.usuario_actual}`")
if st.sidebar.button("Cerrar sesión"):
    st.session_state.usuario_actual = None
    st.rerun()

menu = st.sidebar.radio(
    "📋 Menú Principal",
    ["🎯 Recomendador de Plan", "💰 Calculadora de Tarifas", "📊 Campañas Vigentes", "📚 Recursos", "📈 Métricas de Uso"]
)

# ==================== MÓDULO 1: RECOMENDADOR DE PLAN ====================

if menu == "🎯 Recomendador de Plan":
    st.sidebar.header("Información del Cliente")

    tiene_continuidad = st.sidebar.selectbox(
        "¿Cuenta con continuidad?",
        ["No", "Sí"],
        index=0 if st.session_state.tiene_continuidad == "No" else 1,
        help="La continuidad indica si el cliente viene de otro seguro de salud"
    )
    st.session_state.tiene_continuidad = tiene_continuidad

    if tiene_continuidad == "Sí":
        st.sidebar.success("✅ Con continuidad: Sin restricción de edad")
    else:
        st.sidebar.warning("⚠️ Sin continuidad: Aplican restricciones de edad")

    Edad = st.sidebar.slider(
        "Edad del Titular", min_value=18, max_value=90, step=1, value=st.session_state.edad_titular
    )
    st.session_state.edad_titular = Edad

    Numero_dependientes = st.sidebar.slider(
        "Número de afiliados", min_value=1, max_value=10, step=1, value=st.session_state.numero_afiliados
    )
    st.session_state.numero_afiliados = Numero_dependientes

    distrito_mapping_especial = {
        "Cercado de Lima": "LIMA",
        "Otro Distrito Lima": "LIMA"
    }

    Distrito_display = st.sidebar.selectbox(
        "Selecciona el distrito (Lima / Callao)",
        DISTRITOS_LIMA_UI,
        index=DISTRITOS_LIMA_UI.index(st.session_state.distrito_cliente)
        if st.session_state.distrito_cliente in DISTRITOS_LIMA_UI else 0
    )
    st.session_state.distrito_cliente = Distrito_display
    Distrito = distrito_mapping_especial.get(Distrito_display, normalizar_texto(Distrito_display))

    Sexo = st.sidebar.selectbox(
        "Sexo",
        ["Masculino", "Femenino"],
        index=0 if st.session_state.sexo_cliente == "Masculino" else 1
    )
    st.session_state.sexo_cliente = Sexo

    Tiene_Hijo_Menor = st.sidebar.selectbox("¿Incluye hijo menor de edad?", ["No", "Si"])

    st.sidebar.markdown("---")
    st.sidebar.subheader("🏥 Criterios Opcionales de Desempate")

    clinicas_seleccionadas = []
    if df_red_clinicas is not None:
        lista_clinicas = sorted(df_red_clinicas['Clinica'].unique().tolist())
        default_clin = [c for c in st.session_state.clinicas_preferidas if c in lista_clinicas]
        clinicas_seleccionadas = st.sidebar.multiselect(
            "Clínica(s) de preferencia",
            options=lista_clinicas,
            default=default_clin,
            placeholder="Opcional: escribe para buscar clínica...",
            help="Filtra automáticamente los planes que cubren las clínicas donde el cliente desea atenderse y muestra su nivel de Red (1 a 8)."
        )
        st.session_state.clinicas_preferidas = clinicas_seleccionadas
    else:
        st.sidebar.caption("ℹ️ Sube 'Red de Cobertura_Clinicas.xlsx' al repositorio para activar el filtro por clínica.")

    presupuesto_mensual = st.sidebar.number_input(
        "Presupuesto mensual base máx. (S/)",
        min_value=0.0,
        max_value=50000.0,
        value=float(st.session_state.presupuesto_mensual),
        step=50.0,
        help="Opcional. Déjalo en 0 para ordenar solo por afinidad ML. Se compara contra la tarifa mensual base (Prima anual base ÷ 12, sin descuentos de campaña)."
    )
    st.session_state.presupuesto_mensual = presupuesto_mensual

    if st.sidebar.button("Generar Recomendación", type="primary"):
        with st.spinner('🔍 Analizando perfil del cliente con modelo predictivo...'):
            if tiene_continuidad == "No" and Edad > 65:
                st.error("⚠️ Sin continuidad, la edad máxima permitida para todos los planes integrales es 65 años.")
                st.warning("💡 Verifica si el cliente cuenta con continuidad de otro seguro de salud para habilitar la cotización.")
            else:
                ranking_valido, hubo_ajuste_edad = obtener_ranking_ml(
                    Edad, Numero_dependientes, Tiene_Hijo_Menor, Sexo, Distrito, tiene_continuidad
                )

                ranking_final, meta = enriquecer_y_ordenar_con_criterios(
                    ranking_valido,
                    df_tarifas,
                    df_red_clinicas,
                    Edad,
                    Numero_dependientes,
                    Tiene_Hijo_Menor,
                    clinicas_seleccionadas=clinicas_seleccionadas,
                    presupuesto_mensual=presupuesto_mensual
                )

                op1 = ranking_final[0]
                op2 = ranking_final[1] if len(ranking_final) > 1 else None
                op3 = ranking_final[2] if len(ranking_final) > 2 else None

                plan = op1['plan']
                score_1 = op1['afinidad']

                if hubo_ajuste_edad:
                    st.warning(
                        f"⚠️ Por restricción normativa sin continuidad ({Edad} años), se descartaron planes con tope de 60 años y se ajustó la sugerencia."
                    )

                if clinicas_seleccionadas and df_red_clinicas is not None:
                    if meta['ninguno_cubre_todas']:
                        st.warning(
                            "⚠️ Ningún plan válido cubre simultáneamente todas las clínicas seleccionadas. "
                            f"Se priorizó **{plan}** por cubrir la mayor cantidad ({op1['clinicas_cubiertas']}/{op1['clinicas_total']})."
                        )
                    elif meta['planes_descartados_clinica']:
                        descartados_txt = ", ".join(meta['planes_descartados_clinica'])
                        st.info(
                            f"🏥 **Filtro de Red de Clínicas activo:** Se descartaron los planes sin cobertura para tu selección ({descartados_txt}). "
                            f"Quedan **{len(ranking_final)} plan(es)** que cubren el 100% de las clínicas elegidas."
                        )

                if presupuesto_mensual > 0:
                    if meta['ninguno_en_presupuesto']:
                        st.warning(
                            f"⚠️ Ningún plan elegible calza en S/ {presupuesto_mensual:,.2f}/mes (tarifa base). Se priorizó **{plan}**, la opción más cercana al presupuesto."
                        )
                    elif meta['hubo_ajuste_presupuesto'] and meta['plan_post_clinica_top1'] is not None:
                        orig = meta['plan_post_clinica_top1']
                        cuota_orig_txt = f" (S/ {orig['cuota_mensual_base']:,.2f}/mes)" if orig['cuota_mensual_base'] is not None else ""
                        st.info(
                            f"💵 **Desempate por presupuesto (S/ {presupuesto_mensual:,.2f}/mes):** Se priorizó **{plan}** por encajar en el monto indicado. "
                            f"Sin límite de presupuesto, la 1ra opción elegible era **{orig['plan']}**{cuota_orig_txt}."
                        )

                st.session_state.plan_recomendado = plan
                st.session_state.recomendacion_generada = True

                clin_log = ", ".join(clinicas_seleccionadas) if clinicas_seleccionadas else "Ninguna"
                pres_log = f"S/ {presupuesto_mensual:,.0f}" if presupuesto_mensual > 0 else "Sin tope"
                registrar_evento(
                    st.session_state.usuario_actual,
                    "GENERAR_RECOMENDACION",
                    f"Plan: {plan} ({score_1*100:.1f}%) | Edad: {Edad} | Distrito: {Distrito} | Cont: {tiene_continuidad} | Clínicas: {clin_log} | Presup: {pres_log}"
                )

                st.success("✅ Recomendación generada exitosamente")

                sufijo_ref = " (est. familiar)" if op1['es_estimado_familiar'] else ""
                bloque_precio_1 = ""
                if op1['cuota_mensual_base'] is not None:
                    bloque_precio_1 = (
                        f"<p style='text-align:center; color:#004d66; font-size:18px; margin:8px 0 4px 0;'>"
                        f"Tarifa mensual base ref.{sufijo_ref}: <strong>S/ {op1['cuota_mensual_base']:,.2f}/mes</strong> "
                        f"<span style='font-size:13px; color:#555;'>(Anual base: S/ {op1['prima_anual_base']:,.2f})</span>"
                        f"</p>"
                        f"<p style='text-align:center; color:#0c5460; font-size:13px; margin:0;'>"
                        f"{op1['etiqueta_precio']}"
                        f"</p>"
                    )
                badge_red_1 = (
                    " <span style='background-color:#d4edda; color:#155724; padding:2px 8px; border-radius:6px; font-weight:bold; font-size:12px; margin-left:6px;'>⭐ Menor Red (menor copago)</span>"
                    if op1.get('es_menor_red') else ""
                )
                bloque_clinica_1 = ""
                if op1['cobertura_texto']:
                    bloque_clinica_1 = (
                        f"<p style='text-align:center; color:#1b4f72; font-size:13px; margin:8px 0 0 0; "
                        f"background-color:#d4effc; padding:6px 12px; border-radius:8px; display:inline-block;'>"
                        f"{op1['cobertura_texto']}{badge_red_1}"
                        f"</p>"
                    )

                html_card_1 = (
                    f"<div style='background-color:#e6f7ff; padding:26px; border-radius:15px; margin-bottom:20px; border:3px solid #00BFFF; text-align:center;'>"
                    f"<h1 style='text-align:center; color:#00BFFF; font-weight:bold; text-shadow: 2px 2px 4px #aaa; margin-bottom:4px;'>"
                    f"🎯 PLAN RECOMENDADO: {plan}"
                    f"</h1>"
                    f"<p style='text-align:center; color:#4a5568; font-size:14px; margin:0 0 8px 0;'>"
                    f"{NOMBRES_COMERCIALES_PLAN.get(plan, plan)}"
                    f"</p>"
                    f"<p style='text-align:center; color:#0080ff; font-size:16px; margin:6px 0;'>"
                    f"Índice de afinidad estimado para este perfil: <strong>{score_1*100:.1f}%</strong>"
                    f"</p>"
                    f"{bloque_precio_1}"
                    f"{bloque_clinica_1}"
                    f"</div>"
                )
                st.markdown(html_card_1, unsafe_allow_html=True)

                if op2 or op3:
                    st.markdown("### 🔄 Opciones Alternativas")
                    col1, col2 = st.columns(2)

                    if op2:
                        precio_2 = ""
                        if op2['cuota_mensual_base'] is not None:
                            precio_2 = (
                                f"<p style='text-align:center; color:#004d66; font-size:15px; margin:6px 0 2px 0;'>"
                                f"<strong>S/ {op2['cuota_mensual_base']:,.2f}/mes</strong> "
                                f"<span style='font-size:12px; color:#666;'>(base ref.)</span>"
                                f"</p>"
                                f"<p style='text-align:center; color:#2c5282; font-size:12px; margin:0;'>"
                                f"{op2['etiqueta_precio']}"
                                f"</p>"
                            )
                        badge_red_2 = (
                            "<br><span style='background-color:#d4edda; color:#155724; padding:2px 8px; border-radius:6px; font-weight:bold; font-size:11px; display:inline-block; margin-top:4px;'>⭐ Menor Red (menor copago)</span>"
                            if op2.get('es_menor_red') else ""
                        )
                        clin_2 = ""
                        if op2['cobertura_texto']:
                            clin_2 = f"<p style='text-align:center; color:#1b4f72; font-size:12px; margin:6px 0 0 0;'>{op2['cobertura_texto']}{badge_red_2}</p>"

                        html_card_2 = (
                            f"<div style='background-color:#f0f8ff; padding:20px; border-radius:12px; border:2px solid #87CEEB; min-height:215px; display:flex; flex-direction:column; justify-content:center;'>"
                            f"<h3 style='text-align:center; color:#4682B4; margin-bottom:6px; font-size:17px;'>Segunda Opción</h3>"
                            f"<h2 style='text-align:center; color:#00BFFF; font-weight:bold; font-size:24px; line-height:1.2; padding:0 10px; margin:0;'>"
                            f"{op2['plan']}"
                            f"</h2>"
                            f"<p style='text-align:center; color:#666; font-size:12px; margin:2px 0 4px 0;'>{NOMBRES_COMERCIALES_PLAN.get(op2['plan'], op2['plan'])}</p>"
                            f"<p style='text-align:center; color:#555; font-size:14px; margin:4px 0 2px 0;'>"
                            f"Afinidad: <strong>{op2['afinidad']*100:.1f}%</strong>"
                            f"</p>"
                            f"{precio_2}"
                            f"{clin_2}"
                            f"</div>"
                        )
                        with col1:
                            st.markdown(html_card_2, unsafe_allow_html=True)

                    if op3:
                        precio_3 = ""
                        if op3['cuota_mensual_base'] is not None:
                            precio_3 = (
                                f"<p style='text-align:center; color:#004d66; font-size:14px; margin:6px 0 2px 0;'>"
                                f"<strong>S/ {op3['cuota_mensual_base']:,.2f}/mes</strong> "
                                f"<span style='font-size:12px; color:#666;'>(base ref.)</span>"
                                f"</p>"
                                f"<p style='text-align:center; color:#4a5568; font-size:12px; margin:0;'>"
                                f"{op3['etiqueta_precio']}"
                                f"</p>"
                            )
                        badge_red_3 = (
                            "<br><span style='background-color:#d4edda; color:#155724; padding:2px 8px; border-radius:6px; font-weight:bold; font-size:11px; display:inline-block; margin-top:4px;'>⭐ Menor Red (menor copago)</span>"
                            if op3.get('es_menor_red') else ""
                        )
                        clin_3 = ""
                        if op3['cobertura_texto']:
                            clin_3 = f"<p style='text-align:center; color:#1b4f72; font-size:12px; margin:6px 0 0 0;'>{op3['cobertura_texto']}{badge_red_3}</p>"

                        html_card_3 = (
                            f"<div style='background-color:#f8f9fa; padding:18px; border-radius:10px; border:1px solid #B0C4DE; min-height:215px; display:flex; flex-direction:column; justify-content:center;'>"
                            f"<h4 style='text-align:center; color:#708090; margin-bottom:6px; font-size:16px;'>Tercera Opción</h4>"
                            f"<h3 style='text-align:center; color:#4682B4; font-weight:bold; font-size:21px; line-height:1.2; padding:0 10px; margin:0;'>"
                            f"{op3['plan']}"
                            f"</h3>"
                            f"<p style='text-align:center; color:#777; font-size:12px; margin:2px 0 4px 0;'>{NOMBRES_COMERCIALES_PLAN.get(op3['plan'], op3['plan'])}</p>"
                            f"<p style='text-align:center; color:#666; font-size:13px; margin:4px 0 2px 0;'>"
                            f"Afinidad: <strong>{op3['afinidad']*100:.1f}%</strong>"
                            f"</p>"
                            f"{precio_3}"
                            f"{clin_3}"
                            f"</div>"
                        )
                        with col2:
                            st.markdown(html_card_3, unsafe_allow_html=True)

                if meta.get('hay_diferencia_red') and meta.get('planes_menor_red'):
                    planes_red_txt = ", ".join(meta['planes_menor_red'])
                    st.info(
                        f"⭐ **Ventaja de copago por nivel de Red:** Entre los planes elegibles para tu selección de clínicas, "
                        f"**{planes_red_txt}** ofrece(n) el nivel de Red más bajo (menor copago por atención)."
                    )

                supuesto_txt = op1.get('detalle_composicion', f"{Numero_dependientes} afiliado(s)")
                st.warning(
                    f"⚠️ **Aviso referencial de tarifa base:** Los montos mostrados son únicamente una **tarifa base referencial** "
                    f"(sin descuentos de campaña ni financiamiento) calculada en función a la edad marcada (**{supuesto_txt}**). "
                    f"**No representan el precio real final**: si se incluye a un asegurado mayor (ej. padres) o de edad distinta, "
                    f"el costo real variará. Confirma las edades exactas y campañas vigentes en la **Calculadora de Tarifas**."
                )

                with st.expander("📊 Ver comparativa completa de planes elegibles (afinidad, tarifa base y red de clínicas)"):
                    filas_comp = []
                    for item in ranking_final:
                        fila = {
                            'Plan': item['plan'],
                            'Nombre Comercial': NOMBRES_COMERCIALES_PLAN.get(item['plan'], item['plan']),
                            'Afinidad ML': f"{item['afinidad']*100:.1f}%",
                            'Prima Anual Base': f"S/ {item['prima_anual_base']:,.2f}" if item['prima_anual_base'] is not None else "N/D",
                            'Ref. Mensual Base (÷12)': f"S/ {item['cuota_mensual_base']:,.2f}" if item['cuota_mensual_base'] is not None else "N/D",
                            'Diferencia / Estado': item['etiqueta_precio']
                        }
                        if clinicas_seleccionadas:
                            etq_red = item['cobertura_texto']
                            if item.get('es_menor_red'):
                                etq_red += " · ⭐ Menor Red"
                            fila['Cobertura Clínica(s)'] = etq_red
                        filas_comp.append(fila)
                    st.dataframe(pd.DataFrame(filas_comp), use_container_width=True, hide_index=True)

                st.markdown("---")
                st.markdown("### 📋 Detalles de la Recomendación")
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.info(f"**Cliente:** {Sexo}, {Edad} años")
                with col2:
                    st.info(f"**Afiliados:** {Numero_dependientes} persona(s)")
                with col3:
                    st.info(f"**Distrito:** {Distrito_display}")
                with col4:
                    continuidad_icon = "✅" if tiene_continuidad == "Sí" else "❌"
                    st.info(f"**Continuidad:** {continuidad_icon} {tiene_continuidad}")

                st.markdown(
                    "<div style='background-color:#d1ecf1; padding:20px; border-radius:10px; border-left:5px solid #0c5460; margin:20px 0;'>"
                    "<h4 style='color:#0c5460; margin-bottom:10px;'>💰 ¿Listo para cotizar?</h4>"
                    "<p style='color:#0c5460; margin:0;'>Los datos del cliente ya están cargados. Ve a la <strong>Calculadora de Tarifas</strong> para aplicar campañas vigentes, edades exactas y fraccionamiento.</p>"
                    "</div>",
                    unsafe_allow_html=True
                )

                st.markdown("### 🎯 Siguiente Paso")
                st.markdown(
                    "<div style='text-align:center; margin:30px 0; padding:20px; background-color:#f0f8ff; border-radius:10px;'>"
                    "<p style='font-size:18px; margin-bottom:20px; color:#333;'>No olvides registrar esta gestión</p>"
                    "<a href='https://pacificocia-my.sharepoint.com/:f:/g/personal/mcamino_pacifico_com_pe/EoKRHieZhB9LkpJa6tCqClYBrvHnM6LK_nUkumbFrnALug?e=utUJBJ' target='_blank'>"
                    "<button style='background-color:#28a745; color:white; padding:15px 30px; font-size:18px; border:none; border-radius:10px; cursor:pointer; box-shadow:0 4px 8px rgba(40,167,69,0.3);'>📝 Registrar Gestión</button>"
                    "</a></div>",
                    unsafe_allow_html=True
                )
    else:
        st.markdown("### 👋 Bienvenido al Sistema de Recomendación")
        st.write("Este sistema utiliza Machine Learning calibrado sobre la cartera de Lima Metropolitana y Callao, complementado con la red de clínicas y el tarifario base para diferenciar los planes sugeridos.")

        st.markdown("#### 📋 Instrucciones:")
        st.write("""
1. **Completa la información** del cliente en el panel lateral
2. **Indica si tiene continuidad** (viene de otro seguro)
3. *(Opcional)* **Selecciona una o más clínicas de preferencia** para filtrar automáticamente los planes que la cubren y ver su nivel de Red
4. *(Opcional)* **Ingresa un presupuesto mensual base** si el cliente mencionó un tope de pago
5. **Haz clic en 'Generar Recomendación'** para obtener la terna sugerida con su diferencia de tarifa base
6. **Ve a la Calculadora de Tarifas** para cotizar con edades exactas y campañas vigentes
        """)

        st.markdown("#### ℹ️ Sobre la Continuidad:")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Con Continuidad (Sí):**
- ✅ Sin restricción de edad
- ✅ Descuentos especiales en Calculadora de Tarifas
- ✅ Más opciones de planes
            """)
        with col2:
            st.markdown("""
            **Sin Continuidad (No):**
- ⚠️ Edad máxima 65 años (MSLD, MINT, MNAC, AM05)
- ⚠️ Edad máxima 60 años (AM18, AM17, AM15)
- 📊 Condiciones estándar de ingreso
            """)

# ==================== MÓDULO 2: CALCULADORA DE TARIFAS ====================

elif menu == "💰 Calculadora de Tarifas":
    st.header("💰 Calculadora de Tarifas")

    if df_tarifas is None:
        st.error("⚠️ No se pudo cargar el archivo de tarifas. Verifica que 'tarifario_base.xlsx' esté en la carpeta correcta.")
    else:
        if st.session_state.recomendacion_generada:
            st.success("✅ Datos cargados desde la recomendación anterior")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.info(f"**Plan:** {st.session_state.plan_recomendado}")
            with col2:
                st.info(f"**Edad Titular:** {st.session_state.edad_titular} años")
            with col3:
                st.info(f"**Afiliados:** {st.session_state.numero_afiliados}")

            if st.button("🔄 Empezar cotización nueva", help="Limpia los datos pre-cargados"):
                st.session_state.recomendacion_generada = False
                st.session_state.plan_recomendado = None
                st.rerun()

        st.markdown("### 📝 Datos de la Cotización")

        planes_disponibles = [col for col in df_tarifas.columns if col != 'RangoEtario']

        if st.session_state.recomendacion_generada and st.session_state.plan_recomendado in planes_disponibles:
            index_default = planes_disponibles.index(st.session_state.plan_recomendado)
        else:
            index_default = 0

        plan_seleccionado = st.selectbox("Plan de Seguro", planes_disponibles, index=index_default)

        col1, col2 = st.columns(2)
        with col1:
            num_cuotas = st.selectbox("Número de Cuotas", [1, 4, 6, 10, 12], index=4)
        with col2:
            tipo_financiamiento = st.selectbox("Tipo de Financiamiento", ["Sin Interés (0%)", "Con Interés (4%)"])
            tasa_interes = 0.0 if tipo_financiamiento == "Sin Interés (0%)" else 0.04

        st.markdown("---")
        st.markdown("### 👥 Asegurados")

        num_asegurados_default = st.session_state.numero_afiliados if st.session_state.recomendacion_generada else 1
        num_asegurados = st.number_input("Número de asegurados", min_value=1, max_value=10, value=num_asegurados_default)

        asegurados = []
        total_prima = 0

        for i in range(num_asegurados):
            st.markdown(f"#### Asegurado {i+1}")
            col1, col2 = st.columns(2)

            with col1:
                if i == 0:
                    st.text_input("Relación de parentesco", value="Titular", disabled=True, key=f"rel_{i}")
                    relacion = "Titular"
                else:
                    relacion = st.selectbox("Relación de parentesco", ["Hijo", "Cónyuge", "Otro"], key=f"rel_{i}")

            with col2:
                if i == 0 and st.session_state.recomendacion_generada:
                    edad_default = st.session_state.edad_titular
                else:
                    edad_default = 30 if i == 0 else 5

                edad = st.number_input("Edad", min_value=0, max_value=100, value=edad_default, key=f"edad_{i}")

            if i == 0 and st.session_state.tiene_continuidad == "No":
                es_valido, mensaje_error = validar_edad_sin_continuidad(plan_seleccionado, edad)
                if not es_valido:
                    st.error(mensaje_error)
                    st.warning("⚠️ Considera cambiar el plan o verificar si el cliente tiene continuidad")

            es_hijo = (relacion == "Hijo")
            tarifa_base = obtener_tarifa_base(df_tarifas, plan_seleccionado, edad, es_hijo)

            if tarifa_base:
                tarifa_desc, desc_pct, campana = aplicar_descuento_campana(
                    df_campanas, plan_seleccionado, tarifa_base, st.session_state.tiene_continuidad
                )

                asegurados.append({
                    'relacion': relacion,
                    'edad': edad,
                    'tarifa_base': tarifa_base,
                    'descuento_pct': desc_pct,
                    'tarifa_final': tarifa_desc,
                    'campana': campana
                })

                total_prima += tarifa_desc

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Prima Base", f"S/ {tarifa_base:,.2f}")
                with c2:
                    if desc_pct > 0:
                        st.metric("Descuento", f"{desc_pct}%", help=f"Campaña: {campana}")
                    else:
                        st.metric("Descuento", "0%")
                with c3:
                    st.metric("Prima Final", f"S/ {tarifa_desc:,.2f}")
            else:
                st.warning(f"⚠️ No se encontró tarifa para la edad {edad} en el plan {plan_seleccionado}")

            st.markdown("---")

        if total_prima > 0:
            st.markdown("### 💳 Resumen de Cotización")

            cuota_mensual = calcular_pago_financiado(total_prima, tasa_interes, num_cuotas)
            total_financiado = cuota_mensual * num_cuotas
            costo_financiamiento = total_financiado - total_prima

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Prima Total Anual", f"S/ {total_prima:,.2f}")
            with col2:
                st.metric("Número de Cuotas", num_cuotas)
            with col3:
                st.metric("Cuota Mensual", f"S/ {cuota_mensual:,.2f}")
            with col4:
                st.metric("Costo Financiamiento", f"S/ {costo_financiamiento:,.2f}")

            if asegurados[0]['descuento_pct'] > 0:
                campana_aplicada = asegurados[0]['campana']
                tipo_campana = "Continuidad" if st.session_state.tiene_continuidad == "Sí" else "General"
                ahorro = sum([a['tarifa_base'] for a in asegurados]) - total_prima
                st.info(f"🎉 **Campaña aplicada:** {campana_aplicada} ({tipo_campana}) - Ahorro: S/ {ahorro:,.2f}")

            st.markdown("#### 📊 Detalle por Asegurado")
            df_resumen = pd.DataFrame(asegurados)
            df_resumen['tarifa_base'] = df_resumen['tarifa_base'].apply(lambda x: f"S/ {x:,.2f}")
            df_resumen['descuento_pct'] = df_resumen['descuento_pct'].apply(lambda x: f"{x}%")
            df_resumen['tarifa_final'] = df_resumen['tarifa_final'].apply(lambda x: f"S/ {x:,.2f}")
            df_resumen = df_resumen[['relacion', 'edad', 'tarifa_base', 'descuento_pct', 'tarifa_final']]
            df_resumen.columns = ['Relación', 'Edad', 'Prima Base', 'Descuento', 'Prima Final']
            st.dataframe(df_resumen, use_container_width=True)

            if num_cuotas > 1:
                st.markdown("#### 📅 Plan de Pagos")
                with st.expander("Ver detalle de cuotas"):
                    pagos_data = []
                    saldo = total_prima
                    for idx_c in range(num_cuotas):
                        interes = saldo * (tasa_interes / 12) if tasa_interes > 0 else 0
                        capital = cuota_mensual - interes
                        saldo -= capital
                        pagos_data.append({
                            'Cuota': idx_c + 1,
                            'Pago': f"S/ {cuota_mensual:,.2f}",
                            'Capital': f"S/ {capital:,.2f}",
                            'Interés': f"S/ {interes:,.2f}",
                            'Saldo': f"S/ {max(0, saldo):,.2f}"
                        })
                    st.dataframe(pd.DataFrame(pagos_data), use_container_width=True)

            st.markdown("### 📄 Generar Propuesta")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("📥 Descargar Propuesta en PDF", type="primary"):
                    registrar_evento(
                        st.session_state.usuario_actual,
                        "DESCARGA_PROPUESTA",
                        f"Plan: {plan_seleccionado} | Prima: S/ {total_prima:,.2f} | Asegurados: {num_asegurados}"
                    )
                    st.info("🚧 Funcionalidad en desarrollo. Próximamente podrás descargar la propuesta en formato PDF.")
            with col2:
                if st.button("📧 Enviar por Email"):
                    registrar_evento(
                        st.session_state.usuario_actual,
                        "ENVIO_EMAIL",
                        f"Plan: {plan_seleccionado} | Prima: S/ {total_prima:,.2f} | Asegurados: {num_asegurados}"
                    )
                    st.info("🚧 Funcionalidad en desarrollo. Próximamente podrás enviar la propuesta por correo.")

# ==================== MÓDULO 3: CAMPAÑAS VIGENTES ====================

elif menu == "📊 Campañas Vigentes":
    st.header("📊 Campañas y Descuentos Vigentes")

    if df_campanas is not None and not df_campanas.empty:
        fecha_actual = datetime.now()
        campanas_vigentes = df_campanas[
            (df_campanas['Fecha_Inicio'] <= fecha_actual) &
            (df_campanas['Fecha_Fin'] >= fecha_actual)
        ]

        if not campanas_vigentes.empty:
            campanas_generales = campanas_vigentes[campanas_vigentes['Tipo_Campana'] == 'General']
            campanas_continuidad = campanas_vigentes[campanas_vigentes['Tipo_Campana'] == 'Continuidad']

            if not campanas_generales.empty:
                st.markdown("### 🎯 Campañas Generales")
                for _, campana in campanas_generales.iterrows():
                    st.markdown(f"#### 🎉 {campana['Nombre']}")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.info(f"**Inicio:** {campana['Fecha_Inicio'].strftime('%d/%m/%Y')}")
                    with col2:
                        st.info(f"**Fin:** {campana['Fecha_Fin'].strftime('%d/%m/%Y')}")

                    st.markdown("##### 💎 Descuentos por Plan")
                    planes = ['MINT', 'MNAC', 'MSLD', 'AM05', 'AM18', 'AM17', 'AM15']
                    cols = st.columns(len(planes))
                    for i, p in enumerate(planes):
                        if p in campana and pd.notna(campana[p]) and campana[p] > 0:
                            with cols[i]:
                                st.metric(p, f"{campana[p]}%")
                    st.markdown("---")

            if not campanas_continuidad.empty:
                st.markdown("### 🔄 Campañas de Continuidad")
                st.info("✨ Estas campañas aplican solo para clientes que vienen de otro seguro de salud")
                for _, campana in campanas_continuidad.iterrows():
                    st.markdown(f"#### 🎉 {campana['Nombre']}")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.info(f"**Inicio:** {campana['Fecha_Inicio'].strftime('%d/%m/%Y')}")
                    with col2:
                        st.info(f"**Fin:** {campana['Fecha_Fin'].strftime('%d/%m/%Y')}")

                    st.markdown("##### 💎 Descuentos por Plan")
                    planes = ['MINT', 'MNAC', 'MSLD', 'AM05', 'AM18', 'AM17', 'AM15']
                    cols = st.columns(len(planes))
                    for i, p in enumerate(planes):
                        if p in campana and pd.notna(campana[p]) and campana[p] > 0:
                            with cols[i]:
                                st.metric(p, f"{campana[p]}%")
                    st.markdown("---")
        else:
            st.warning("⚠️ No hay campañas vigentes en este momento")

        campanas_futuras = df_campanas[df_campanas['Fecha_Inicio'] > fecha_actual]
        if not campanas_futuras.empty:
            st.markdown("### 📅 Próximas Campañas")
            for _, campana in campanas_futuras.iterrows():
                tipo_icon = "🔄" if campana['Tipo_Campana'] == 'Continuidad' else "🎯"
                st.info(f"{tipo_icon} **{campana['Nombre']}** ({campana['Tipo_Campana']}) - Inicia: {campana['Fecha_Inicio'].strftime('%d/%m/%Y')}")
    else:
        st.warning("⚠️ No se encontraron campañas configuradas")

# ==================== MÓDULO 4: RECURSOS ====================

elif menu == "📚 Recursos":
    st.header("📚 Recursos para Asesores")

    tab1, tab2, tab3, tab4 = st.tabs(["📄 Cartilla Comparativa", "🏥 Red de Clínicas", "💡 Guía de Venta", "📊 Validaciones"])

    with tab1:
        st.subheader("Cartilla Comparativa de Seguros Integrales")
        archivo_cartilla = buscar_archivo_cartilla()
        if not crear_boton_descarga_pdf(archivo_cartilla):
            st.info("📋 La cartilla comparativa estará disponible próximamente.")
        st.markdown("---")
        if archivo_cartilla:
            st.write("**Vista previa del documento:**")
            mostrar_pdf(archivo_cartilla)
        else:
            st.markdown("""
            ### 📋 Información de Planes Disponibles
- **MNAC**: Medicvida Nacional - Plan premium con cobertura nacional amplia
- **MINT**: Medicvida Internacional - Plan con cobertura internacional
- **MSLD**: Multisalud - Plan estándar versátil para diferentes perfiles
- **AM18**: Multisalud Base - Plan base con red hasta nivel 5
- **AM17**: Salud Esencial Plus - Versión mejorada del plan esencial (hasta Red 3)
- **AM15**: Salud Esencial - Plan económico con coberturas esenciales (hasta Red 3)
- **AM05**: Red Preferente - Plan accesible con red preferente (hasta Red 3)
            """)

    with tab2:
        st.subheader("🏥 Buscador de Red de Clínicas por Plan")
        if df_red_clinicas is not None:
            col_b1, col_b2 = st.columns([2, 1])
            with col_b1:
                texto_buscar = st.text_input("Buscar clínica o centro médico", placeholder="Ej. Delgado, SANNA, Ricardo Palma, San Felipe...")
            with col_b2:
                plan_filtro = st.selectbox("Filtrar por cobertura en plan", ["Todos los planes"] + PLANES_CATALOGO)

            df_vista = df_red_clinicas.copy()
            if texto_buscar.strip():
                termino = normalizar_texto(texto_buscar)
                df_vista = df_vista[df_vista['Clinica'].apply(lambda x: termino in normalizar_texto(x))]
            if plan_filtro != "Todos los planes" and plan_filtro in df_vista.columns:
                df_vista = df_vista[df_vista[plan_filtro] != '-']

            st.caption(f"Mostrando **{len(df_vista)}** establecimiento(s) de {len(df_red_clinicas)} registrados.")
            st.dataframe(df_vista, use_container_width=True, hide_index=True)
        else:
            st.info("ℹ️ Sube el archivo 'Red de Cobertura_Clinicas.xlsx' al repositorio para habilitar el buscador de clínicas.")

    with tab3:
        st.subheader("🎯 Guía Rápida para Asesores")
        with st.expander("📞 Consejos para la Venta", expanded=True):
            st.markdown("""
            **✅ Mejores Prácticas:**
- Enfatiza los **beneficios específicos** del plan recomendado y sus alternativas
- Usa el **filtro de clínicas** cuando el cliente mencione dónde suele atenderse (una menor Red implica menor copago)
- Explica las **diferencias entre planes** usando la cartilla y el tarifario base
- Menciona la **cobertura por dependientes**
- Ofrece **formas de pago flexibles** (hasta 12 cuotas sin interés)
- **Pregunta siempre por continuidad** para maximizar descuentos y ampliar opciones etarias
            """)
        with st.expander("🔄 Sobre la Continuidad"):
            st.markdown("""
            **Ventajas de tener continuidad (sin interrupciones mayores a 30 días):**
- ✅ Sin restricción de edad de ingreso
- ✅ Descuentos especiales hasta 15%
- ✅ Mayor flexibilidad en la selección de planes
            """)

    with tab4:
        st.subheader("📊 Tabla de Validaciones")
        validaciones_data = {
            'Plan': ['MSLD', 'MINT', 'MNAC', 'AM05', 'AM18', 'AM17', 'AM15'],
            'Nombre Comercial': [
                'Multisalud', 'Medicvida Internacional', 'Medicvida Nacional',
                'Red Preferente', 'Multisalud Base', 'Salud Esencial Plus', 'Salud Esencial'
            ],
            'Edad Máxima (Sin Continuidad)': [65, 65, 65, 65, 60, 60, 60],
            'Edad Máxima (Con Continuidad)': ['Sin límite'] * 7
        }
        st.dataframe(pd.DataFrame(validaciones_data), use_container_width=True)

# ==================== MÓDULO 5: MÉTRICAS DE USO (LOGS) ====================

elif menu == "📈 Métricas de Uso":
    st.header("📈 Analítica y Logs de Uso del Sistema")

    clave_admin = st.text_input("Ingresa clave de administrador para ver métricas:", type="password")

    if clave_admin == "Pac1f1c02026":
        with st.spinner("Conectando con Google Sheets..."):
            df_logs = obtener_resumen_logs()

        if df_logs.empty:
            st.info("Aún no hay registros de actividad en el Google Sheet.")
        else:
            usuarios_unicos = df_logs['Usuario'].nunique()
            total_ingresos = len(df_logs[df_logs['Accion'] == 'INGRESO_SISTEMA'])
            total_recomendaciones = len(df_logs[df_logs['Accion'] == 'GENERAR_RECOMENDACION'])

            col1, col2, col3 = st.columns(3)
            col1.metric("👥 Usuarios Distintos", usuarios_unicos)
            col2.metric("🚪 Total de Ingresos", total_ingresos)
            col3.metric("🎯 Recomendaciones Generadas", total_recomendaciones)

            st.markdown("---")

            st.subheader("👤 Resumen por Usuario")
            resumen_usuarios = df_logs.groupby('Usuario').agg(
                Veces_Que_Entro=('Accion', lambda x: (x == 'INGRESO_SISTEMA').sum()),
                Recomendaciones=('Accion', lambda x: (x == 'GENERAR_RECOMENDACION').sum()),
                Total_Interacciones=('Accion', 'count'),
                Ultima_Conexion=('Fecha_Hora', 'max')
            ).reset_index().sort_values(by='Veces_Que_Entro', ascending=False)

            st.dataframe(resumen_usuarios, use_container_width=True, hide_index=True)

            st.subheader("📜 Historial Detallado de Eventos")
            df_logs_ordenado = df_logs.iloc[::-1]
            st.dataframe(df_logs_ordenado, use_container_width=True, hide_index=True)

            csv = df_logs_ordenado.to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                label="📥 Descargar Logs en CSV (Excel)",
                data=csv,
                file_name=f"logs_uso_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
    elif clave_admin != "":
        st.error("❌ Clave incorrecta")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#666; font-size:12px; padding:20px;'>🏥 Sistema de Recomendación de Productos Integrales | Pacífico Salud<br><em>Versión 3.3 - Motor Predictivo ML Calibrado + Red de Clínicas + Tarifario Base Actualizado (Lima y Callao)</em></div>",
    unsafe_allow_html=True
)
