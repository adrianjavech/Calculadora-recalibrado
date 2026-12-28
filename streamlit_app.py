# -*- coding: utf-8 -*-
"""
Aplicación Streamlit: Sistema de Recomendación y Cotización de Seguros Integrales (Lima Metropolitana).
Integra el motor predictivo calibrado ('modelo_lima_granular.joblib') con validación normativa
de continuidad, filtro determinístico de red de clínicas ('Red de Cobertura_Clinicas.xlsx'),
diferenciación por tarifa base ('tarifario_base.xlsx'), calculadora financiera de cuotas,
campañas vigentes y recursos comerciales.
"""

import os
import base64
import unicodedata
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ==================== CONFIGURACIÓN DE LA PÁGINA ====================

st.set_page_config(
    page_title="Sistema de Recomendación de Productos - Lima",
    page_icon="🏥",
    layout="wide"
)

from registro_log import exigir_login, registrar_evento
exigir_login()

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
        df_tarifas = df_tarifas[df_tarifas['RangoEtario'].notna() & (df_tarifas['RangoEtario'] != '') & (df_tarifas['RangoEtario'].str.lower() != 'nan')].copy()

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
        df_red = df_red[df_red['Clinica'].notna() & (df_red['Clinica'] != '') & (df_red['Clinica'].str.lower() != 'nan')].copy()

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
        * 2 afiliados: Titular (edad marcada) + 1 Hijo menor (0–17 años).
        * 3+ afiliados: Titular (edad marcada) + 1 adulto de edad similar al titular + hijos menores restantes (0–17 años).
    - >1 afiliados SIN hijo menor:
        * Todos los afiliados se estiman con la edad similar a la del titular marcada.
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
            'clinicas
