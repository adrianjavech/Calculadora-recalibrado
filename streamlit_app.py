# -*- coding: utf-8 -*-
"""
Aplicación Streamlit: Sistema de Recomendación y Cotización de Seguros Integrales (Lima Metropolitana).
Integra el motor predictivo calibrado ('modelo_lima_granular.joblib') con validación normativa
de continuidad, diferenciación por tarifa base ('tarifario_base.xlsx'), calculadora financiera
de cuotas, campañas vigentes y recursos comerciales.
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

# ==================== CONSTANTES Y MOTOR PREDICTIVO ML ====================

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

# ==================== FUNCIONES AUXILIARES DE TARIFAS Y CAMPAÑAS ====================

def cargar_tarifas():
    """Carga las tarifas base anuales desde el archivo Excel."""
    try:
        df_tarifas = pd.read_excel('tarifario_base.xlsx')
        if 'RangoEtario' not in df_tarifas.columns:
            st.error("⚠️ Falta la columna 'RangoEtario' en el tarifario")
            return None
        return df_tarifas
    except FileNotFoundError:
        st.error("⚠️ No se encontró el archivo 'tarifario_base.xlsx'")
        return None
    except Exception as e:
        st.error(f"⚠️ Error al cargar tarifas: {str(e)}")
        return None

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
    Calcula la tarifa base anual y su referencia mensual (Anual / 12) SIN descuentos de campaña.
    - Para 1 afiliado: exacta según tarifario_base.xlsx.
    - Para >1 afiliados: estimada sumando Titular + Cónyuge (edad proxy = titular) y/o Hijos.
    """
    if df_tarifas is None:
        return None

    tarifa_titular = obtener_tarifa_base(df_tarifas, plan, edad_titular, es_hijo=False)
    if tarifa_titular is None:
        return None

    prima_anual = tarifa_titular
    dependientes = max(0, int(num_afiliados) - 1)
    es_estimado_familiar = dependientes > 0
    tiene_menor = (tiene_hijo_menor == "Si")

    if dependientes > 0:
        if tiene_menor:
            if dependientes == 1:
                t_hijo = obtener_tarifa_base(df_tarifas, plan, 10, es_hijo=True)
                if t_hijo is None:
                    return None
                prima_anual += t_hijo
            else:
                t_cony = obtener_tarifa_base(df_tarifas, plan, edad_titular, es_hijo=False)
                t_hijo = obtener_tarifa_base(df_tarifas, plan, 10, es_hijo=True)
                if t_cony is None or t_hijo is None:
                    return None
                prima_anual += t_cony + (dependientes - 1) * t_hijo
        else:
            t_cony = obtener_tarifa_base(df_tarifas, plan, edad_titular, es_hijo=False)
            if t_cony is None:
                return None
            prima_anual += t_cony
            if dependientes > 1:
                t_hijo_mayor = obtener_tarifa_base(df_tarifas, plan, 21, es_hijo=True)
                if t_hijo_mayor is None:
                    return None
                prima_anual += (dependientes - 1) * t_hijo_mayor

    return {
        'prima_anual_base': prima_anual,
        'cuota_mensual_base': prima_anual / 12.0,
        'es_estimado_familiar': es_estimado_familiar
    }

def enriquecer_y_ordenar_con_tarifario(ranking_valido, df_tarifas, edad, num_afiliados, tiene_hijo_menor, presupuesto_mensual=0.0):
    """
    Adjunta la tarifa base (sin campañas) a cada plan válido del ranking ML.
    Si el asesor ingresa un presupuesto > 0, prioriza los planes que caben en ese presupuesto
    respetando su orden de afinidad ML (sin alterar los porcentajes de afinidad).
    """
    items = []
    for plan_cod, score in ranking_valido:
        tarifa_info = estimar_tarifa_base_recomendador(
            df_tarifas, plan_cod, edad, num_afiliados, tiene_hijo_menor
        )
        items.append({
            'plan': plan_cod,
            'afinidad': score,
            'prima_anual_base': tarifa_info['prima_anual_base'] if tarifa_info else None,
            'cuota_mensual_base': tarifa_info['cuota_mensual_base'] if tarifa_info else None,
            'es_estimado_familiar': tarifa_info['es_estimado_familiar'] if tarifa_info else False,
        })

    plan_ml_top1 = items[0] if items else None
    hubo_ajuste_presupuesto = False
    ninguno_en_presupuesto = False

    if presupuesto_mensual and presupuesto_mensual > 0 and any(x['cuota_mensual_base'] is not None for x in items):
        dentro = [
            x for x in items
            if x['cuota_mensual_base'] is not None and x['cuota_mensual_base'] <= presupuesto_mensual
        ]
        fuera = sorted(
            [x for x in items if x['cuota_mensual_base'] is not None and x['cuota_mensual_base'] > presupuesto_mensual],
            key=lambda d: (d['cuota_mensual_base'] - presupuesto_mensual, -d['afinidad'])
        )
        sin_tarifa = [x for x in items if x['cuota_mensual_base'] is None]
        ordenado = dentro + fuera + sin_tarifa
        ninguno_en_presupuesto = (len(dentro) == 0)
        if ordenado and plan_ml_top1 and ordenado[0]['plan'] != plan_ml_top1['plan']:
            hubo_ajuste_presupuesto = True
    else:
        ordenado = list(items)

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

    return ordenado, hubo_ajuste_presupuesto, ninguno_en_presupuesto, plan_ml_top1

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
        pdf_display = f"""
        <embed src="data:application/pdf;base64,{base64_pdf}"
               width="100%"
               height="600"
               type="application/pdf">
        """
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
        """
        <div style="text-align:center; background-color:#00BFFF; color:white; padding:20px; border-radius:10px; margin-bottom:20px;">
            <h2>🏥 PACÍFICO SEGUROS</h2>
        </div>
        """,
        unsafe_allow_html=True
    )

st.title("Sistema de recomendación productos integrales")

df_tarifas = cargar_tarifas()
df_campanas = cargar_campanas()

# ==================== MENÚ DE NAVEGACIÓN ====================

menu = st.sidebar.radio(
    "📋 Menú Principal",
    ["🎯 Recomendador de Plan", "💰 Calculadora de Tarifas", "📊 Campañas Vigentes", "📚 Recursos"]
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
    st.sidebar.subheader("💵 Filtro Opcional de Presupuesto")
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

                ranking_final, hubo_ajuste_presupuesto, ninguno_en_presupuesto, plan_ml_top1 = (
                    enriquecer_y_ordenar_con_tarifario(
                        ranking_valido,
                        df_tarifas,
                        Edad,
                        Numero_dependientes,
                        Tiene_Hijo_Menor,
                        presupuesto_mensual=presupuesto_mensual
                    )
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

                if presupuesto_mensual > 0:
                    if ninguno_en_presupuesto:
                        st.warning(
                            f"⚠️ Ningún plan válido calza en S/ {presupuesto_mensual:,.2f}/mes (tarifa base). Se priorizó **{plan}**, la opción más cercana al presupuesto."
                        )
                    elif hubo_ajuste_presupuesto and plan_ml_top1 is not None:
                        cuota_orig = plan_ml_top1['cuota_mensual_base']
                        cuota_orig_txt = f" (S/ {cuota_orig:,.2f}/mes)" if cuota_orig is not None else ""
                        st.info(
                            f"💵 **Desempate por presupuesto (S/ {presupuesto_mensual:,.2f}/mes):** Se priorizó **{plan}** por encajar en el monto indicado. "
                            f"Sin límite de presupuesto, la 1ra opción por perfil era **{plan_ml_top1['plan']}**{cuota_orig_txt}."
                        )

                st.session_state.plan_recomendado = plan
                st.session_state.recomendacion_generada = True

                nombres_planes = {
                    'MNAC': 'MNAC', 'MSLD': 'MSLD', 'AM15': 'AM15',
                    'AM17': 'AM17', 'AM05': 'AM05', 'AM18': 'AM18', 'MINT': 'MINT'
                }

                st.success("✅ Recomendación generada exitosamente")

                sufijo_ref = " (est. familiar)" if op1['es_estimado_familiar'] else ""
                bloque_precio_1 = ""
                if op1['cuota_mensual_base'] is not None:
                    bloque_precio_1 = f"""
                        <p style='text-align:center; color:#004d66; font-size:18px; margin:8px 0 4px 0;'>
                            Tarifa mensual base ref.{sufijo_ref}: <strong>S/ {op1['cuota_mensual_base']:,.2f}/mes</strong>
                            <span style='font-size:13px; color:#555;'>(Anual base: S/ {op1['prima_anual_base']:,.2f})</span>
                        </p>
                        <p style='text-align:center; color:#0c5460; font-size:13px; margin:0;'>
                            {op1['etiqueta_precio']}
                        </p>
                    """

                st.markdown(
                    f"""
                    <div style="background-color:#e6f7ff; padding:28px; border-radius:15px; margin-bottom:20px; border:3px solid #00BFFF;">
                        <h1 style='text-align:center; color:#00BFFF; font-weight:bold; text-shadow: 2px 2px 4px #aaa; margin-bottom:10px;'>
                            🎯 PLAN RECOMENDADO: {nombres_planes.get(plan, plan)}
                        </h1>
                        <p style='text-align:center; color:#0080ff; font-size:16px; margin-top:10px; margin-bottom:6px;'>
                            Índice de afinidad estimado para este perfil: <strong>{score_1*100:.1f}%</strong>
                        </p>
                        {bloque_precio_1}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown("### 🔄 Opciones Alternativas")
                col1, col2 = st.columns(2)

                if op2:
                    precio_2 = ""
                    if op2['cuota_mensual_base'] is not None:
                        precio_2 = f"""
                            <p style='text-align:center; color:#004d66; font-size:15px; margin:6px 0 2px 0;'>
                                <strong>S/ {op2['cuota_mensual_base']:,.2f}/mes</strong> <span style='font-size:12px; color:#666;'>(base ref.)</span>
                            </p>
                            <p style='text-align:center; color:#2c5282; font-size:12px; margin:0;'>
                                {op2['etiqueta_precio']}
                            </p>
                        """
                    with col1:
                        st.markdown(
                            f"""
                            <div style="background-color:#f0f8ff; padding:20px; border-radius:12px; border:2px solid #87CEEB; min-height:195px; display:flex; flex-direction:column; justify-content:center;">
                                <h3 style='text-align:center; color:#4682B4; margin-bottom:8px; font-size:18px;'>
                                    Segunda Opción
                                </h3>
                                <h2 style='text-align:center; color:#00BFFF; font-weight:bold; font-size:24px; line-height:1.2; padding:0 10px; margin:0;'>
                                    {nombres_planes.get(op2['plan'], op2['plan'])}
                                </h2>
                                <p style='text-align:center; color:#666; font-size:14px; margin:8px 0 2px 0;'>
                                    Afinidad: <strong>{op2['afinidad']*100:.1f}%</strong>
                                </p>
                                {precio_2}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                if op3:
                    precio_3 = ""
                    if op3['cuota_mensual_base'] is not None:
                        precio_3 = f"""
                            <p style='text-align:center; color:#004d66; font-size:14px; margin:6px 0 2px 0;'>
                                <strong>S/ {op3['cuota_mensual_base']:,.2f}/mes</strong> <span style='font-size:12px; color:#666;'>(base ref.)</span>
                            </p>
                            <p style='text-align:center; color:#4a5568; font-size:12px; margin:0;'>
                                {op3['etiqueta_precio']}
                            </p>
                        """
                    with col2:
                        st.markdown(
                            f"""
                            <div style="background-color:#f8f9fa; padding:18px; border-radius:10px; border:1px solid #B0C4DE; min-height:195px; display:flex; flex-direction:column; justify-content:center;">
                                <h4 style='text-align:center; color:#708090; margin-bottom:8px; font-size:16px;'>
                                    Tercera Opción
                                </h4>
                                <h3 style='text-align:center; color:#4682B4; font-weight:bold; font-size:20px; line-height:1.2; padding:0 10px; margin:0;'>
                                    {nombres_planes.get(op3['plan'], op3['plan'])}
                                </h3>
                                <p style='text-align:center; color:#888; font-size:13px; margin:8px 0 2px 0;'>
                                    Afinidad: <strong>{op3['afinidad']*100:.1f}%</strong>
                                </p>
                                {precio_3}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                nota_estimacion = (
                    "Para pólizas familiares (>1 afiliado) la referencia estima Cónyuge y/o Hijo(s); confirma las edades exactas en la Calculadora de Tarifas."
                    if Numero_dependientes > 1
                    else "Cálculo exacto según tarifario base anual ÷ 12."
                )
                st.caption(
                    f"ℹ️ Valores expresados en **tarifa base referencial sin descuentos de campaña ni financiamiento**. {nota_estimacion}"
                )

                with st.expander("📊 Ver comparativa completa de afinidad y tarifa base (todos los planes válidos)"):
                    filas_comp = []
                    for item in ranking_final:
                        filas_comp.append({
                            'Plan': item['plan'],
                            'Afinidad ML': f"{item['afinidad']*100:.1f}%",
                            'Prima Anual Base': f"S/ {item['prima_anual_base']:,.2f}" if item['prima_anual_base'] is not None else "N/D",
                            'Ref. Mensual Base (÷12)': f"S/ {item['cuota_mensual_base']:,.2f}" if item['cuota_mensual_base'] is not None else "N/D",
                            'Diferencia / Estado': item['etiqueta_precio']
                        })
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
                    """
                    <div style="background-color:#d1ecf1; padding:20px; border-radius:10px; border-left:5px solid #0c5460; margin:20px 0;">
                        <h4 style='color:#0c5460; margin-bottom:10px;'>💰 ¿Listo para cotizar?</h4>
                        <p style='color:#0c5460; margin:0;'>
                            Los datos del cliente ya están cargados.
                            Ve a la <strong>Calculadora de Tarifas</strong> para aplicar campañas vigentes, edades exactas y fraccionamiento.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown("### 🎯 Siguiente Paso")
                st.markdown(
                    """
                    <div style="text-align:center; margin:30px 0; padding:20px; background-color:#f0f8ff; border-radius:10px;">
                        <p style="font-size:18px; margin-bottom:20px; color:#333;">No olvides registrar esta gestión</p>
                        <a href="https://pacificocia-my.sharepoint.com/:f:/g/personal/mcamino_pacifico_com_pe/EoKRHieZhB9LkpJa6tCqClYBrvHnM6LK_nUkumbFrnALug?e=utUJBJ" target="_blank">
                            <button style="background-color:#28a745; color:white; padding:15px 30px; font-size:18px; border:none; border-radius:10px; cursor:pointer; box-shadow:0 4px 8px rgba(40,167,69,0.3);">
                                📝 Registrar Gestión
                            </button>
                        </a>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
    else:
        st.markdown("### 👋 Bienvenido al Sistema de Recomendación")
        st.write("Este sistema utiliza Machine Learning calibrado sobre la cartera de Lima Metropolitana y Callao, complementado con el tarifario base para diferenciar los planes sugeridos.")

        st.markdown("#### 📋 Instrucciones:")
        st.write("""
1. **Completa la información** del cliente en el panel lateral
2. **Indica si tiene continuidad** (viene de otro seguro)
3. *(Opcional)* **Ingresa un presupuesto mensual base** si el cliente mencionó un tope de pago
4. **Haz clic en 'Generar Recomendación'** para obtener la terna sugerida con su diferencia de tarifa base
5. **Ve a la Calculadora de Tarifas** para cotizar con edades exactas y campañas vigentes
6. **Registra la gestión** según el resultado de la propuesta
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
                    st.info("🚧 Funcionalidad en desarrollo. Próximamente podrás descargar la propuesta en formato PDF.")
            with col2:
                if st.button("📧 Enviar por Email"):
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

    tab1, tab2, tab3 = st.tabs(["📄 Cartilla Comparativa", "💡 Guía de Venta", "📊 Validaciones"])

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
- **AM18**: Multisalud Base - Plan base con red preferente
- **AM17**: Salud Esencial Plus - Versión mejorada del plan esencial
- **AM15**: Salud Esencial - Plan económico con coberturas esenciales
- **AM05**: Red Preferente - Plan accesible con red preferente
            """)

    with tab2:
        st.subheader("🎯 Guía Rápida para Asesores")
        with st.expander("📞 Consejos para la Venta", expanded=True):
            st.markdown("""
            **✅ Mejores Prácticas:**
- Enfatiza los **beneficios específicos** del plan recomendado y sus alternativas
- Explica las **diferencias entre planes** usando la cartilla
- Menciona la **cobertura por dependientes**
- Resalta las **redes de prestadores** disponibles en Lima y Callao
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

    with tab3:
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

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:#666; font-size:12px; padding:20px;">
        🏥 Sistema de Recomendación de Productos Integrales | Pacífico Salud<br>
        <em>Versión 3.1 - Motor Predictivo ML Calibrado + Referencia de Tarifario Base (Lima Metropolitana y Callao)</em>
    </div>
    """,
    unsafe_allow_html=True
)
