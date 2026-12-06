# -*- coding: utf-8 -*-
"""
Script de entrenamiento del Modelo Predictivo Calibrado (Lima Metropolitana y Callao).
Lee 'Segmento AMED crudo.xlsx', depura la cartera de Personas Naturales bajo el criterio
de Buenas Ventas, entrena el pipeline HistGradientBoosting y exporta 'modelo_lima_granular.joblib'.
"""

import unicodedata
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

# ==================== 1. NORMALIZACIÓN Y SECTORIZACIÓN DE LIMA ====================

def normalizar_texto(s):
    """Elimina tildes, espacios extra y convierte a mayúsculas."""
    if pd.isna(s):
        return "SIN_DATO"
    sin_tildes = ''.join(
        c for c in unicodedata.normalize('NFD', str(s))
        if unicodedata.category(c) != 'Mn'
    )
    return sin_tildes.strip().upper()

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

def obtener_sector_lima(muni_norm):
    """Clasifica el distrito normalizado en uno de los 6 sectores socioeconómicos de Lima/Callao."""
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
    """Agrupa la edad del titular respetando escalones comerciales y de suscripción."""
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

# ==================== 2. ENTRENAMIENTO Y EXPORTACIÓN DEL MODELO ====================

def entrenar_modelo(ruta_excel='Segmento AMED crudo.xlsx', ruta_salida='modelo_lima_granular.joblib'):
    print(f"1. Cargando datos desde '{ruta_excel}'...")
    xls = pd.ExcelFile(ruta_excel)
    df = pd.read_excel(xls, xls.sheet_names[0])
    df['NUEVO_INICIO'] = pd.to_datetime(df['NUEVO_INICIO'])

    # Ordenar historial por póliza para capturar renovaciones máximas y rescatar geografía previa
    print("2. Consolidando historial por póliza y rescatando distritos históricos...")
    df_sorted = df.sort_values(['NUMPOL', 'NUEVO_INICIO', 'NUMREN']).copy()
    df_sorted['MAX_NUMREN_HIST'] = df_sorted.groupby('NUMPOL')['NUMREN'].transform('max')

    muni_ffill = df_sorted.groupby('NUMPOL')['DESCMUNICIPIO'].ffill()
    df_sorted['DESCMUNICIPIO_LIMPIO'] = muni_ffill.groupby(df_sorted['NUMPOL']).bfill()

    ciudad_ffill = df_sorted.groupby('NUMPOL')['DESCCIUDAD'].ffill()
    df_sorted['DESCCIUDAD_LIMPIA'] = ciudad_ffill.groupby(df_sorted['NUMPOL']).bfill()

    # Tomar únicamente la última vigencia de cada póliza y deduplicar asegurados
    latest_inicio = df_sorted.groupby('NUMPOL')['NUEVO_INICIO'].transform('max')
    df_lat = df_sorted[df_sorted['NUEVO_INICIO'] == latest_inicio].drop_duplicates(subset=['NUMPOL', 'CODASEG'])

    # Filtro: Personas Naturales (P), Lima Metro/Callao y Buenas Ventas (Vigentes o Anuladas con >=1 renovación)
    es_buena_venta = (df_lat['STSPOL'].isin(['ACT', 'REN'])) | (
        (df_lat['STSPOL'] == 'ANU') & (df_lat['MAX_NUMREN_HIST'] >= 1)
    )
    df_lima = df_lat[
        (df_lat['TIPOCLI'] == 'P') &
        (df_lat['DESCCIUDAD_LIMPIA'].isin(['LIMA', 'CALLAO'])) &
        es_buena_venta
    ].copy()

    df_lima['MUNI_NORM'] = df_lima['DESCMUNICIPIO_LIMPIO'].apply(normalizar_texto)

    # Consolidación a nivel de póliza (1 fila = 1 familia/póliza)
    print("3. Estructurando variables familiares y del titular...")
    titulares = df_lima[df_lima['PARENTESCO_AGRUPADO'] == 'TITULAR'].drop_duplicates('NUMPOL').set_index('NUMPOL')
    conyuges = df_lima[df_lima['PARENTESCO_AGRUPADO'] == 'CONYUGE'].drop_duplicates('NUMPOL').set_index('NUMPOL')
    hijos_menores = set(
        df_lima[(df_lima['PARENTESCO_AGRUPADO'] == 'HIJOS') & (df_lima['EDAD_CALCULADA'] < 18)]['NUMPOL']
    )

    pol = df_lima.groupby('NUMPOL').agg(
        CODPROD=('CODPROD', 'first'),
        STSPOL=('STSPOL', 'first'),
        MAX_NUMREN_HIST=('MAX_NUMREN_HIST', 'max'),
        MUNI_NORM=('MUNI_NORM', 'first'),
        Total_Afiliados_Poliza=('CODASEG', 'nunique'),
        Prima_Total=('PRIMA_NETA_SOLES', 'sum'),
    )

    # Prioridad de decisor adulto: 1° Titular, 2° Cónyuge (excluye pólizas de solo menores sin adulto)
    edad_decisor = titulares['EDAD_CALCULADA'].combine_first(conyuges['EDAD_CALCULADA'])
    sexo_decisor = titulares['SEXO'].combine_first(conyuges['SEXO'])

    pol['Edad_Titular'] = pol.index.map(edad_decisor)
    pol['Sexo_Titular'] = pol.index.map(sexo_decisor)
    pol['Tiene_Hijo_Menor'] = pol.index.isin(hijos_menores).astype(int)

    pol_clean = pol[
        pol['Edad_Titular'].notna() &
        (pol['Prima_Total'] > 0) &
        (pol['Edad_Titular'].between(18, 95)) &
        (pol['Sexo_Titular'].isin(['F', 'M']))
    ].copy()

    # Ingeniería de variables geográficas y etarias
    pol_clean['Sector_Lima'] = pol_clean['MUNI_NORM'].apply(obtener_sector_lima)
    pol_clean['Tramo_Etario'] = pol_clean['Edad_Titular'].apply(obtener_tramo_etario)

    conteo_dist = pol_clean['MUNI_NORM'].value_counts()
    distritos_principales = set(conteo_dist[conteo_dist >= 50].index)
    pol_clean['Distrito_Granular'] = np.where(
        pol_clean['MUNI_NORM'].isin(distritos_principales),
        pol_clean['MUNI_NORM'],
        'OTRO_' + pol_clean['Sector_Lima']
    )

    # Configuración de entrenamiento y pesos por fidelidad comprobada
    FEATURES = [
        'Edad_Titular', 'Total_Afiliados_Poliza', 'Tiene_Hijo_Menor',
        'Sexo_Titular', 'Tramo_Etario', 'Sector_Lima', 'Distrito_Granular'
    ]
    X = pol_clean[FEATURES]
    y = pol_clean['CODPROD']

    pesos_calidad = np.where(
        (pol_clean['STSPOL'].isin(['ACT', 'REN'])) & (pol_clean['MAX_NUMREN_HIST'] >= 1), 1.50,
        np.where(pol_clean['MAX_NUMREN_HIST'] >= 1, 1.25, 1.00)
    )

    X_train, X_test, y_train, y_test, w_train, _ = train_test_split(
        X, y, pesos_calidad, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ('num', 'passthrough', ['Edad_Titular', 'Total_Afiliados_Poliza', 'Tiene_Hijo_Menor']),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
         ['Sexo_Titular', 'Tramo_Etario', 'Sector_Lima', 'Distrito_Granular'])
    ])

    modelo_lima = Pipeline([
        ('prep', preprocessor),
        ('gbm', HistGradientBoostingClassifier(
            max_iter=250,
            max_depth=6,
            learning_rate=0.04,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=42
        ))
    ])

    print("4. Entrenando modelo HistGradientBoosting...")
    modelo_lima.fit(X_train, y_train, gbm__sample_weight=w_train)

    # Calibración por Índice de Afinidad (Alpha = 0.72)
    priors = y_train.value_counts(normalize=True).reindex(modelo_lima.classes_).values
    ALPHA_CALIBRACION = 0.72

    probs_te = modelo_lima.predict_proba(X_test)
    scores_te = probs_te / (priors ** ALPHA_CALIBRACION)
    clases = modelo_lima.classes_

    top1_cal = accuracy_score(y_test, clases[np.argmax(scores_te, axis=1)]) * 100
    top3_idx = np.argsort(scores_te, axis=1)[:, -3:]
    top3_cal = np.mean([yt in clases[idx] for yt, idx in zip(y_test, top3_idx)]) * 100

    print(f"   Pólizas válidas empleadas (Lima/Callao): {len(pol_clean):,}")
    print(f"   Evaluación Test ({len(X_test):,} pólizas) -> Acierto Top-1: {top1_cal:.1f}% | Cobertura Terna Top-3: {top3_cal:.1f}%")

    artefacto = {
        'pipeline': modelo_lima,
        'distritos_principales': distritos_principales,
        'priors': priors,
        'alpha': ALPHA_CALIBRACION
    }
    joblib.dump(artefacto, ruta_salida)
    print(f"5. Artefacto guardado correctamente en '{ruta_salida}'.")

if __name__ == "__main__":
    entrenar_modelo()
