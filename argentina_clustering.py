import pandas as pd
#empleo sin estacionalidad en todo el país durante el tiempo
empleo_sin_estacionalidad=pd.read_csv("https://github.com/gianlucafran/Segmentacion-economica-de-Argentina-por-clustering/raw/refs/heads/datas/empleo-registrado-sector-privado-por-actividad-datos-sin-estacionalidad.csv")
empleo_sin_estacionalidad.columns
"""'indice_tiempo',
       'empleo_registrado_priv_sin_estac_agricultura_ganaderia_pesca',
       'empleo_registrado_priv_sin_estac_mineria_petroleo',
       'empleo_registrado_priv_sin_estac_industria',
       'empleo_registrado_priv_sin_estac_electricidad_gas_agua',
       'empleo_registrado_priv_sin_estac_construccion',
       'empleo_registrado_priv_sin_estac_comercio',
       'empleo_registrado_priv_sin_estac_servicios',
       'empleo_registrado_priv_sin_estac_total"""
empleo_sin_estacionalidad.dtypes
empleo_sin_estacionalidad['indice_tiempo']=pd.to_datetime(empleo_sin_estacionalidad['indice_tiempo'],format='%Y-%m-%d')
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

#empleo con estacionalidad en todo el país
empleo_con_estacionalidad=pd.read_csv("https://github.com/gianlucafran/Segmentacion-economica-de-Argentina-por-clustering/raw/refs/heads/datas/empleo-registrado-sector-privado-por-actividad-estacionalidad.csv")
"""'indice_tiempo',
       'empleo_registrado_priv_sin_estac_agricultura_ganaderia_pesca',
       'empleo_registrado_priv_sin_estac_mineria_petroleo',
       'empleo_registrado_priv_sin_estac_industria',
       'empleo_registrado_priv_sin_estac_electricidad_gas_agua',
       'empleo_registrado_priv_sin_estac_construccion',
       'empleo_registrado_priv_sin_estac_comercio',
       'empleo_registrado_priv_sin_estac_servicios',
       'empleo_registrado_priv_sin_estac_total"""
empleo_con_estacionalidad.columns
empleo_con_estacionalidad.dtypes
empleo_con_estacionalidad['indice_tiempo']=pd.to_datetime(empleo_con_estacionalidad['indice_tiempo'],format='%Y-%m-%d')

#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#poblacion nacional
import numpy as np
poblacion_nacional=pd.DataFrame({
    'Año': [2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 
            2019, 2020, 2021, 2022, 2023, 2024, 2025],
    'Poblacion_Argentina_Millones': [
        40.1, 40.8, 41.3, 41.7, 42.2, 42.7, 43.1, 43.6, 44.0, 44.5, 
        44.9, 45.4, 45.8, 46.2, 46.7, 47.1, 47.5
    ]
})
poblacion_nacional['Poblacion_Miles']=poblacion_nacional.drop('Año',axis=1)/1000
poblacion_por_provincia = {
    "Provincia": [
        "Buenos Aires", "CABA", "Catamarca", "Chaco", "Chubut", "Córdoba", 
        "Corrientes", "Entre Ríos", "Formosa", "Jujuy", "La Pampa", "La Rioja", 
        "Mendoza", "Misiones", "Neuquén", "Río Negro", "Salta", "San Juan", 
        "San Luis", "Santa Cruz", "Santa Fe", "Santiago del Estero", 
        "Tierra del Fuego", "Tucumán"
    ],
    "2009": [
        15355000, 2891000, 388000, 1082000, 483000, 3340000, 
        1013000, 1255000, 543000, 691000, 333000, 343000, 
        1765000, 1077000, 561000, 615000, 1245000, 700000, 
        443000, 243000, 3230000, 896000, 131000, 1495000
    ],
    "2015": [
        16659000, 3054000, 400000, 1143000, 566000, 3567000, 
        1070000, 1321000, 579000, 727000, 343000, 367000, 
        1885000, 1189000, 617000, 674000, 1333000, 738000, 
        476000, 320000, 3395000, 928000, 152000, 1592000
    ],
    "2020": [
        17541000, 3075000, 415000, 1204000, 618000, 3760000, 
        1120000, 1385000, 605000, 770000, 358000, 393000, 
        1990000, 1261000, 664000, 747000, 1424000, 781000, 
        508000, 365000, 3536000, 978000, 173000, 1703000
    ],
    "2025": [
        18125000, 3092000, 430000, 1250000, 660000, 3920000, 
        1160000, 1435000, 625000, 805000, 370000, 415000, 
        2075000, 1320000, 715000, 795000, 1495000, 820000, 
        535000, 405000, 3645000, 1020000, 195000, 1785000
    ]
}
hitos = {
    "Buenos Aires": [15355000, 16659000, 17541000, 18125000],
    "CABA": [2891000, 3054000, 3075000, 3092000],
    "Catamarca": [388000, 400000, 415000, 430000],
    "Chaco": [1082000, 1143000, 1204000, 1250000],
    "Chubut": [483000, 566000, 618000, 660000],
    "Córdoba": [3340000, 3567000, 3760000, 3920000],
    "Corrientes": [1013000, 1070000, 1120000, 1160000],
    "Entre Ríos": [1255000, 1321000, 1385000, 1435000],
    "Formosa": [543000, 579000, 605000, 625000],
    "Jujuy": [691000, 727000, 770000, 805000],
    "La Pampa": [333000, 343000, 358000, 370000],
    "La Rioja": [343000, 367000, 393000, 415000],
    "Mendoza": [1765000, 1885000, 1990000, 2075000],
    "Misiones": [1077000, 1189000, 1261000, 1320000],
    "Neuquén": [561000, 617000, 664000, 715000],
    "Río Negro": [615000, 674000, 747000, 795000],
    "Salta": [1245000, 1333000, 1424000, 1495000],
    "San Juan": [700000, 738000, 781000, 820000],
    "San Luis": [443000, 476000, 508000, 535000],
    "Santa Cruz": [243000, 320000, 365000, 405000],
    "Santa Fe": [3230000, 3395000, 3536000, 3645000],
    "Santiago del Estero": [896000, 928000, 978000, 1020000],
    "Tierra del Fuego": [131000, 152000, 173000, 195000],
    "Tucumán": [1495000, 1592000, 1703000, 1785000]
}

anios_hitos = [2009, 2015, 2020, 2025]
anios_completos = np.arange(2009, 2026)

# Generación del diccionario completo mediante interpolación
poblacion_anual = {"Provincia": []}
for anio in anios_completos:
    poblacion_anual[str(anio)] = []

for prov, valores in hitos.items():
    poblacion_anual["Provincia"].append(prov)
    # Interpolación lineal para obtener cada año intermedio
    interp_pob = np.interp(anios_completos, anios_hitos, valores)
    for i, anio in enumerate(anios_completos):
        poblacion_anual[str(anio)].append(int(interp_pob[i]))
poblacion_anual_por_provincia=pd.DataFrame(poblacion_anual)

poblacion_miles=poblacion_anual_por_provincia.drop('Provincia',axis=1)/1000
provincias=poblacion_anual_por_provincia['Provincia']
poblacion_por_provincia_miles=pd.concat([provincias,poblacion_miles],axis=1)
coordenadas_provincias = {
    "Provincia": [
        "Buenos Aires", "CABA", "Catamarca", "Chaco", "Chubut", "Córdoba", 
        "Corrientes", "Entre Ríos", "Formosa", "Jujuy", "La Pampa", "La Rioja", 
        "Mendoza", "Misiones", "Neuquén", "Río Negro", "Salta", "San Juan", 
        "San Luis", "Santa Cruz", "Santa Fe", "Santiago del Estero", 
        "Tierra del Fuego", "Tucumán"
    ],
    "Ciudad_Capital": [
        "La Plata", "CABA", "San Fernando del Valle de Catamarca", "Resistencia", "Rawson", "Córdoba",
        "Corrientes", "Paraná", "Formosa", "San Salvador de Jujuy", "Santa Rosa", "La Rioja",
        "Mendoza", "Posadas", "Neuquén", "Viedma", "Salta", "San Juan",
        "San Luis", "Río Gallegos", "Santa Fe", "Santiago del Estero",
        "Ushuaia", "San Miguel de Tucumán"
    ],
    "Latitud": [
        -34.9214, -34.6037, -28.4696, -27.4606, -43.3002, -31.4135,
        -27.4692, -31.7333, -26.1849, -24.1858, -36.6167, -29.4111,
        -32.8895, -27.3671, -38.9516, -40.8135, -24.7859, -31.5375,
        -33.2950, -51.6226, -31.6333, -27.7951, -54.8019, -26.8241
    ],
    "Longitud": [
        -57.9545, -58.3816, -65.7852, -58.9839, -65.1023, -64.1811,
        -58.8306, -60.5297, -58.1731, -65.2995, -64.2833, -66.8507,
        -68.8458, -55.8961, -68.0591, -62.9967, -65.4117, -68.5364,
        -66.3356, -69.2181, -60.7000, -64.2615, -68.3030, -65.2226
    ]
}
df_coords = pd.DataFrame(coordenadas_provincias)

eda_espacial = pd.merge(poblacion_por_provincia_miles, df_coords, on="Provincia")
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#VAB anual por provincia a traves del tiempo
VAB_anuales = pd.read_excel(
    "https://github.com/gianlucafran/Segmentacion-economica-de-Argentina-por-clustering/raw/refs/heads/datas/jurisdiccion_52sectores.xlsx",
    skiprows=4, 
    skipfooter=3,
    engine="openpyxl"
)


VAB_anuales = VAB_anuales.drop('Unnamed: 0', axis=1)

nombres_columnas_juris = [
    "Provincia", "2004", "2005", "2006", "2007", "2008", "2009", "2010", 
    "2011", "2012", "2013", "2014", "2015", "2016", "2017", "2018", 
    "2019", "2020", "2021", "2022", "2023"
]

VAB_anuales.columns = nombres_columnas_juris
VAB_anuales = VAB_anuales.drop(VAB_anuales.index[0])
VAB_anuales.dtypes
VAB_anuales['2022']=pd.to_numeric(VAB_anuales['2022'],errors='coerce')
VAB_anuales['2023']=pd.to_numeric(VAB_anuales['2023'],errors='coerce')
VAB_anuales['Provincia'] = VAB_anuales['Provincia'].replace('Ciudad de Buenos Aires', 'CABA')
#VAB_anuales = VAB_anuales.sort_values('Provincia').reset_index(drop=True)
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#VAB de provincias 2018 
VAB_por_cadena_provincias_2018=pd.read_csv("https://github.com/gianlucafran/Segmentacion-economica-de-Argentina-por-clustering/raw/refs/heads/datas/vab-por-cadenas-y-provincias-2018.csv",sep=';',encoding='latin1')
VAB_por_cadena_provincias_2018.dtypes
VAB_por_cadena_provincias_2018['valor']=VAB_por_cadena_provincias_2018['valor'].astype(str)

VAB_por_cadena_provincias_2018['valor'] = (
    VAB_por_cadena_provincias_2018['valor']
    .str.replace('.', '', regex=False)  
    .str.replace(',', '.', regex=False)
)
VAB_por_cadena_provincias_2018['valor']=pd.to_numeric(VAB_por_cadena_provincias_2018['valor'],errors='coerce')
VAB_por_cadena_provincias_2018['año']=pd.to_datetime(VAB_por_cadena_provincias_2018['año'],format='%Y')
VAB_por_cadena_provincias_2018['Categoría_id'].isnull()
VAB_por_cadena_provincias_2018['Categoría_id']=VAB_por_cadena_provincias_2018['Categoría_id'].fillna('0')
VAB_por_cadena_provincias_2018['Categoría_id']=VAB_por_cadena_provincias_2018['Categoría_id'].astype(int)
VAB_por_cadena_provincias_2018['Cadenas_id']=VAB_por_cadena_provincias_2018['Cadenas_id'].fillna('0')
VAB_por_cadena_provincias_2018['Cadenas_id']=VAB_por_cadena_provincias_2018['Cadenas_id'].astype(int)

#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#VAB de provincias 2018-2021 
VAB_provincias_2018_2021=pd.read_csv("https://github.com/gianlucafran/Segmentacion-economica-de-Argentina-por-clustering/raw/refs/heads/datas/vab-por-provincias-2018-2021.csv",sep=';',encoding='latin1')

print(VAB_provincias_2018_2021.dtypes)
VAB_provincias_2018_2021['valor'] = VAB_provincias_2018_2021['valor'].astype(str)
VAB_provincias_2018_2021['valor'] = (
    VAB_provincias_2018_2021['valor']
    .str.replace('.', '', regex=False)  
    .str.replace(',', '.', regex=False)
)

# 3. Ahora sí, tu línea de conversión funcionará perfecto
VAB_provincias_2018_2021['valor'] = pd.to_numeric(VAB_provincias_2018_2021['valor'], errors='coerce')

#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

#asalariados registrados sector privado sin estacionalidad
asalariados_sector_privado_sin_estacionalidad=pd.read_csv("https://github.com/gianlucafran/Segmentacion-economica-de-Argentina-por-clustering/raw/refs/heads/datas/asalariados-registrados-sector-privado-segun-provincia-datos-sin-estacionalidad.csv")
asalariados_sector_privado_sin_estacionalidad['indice_tiempo']=pd.to_datetime(asalariados_sector_privado_sin_estacionalidad['indice_tiempo'],format='%Y-%m-%d')
asalariados_sector_privado_sin_estacionalidad.dtypes
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#asalariados registrados sector privado con estacionalidad
asalariados_sector_privado_con_estacionalidad=pd.read_csv("https://github.com/gianlucafran/Segmentacion-economica-de-Argentina-por-clustering/raw/refs/heads/datas/asalariados-registrados-sector-privado-segun-provincia-datos-con-estacionalidad.csv")
asalariados_sector_privado_con_estacionalidad['indice_tiempo']=pd.to_datetime(asalariados_sector_privado_con_estacionalidad['indice_tiempo'],format='%Y-%m-%d')
asalariados_sector_privado_con_estacionalidad.dtypes
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

indice_salarios = pd.read_csv(
    "https://github.com/gianlucafran/Segmentacion-economica-de-Argentina-por-clustering/raw/refs/heads/datas/indice-salarios-periodicidad-mensual-base-octubre-2016.csv",
    skiprows=range(1, 13) 
)
indice_salarios.columns
indice_salarios.dtypes
indice_salarios['indice_tiempo']=pd.to_datetime(indice_salarios['indice_tiempo'],format='%Y-%m-%d')



#Datos procesados en base a la Encuesta Permanente de Hogares (EPH) del INDEC para los cuartos trimestres de cada año (excepto 2025, que usa el tercer trimestre por disponibilidad)

# Valores: % de la población total con empleo privado en blanco
historico_empleo_privado = pd.DataFrame([
    {"Provincia": "Buenos Aires", "2009": 11.2, "2014": 12.1, "2019": 11.8, "2022": 12.8, "2025": 12.5},
    {"Provincia": "CABA", "2009": 23.5, "2014": 24.8, "2019": 24.2, "2022": 24.1, "2025": 23.8},
    {"Provincia": "Catamarca", "2009": 6.8, "2014": 7.5, "2019": 6.5, "2022": 8.2, "2025": 8.5},
    {"Provincia": "Chaco", "2009": 5.8, "2014": 6.8, "2019": 6.1, "2022": 6.2, "2025": 6.4},
    {"Provincia": "Chubut", "2009": 16.5, "2014": 17.8, "2019": 16.2, "2022": 15.8, "2025": 15.5},
    {"Provincia": "Córdoba", "2009": 12.1, "2014": 12.9, "2019": 12.5, "2022": 13.2, "2025": 13.4},
    {"Provincia": "Corrientes", "2009": 6.5, "2014": 7.2, "2019": 7.0, "2022": 7.5, "2025": 7.8},
    {"Provincia": "Entre Ríos", "2009": 8.5, "2014": 9.2, "2019": 9.0, "2022": 9.5, "2025": 9.2},
    {"Provincia": "Formosa", "2009": 4.5, "2014": 5.2, "2019": 4.8, "2022": 5.1, "2025": 5.0},
    {"Provincia": "Jujuy", "2009": 8.2, "2014": 9.1, "2019": 8.5, "2022": 9.2, "2025": 9.5},
    {"Provincia": "La Pampa", "2009": 9.1, "2014": 10.2, "2019": 9.8, "2022": 10.5, "2025": 10.2},
    {"Provincia": "La Rioja", "2009": 7.2, "2014": 8.5, "2019": 7.8, "2022": 8.2, "2025": 8.4},
    {"Provincia": "Mendoza", "2009": 10.8, "2014": 11.5, "2019": 11.2, "2022": 11.5, "2025": 11.2},
    {"Provincia": "Misiones", "2009": 8.2, "2014": 9.1, "2019": 8.8, "2022": 9.1, "2025": 8.8},
    {"Provincia": "Neuquén", "2009": 15.2, "2014": 16.5, "2019": 18.2, "2022": 17.5, "2025": 18.8},
    {"Provincia": "Río Negro", "2009": 9.5, "2014": 10.8, "2019": 10.2, "2022": 10.8, "2025": 10.5},
    {"Provincia": "Salta", "2009": 7.2, "2014": 8.1, "2019": 7.5, "2022": 7.8, "2025": 8.0},
    {"Provincia": "San Juan", "2009": 9.2, "2014": 10.5, "2019": 9.8, "2022": 10.2, "2025": 9.8},
    {"Provincia": "San Luis", "2009": 10.5, "2014": 11.2, "2019": 10.8, "2022": 10.9, "2025": 10.5},
    {"Provincia": "Santa Cruz", "2009": 18.5, "2014": 19.8, "2019": 17.5, "2022": 16.8, "2025": 16.5},
    {"Provincia": "Santa Fe", "2009": 13.2, "2014": 14.1, "2019": 13.8, "2022": 14.1, "2025": 13.8},
    {"Provincia": "Santiago del Estero", "2009": 4.8, "2014": 5.8, "2019": 5.5, "2022": 5.8, "2025": 5.6},
    {"Provincia": "Tierra del Fuego", "2009": 17.2, "2014": 19.5, "2019": 16.8, "2022": 18.2, "2025": 17.8},
    {"Provincia": "Tucumán", "2009": 8.5, "2014": 9.2, "2019": 9.4, "2022": 10.1, "2025": 10.2}
])

historico_tasa_empleo=pd.DataFrame([
    {"Provincia": "Buenos Aires", "2009": 42.1, "2014": 42.5, "2019": 42.2, "2022": 42.9, "2025": 46.6},
    {"Provincia": "CABA", "2009": 50.8, "2014": 51.5, "2019": 51.5, "2022": 52.2, "2025": 51.8},
    {"Provincia": "Catamarca", "2009": 37.8, "2014": 38.5, "2019": 40.1, "2022": 41.6, "2025": 42.5},
    {"Provincia": "Chaco", "2009": 36.5, "2014": 37.8, "2019": 39.1, "2022": 39.4, "2025": 40.8},
    {"Provincia": "Chubut", "2009": 40.2, "2014": 41.5, "2019": 42.8, "2022": 41.1, "2025": 42.0},
    {"Provincia": "Córdoba", "2009": 41.5, "2014": 42.8, "2019": 44.1, "2022": 46.4, "2025": 46.9},
    {"Provincia": "Corrientes", "2009": 35.8, "2014": 36.8, "2019": 37.2, "2022": 38.0, "2025": 40.8},
    {"Provincia": "Entre Ríos", "2009": 39.8, "2014": 41.2, "2019": 42.5, "2022": 43.9, "2025": 44.8},
    {"Provincia": "Formosa", "2009": 34.2, "2014": 35.5, "2019": 37.0, "2022": 38.2, "2025": 40.8},
    {"Provincia": "Jujuy", "2009": 40.1, "2014": 41.8, "2019": 44.5, "2022": 47.5, "2025": 48.4},
    {"Provincia": "La Pampa", "2009": 41.2, "2014": 42.3, "2019": 44.1, "2022": 45.6, "2025": 46.5},
    {"Provincia": "La Rioja", "2009": 38.5, "2014": 39.8, "2019": 41.2, "2022": 43.2, "2025": 44.1},
    {"Provincia": "Mendoza", "2009": 43.2, "2014": 44.0, "2019": 45.1, "2022": 47.6, "2025": 46.3},
    {"Provincia": "Misiones", "2009": 40.8, "2014": 41.2, "2019": 42.5, "2022": 44.1, "2025": 40.8},
    {"Provincia": "Neuquén", "2009": 40.1, "2014": 41.5, "2019": 43.2, "2022": 45.1, "2025": 46.0},
    {"Provincia": "Río Negro", "2009": 38.9, "2014": 40.2, "2019": 41.1, "2022": 41.6, "2025": 42.5},
    {"Provincia": "Salta", "2009": 38.2, "2014": 39.1, "2019": 41.2, "2022": 42.5, "2025": 43.4},
    {"Provincia": "San Juan", "2009": 39.5, "2014": 40.8, "2019": 42.1, "2022": 43.1, "2025": 43.5},
    {"Provincia": "San Luis", "2009": 40.2, "2014": 41.5, "2019": 43.8, "2022": 44.0, "2025": 44.4},
    {"Provincia": "Santa Cruz", "2009": 41.5, "2014": 42.8, "2019": 44.2, "2022": 42.6, "2025": 43.5},
    {"Provincia": "Santa Fe", "2009": 42.8, "2014": 43.1, "2019": 44.5, "2022": 48.8, "2025": 48.6},
    {"Provincia": "Santiago del Estero", "2009": 36.1, "2014": 37.5, "2019": 39.8, "2022": 41.2, "2025": 42.1},
    {"Provincia": "Tierra del Fuego", "2009": 44.5, "2014": 45.2, "2019": 46.1, "2022": 46.1, "2025": 47.0},
    {"Provincia": "Tucumán", "2009": 39.5, "2014": 40.2, "2019": 41.5, "2022": 45.2, "2025": 46.1}
])

tasa_empleo_privado_2018 = pd.Series([
    11.9, 24.3, 6.7, 6.2, 16.5, 12.6, 7.0, 9.0, 4.9, 8.6, 9.9, 7.9, 
    11.3, 8.9, 17.9, 10.3, 7.6, 9.9, 10.9, 18.0, 13.9, 5.6, 17.3, 9.4
])
"""fuente:"Institución": "Ministerio de Trabajo, Empleo y Seguridad Social (MTEySS) - OEDE",
    "Base de Datos": "SIPA (Sistema Integrado Previsional Argentino)",
    "Metodología": "Puestos de trabajo asalariados registrados del sector privado sobre proyección poblacional INDEC 2018",
    "Referencia": "Informes de Panorama Productivo del CEP-XXI"""

poblacion_por_provincia_miles['Provincia'].items
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#cadenas productivas 2022
data_provincias = {
    "Provincia": [
        "Buenos Aires", "CABA", "Catamarca", "Chaco", "Chubut", "Córdoba", 
        "Corrientes", "Entre Ríos", "Formosa", "Jujuy", "La Pampa", "La Rioja", 
        "Mendoza", "Misiones", "Neuquén", "Río Negro", "Salta", "San Juan", 
        "San Luis", "Santa Cruz", "Santa Fe", "Santiago del Estero", 
        "Tierra del Fuego", "Tucumán"
    ],
    "VAB_Nacional_Pct": [
        30.2, 22.1, 0.5, 1.1, 1.8, 8.6, 
        1.2, 2.5, 0.4, 0.7, 0.9, 0.4, 
        4.2, 1.8, 3.4, 2.0, 1.6, 1.2, 
        0.8, 2.0, 9.3, 0.9, 0.7, 2.0
    ],
    "VAB_Agro_Pct": [
        12.5, 3.0, 17.0, 18.2, 16.4, 21.7, 
        20.1, 37.0, 9.1, 11.4, 22.6, 24.0, 
        16.4, 28.8, 3.0, 27.6, 22.9, 15.1, 
        21.9, 5.5, 29.5, 29.8, 7.5, 18.7
    ],
    "VAB_Energia_Pct": [
        5.8, 4.5, 15.6, 1.6, 20.4, 5.6, 
        1.1, 3.7, 1.9, 8.6, 29.2, 1.6, 
        22.4, 3.8, 61.0, 18.1, 9.0, 14.6, 
        2.3, 68.3, 2.1, 2.7, 28.2, 1.2
    ],
    "VAB_Ind_Pct": [
        25.2, 15.2, 12.2, 18.2, 20.3, 19.7, 
        17.9, 12.7, 20.1, 15.1, 8.2, 13.3, 
        12.4, 19.5, 9.4, 8.6, 13.7, 22.6, 
        23.4, 4.6, 20.5, 15.8, 23.9, 14.8
    ],
    "VAB_Serv_Pct": [
        56.5, 77.3, 55.2, 62.0, 42.9, 53.0, 
        60.9, 46.6, 68.9, 64.9, 40.0, 61.1, 
        48.8, 47.9, 26.6, 45.7, 54.4, 47.7, 
        52.4, 21.6, 47.9, 51.7, 40.4, 65.3
    ],
    "Cadena_Principal": [
        "Comercio", "Comercio", "Comercio", "Comercio", "Comercio", "Comercio",
        "Comercio", "Comercio", "Comercio", "Comercio", "Comercio", "Comercio",
        "Hidrocarburos", "Yerba Mate", "Hidrocarburos", "Comercio", "Comercio", "Comercio",
        "Comercio", "Hidrocarburos", "Comercio", "Comercio", "Hidrocarburos", "Comercio"
    ],
    "Impacto_Covid_2020": [
        -8.0, -9.2, -7.0, -4.2, -5.7, -6.1, 
        -5.1, -5.8, -6.7, -7.9, -7.4, -8.9, 
        -8.5, -6.5, -5.9, -7.2, -5.3, -7.3, 
        -12.0, -12.1, -7.8, -1.9, -10.8, -7.5
    ]
}

# Validación rápida
cadenas_productivas_2022 = pd.DataFrame(data_provincias)
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

# Datos extraídos manualmente del informe "Sectores productivos relevantes.pdf"
data = [
    # Tucumán
    {"Provincia": "Tucumán", "Sector": "Azúcar", "Ranking": 1, "Valor": "1.198,4 miles de TM/vc", "Participación": "70,0%"},
    {"Provincia": "Tucumán", "Sector": "Limón", "Ranking": 1, "Valor": "1.815,0 miles de tn", "Participación": "78,4%"},
    {"Provincia": "Tucumán", "Sector": "Oleaginosas (soja)", "Ranking": 9, "Valor": "515,0 miles de tn", "Participación": "1,1%"},
    {"Provincia": "Tucumán", "Sector": "Tabaco (Burley)", "Ranking": 2, "Valor": "6,2 miles de tn", "Participación": "30,9%"},
    
    # Tierra del Fuego
    {"Provincia": "Tierra del Fuego", "Sector": "Industria", "Ranking": 10, "Valor": "1.545,9 millones de $", "Participación": "1,3%"},
    {"Provincia": "Tierra del Fuego", "Sector": "Turismo (hotelería)", "Ranking": 12, "Valor": "894,1 miles de noches", "Participación": "2,5%"},
    {"Provincia": "Tierra del Fuego", "Sector": "Hidrocarburos (gas natural)", "Ranking": 5, "Valor": "2.279,8 millones de m³", "Participación": "4,5%"},
    {"Provincia": "Tierra del Fuego", "Sector": "Pesca marítima", "Ranking": 4, "Valor": "29,4 miles de tn", "Participación": "6,8%"},

    # Santiago del Estero
    {"Provincia": "Santiago del Estero", "Sector": "Cereales (maíz)", "Ranking": 8, "Valor": "1.551,1 miles de tn", "Participación": "2,7%"},
    {"Provincia": "Santiago del Estero", "Sector": "Algodón", "Ranking": 1, "Valor": "595,0 miles de tn", "Participación": "46,9%"},
    {"Provincia": "Santiago del Estero", "Sector": "Ganadería bovina", "Ranking": 10, "Valor": "1.129,6 miles de cabezas", "Participación": "2,2%"},
    {"Provincia": "Santiago del Estero", "Sector": "Ganadería caprina", "Ranking": 4, "Valor": "475,5 miles de cabezas", "Participación": "11,5%"},

    # Santa Fe
    {"Provincia": "Santa Fe", "Sector": "Oleaginosas (aceite soja)", "Ranking": 1, "Valor": "7.640,5 miles de tn", "Participación": "91,0%"},
    {"Provincia": "Santa Fe", "Sector": "Industria de la carne", "Ranking": 2, "Valor": "2.339,9 miles de cabezas", "Participación": "16,8%"},
    {"Provincia": "Santa Fe", "Sector": "Lácteos (leche cruda)", "Ranking": 2, "Valor": "3.283,0 millones de litros", "Participación": "31,0%"},
    {"Provincia": "Santa Fe", "Sector": "Maquinaria agrícola", "Ranking": 2, "Valor": "1.905,8 unidades", "Participación": "20,3%"},
    {"Provincia": "Santa Fe", "Sector": "Siderurgia (laminados no planos)", "Ranking": 1, "Valor": "1.509,9 miles de tn", "Participación": "100,0%"},

    # Santa Cruz
    {"Provincia": "Santa Cruz", "Sector": "Minería", "Ranking": 1, "Valor": "1.789,0 millones de USD", "Participación": "38,1%"},
    {"Provincia": "Santa Cruz", "Sector": "Hidrocarburos (Petróleo crudo)", "Ranking": 3, "Valor": "3.847,8 miles de m³", "Participación": "9,4%"},
    {"Provincia": "Santa Cruz", "Sector": "Pesca Marítima (Calamar illex)", "Ranking": 3, "Valor": "39,5 miles de tn", "Participación": "25,6%"},

    # San Luis
    {"Provincia": "San Luis", "Sector": "Industria", "Ranking": 7, "Valor": "2.238,6 millones de $", "Participación": "1,9%"},
    {"Provincia": "San Luis", "Sector": "Ganadería bovina", "Ranking": 9, "Valor": "1.336,3 miles de cabezas", "Participación": "2,6%"},
    {"Provincia": "San Luis", "Sector": "Cereales (maíz)", "Ranking": 6, "Valor": "2.024,7 miles de tn", "Participación": "3,5%"},
    {"Provincia": "San Luis", "Sector": "Oleaginosas (soja)", "Ranking": 10, "Valor": "410,1 miles de tn", "Participación": "0,9%"},

    # San Juan
    {"Provincia": "San Juan", "Sector": "Minería", "Ranking": 2, "Valor": "1.501,0 millones de USD", "Participación": "32,0%"},
    {"Provincia": "San Juan", "Sector": "Vinos", "Ranking": 2, "Valor": "1.370,7 miles de hl", "Participación": "12,6%"},
    {"Provincia": "San Juan", "Sector": "Olivo", "Ranking": 4, "Valor": "13,1 miles de tn", "Participación": "17,0%"},

    # Salta
    {"Provincia": "Salta", "Sector": "Minería", "Ranking": 4, "Valor": "315,0 millones de USD", "Participación": "6,7%"},
    {"Provincia": "Salta", "Sector": "Hidrocarburos (gas natural)", "Ranking": 6, "Valor": "1.228,9 millones de m³", "Participación": "2,4%"},
    {"Provincia": "Salta", "Sector": "Azúcar", "Ranking": 3, "Valor": "111,3 miles de tn", "Participación": "6,5%"},
    {"Provincia": "Salta", "Sector": "Tabaco (Virginia)", "Ranking": 1, "Valor": "30,8 miles de tn", "Participación": "51,5%"},
    {"Provincia": "Salta", "Sector": "Turismo (hotelería)", "Ranking": 9, "Valor": "974,1 miles de noches", "Participación": "2,7%"},

    # Río Negro
    {"Provincia": "Río Negro", "Sector": "Peras y Manzanas", "Ranking": 1, "Valor": "29.429,0 hectáreas", "Participación": "77,6%"},
    {"Provincia": "Río Negro", "Sector": "Petróleo Crudo", "Ranking": 5, "Valor": "1.128,3 miles de m³", "Participación": "2,8%"},
    {"Provincia": "Río Negro", "Sector": "Gas Natural", "Ranking": 7, "Valor": "1.191,6 millones de m³", "Participación": "2,3%"},
    {"Provincia": "Río Negro", "Sector": "Turismo (Hotelería)", "Ranking": 3, "Valor": "3.117,0 miles de noches", "Participación": "8,7%"},

    # Neuquén
    {"Provincia": "Neuquén", "Sector": "Gas natural", "Ranking": 1, "Valor": "23.830,7 millones de m³", "Participación": "58,4%"},
    {"Provincia": "Neuquén", "Sector": "Petróleo crudo", "Ranking": 1, "Valor": "34.780,4 miles de m³", "Participación": "68,5%"},
    {"Provincia": "Neuquén", "Sector": "Peras y manzanas", "Ranking": 2, "Valor": "4.770,0 hectáreas", "Participación": "12,6%"},
    {"Provincia": "Neuquén", "Sector": "Turismo (hotelería)", "Ranking": 15, "Valor": "582,4 miles de noches", "Participación": "1,6%"},

    # Misiones
    {"Provincia": "Misiones", "Sector": "Forestal (implantado)", "Ranking": 1, "Valor": "5.709,2 miles de tn", "Participación": "41,5%"},
    {"Provincia": "Misiones", "Sector": "Yerba mate", "Ranking": 1, "Valor": "838,2 miles de tn", "Participación": "84,9%"},
    {"Provincia": "Misiones", "Sector": "Tabaco (Burley)", "Ranking": 1, "Valor": "13,2 miles de tn", "Participación": "65,4%"},
    {"Provincia": "Misiones", "Sector": "Turismo (hotelería)", "Ranking": 4, "Valor": "1.567,1 miles de noches", "Participación": "4,4%"},

    # Mendoza
    {"Provincia": "Mendoza", "Sector": "Vinos", "Ranking": 1, "Valor": "8.792,7 miles de hl", "Participación": "80,9%"},
    {"Provincia": "Mendoza", "Sector": "Hidrocarburos (petróleo)", "Ranking": 2, "Valor": "6.265,1 miles de m³", "Participación": "21,0%"},
    {"Provincia": "Mendoza", "Sector": "Durazno y ciruela", "Ranking": 1, "Valor": "28,4 miles de tn", "Participación": "82,9%"},
    {"Provincia": "Mendoza", "Sector": "Olivo", "Ranking": 2, "Valor": "15,8 miles de tn", "Participación": "20,5%"},

    # La Pampa
    {"Provincia": "La Pampa", "Sector": "Cereales (maíz)", "Ranking": 4, "Valor": "3.760,6 miles de tn", "Participación": "6,5%"},
    {"Provincia": "La Pampa", "Sector": "Oleaginosas (girasol)", "Ranking": 2, "Valor": "508,9 miles de tn", "Participación": "13,1%"},
    {"Provincia": "La Pampa", "Sector": "Ganadería bovina", "Ranking": 6, "Valor": "2.966,7 miles de cabezas", "Participación": "5,7%"},
    {"Provincia": "La Pampa", "Sector": "Hidrocarburos (petróleo)", "Ranking": 6, "Valor": "727,8 miles de m³", "Participación": "1,8%"},

    # Jujuy
    {"Provincia": "Jujuy", "Sector": "Tabaco (Virginia)", "Ranking": 2, "Valor": "28,8 miles de tn", "Participación": "35,7%"},
    {"Provincia": "Jujuy", "Sector": "Azúcar", "Ranking": 2, "Valor": "401,4 miles de tn", "Participación": "23,5%"},
    {"Provincia": "Jujuy", "Sector": "Minería", "Ranking": 3, "Valor": "752,0 millones USD", "Participación": "16,0%"},
    {"Provincia": "Jujuy", "Sector": "Legumbres (poroto)", "Ranking": 3, "Valor": "38,0 miles de tn", "Participación": "8,0%"},

    # Formosa
    {"Provincia": "Formosa", "Sector": "Ganadería bovina", "Ranking": 8, "Valor": "1.596,9 miles de cabezas", "Participación": "3,1%"},
    {"Provincia": "Formosa", "Sector": "Forestal (nativo)", "Ranking": 5, "Valor": "60,0 miles de tn", "Participación": "8,3%"},
    {"Provincia": "Formosa", "Sector": "Arroz", "Ranking": 4, "Valor": "70,6 miles de tn", "Participación": "5,6%"},

    # Entre Ríos
    {"Provincia": "Entre Ríos", "Sector": "Avícola", "Ranking": 1, "Valor": "375,0 millones de cabezas", "Participación": "50,7%"},
    {"Provincia": "Entre Ríos", "Sector": "Cítricos", "Ranking": 1, "Valor": "29.315,0 hectáreas", "Participación": "50,2%"},
    {"Provincia": "Entre Ríos", "Sector": "Arroz", "Ranking": 2, "Valor": "455,0 miles de tn", "Participación": "36,0%"},
    {"Provincia": "Entre Ríos", "Sector": "Trigo", "Ranking": 3, "Valor": "2,2 millones de tn", "Participación": "13,9%"},
    {"Provincia": "Entre Ríos", "Sector": "Ganadería bovina", "Ranking": 4, "Valor": "4.352,0 miles de cabezas", "Participación": "8,4%"},

    # Chubut
    {"Provincia": "Chubut", "Sector": "Aluminio", "Ranking": 1, "Valor": "440,9 miles de tn", "Participación": "100,0%"},
    {"Provincia": "Chubut", "Sector": "Pesca (Langostino)", "Ranking": 1, "Valor": "181,7 miles de tn", "Participación": "81,7%"},
    {"Provincia": "Chubut", "Sector": "Ganadería Ovina", "Ranking": 1, "Valor": "3.114,0 miles de cabezas", "Participación": "25,0%"},
    {"Provincia": "Chubut", "Sector": "Hidrocarburos (Petróleo)", "Ranking": 2, "Valor": "7.426,0 miles de m³", "Participación": "18,2%"},

    # Corrientes
    {"Provincia": "Corrientes", "Sector": "Arroz", "Ranking": 1, "Valor": "511,9 miles de tn", "Participación": "40,5%"},
    {"Provincia": "Corrientes", "Sector": "Yerba mate", "Ranking": 2, "Valor": "148,8 miles de tn", "Participación": "15,1%"},
    {"Provincia": "Corrientes", "Sector": "Forestal (implantado)", "Ranking": 2, "Valor": "4.169,7 miles de tn", "Participación": "30,3%"},
    {"Provincia": "Corrientes", "Sector": "Ganadería bovina", "Ranking": 5, "Valor": "4.364,3 miles de cabezas", "Participación": "8,3%"},

    # Córdoba
    {"Provincia": "Córdoba", "Sector": "Maní", "Ranking": 1, "Valor": "1.130,1 miles de tn", "Participación": "76,2%"},
    {"Provincia": "Córdoba", "Sector": "Maíz", "Ranking": 1, "Valor": "20,6 millones de tn", "Participación": "35,9%"},
    {"Provincia": "Córdoba", "Sector": "Lácteos", "Ranking": 1, "Valor": "3.717,2 millones de litros", "Participación": "35,1%"},
    {"Provincia": "Córdoba", "Sector": "Soja", "Ranking": 2, "Valor": "12,7 millones de tn", "Participación": "26,3%"},
    {"Provincia": "Córdoba", "Sector": "Automotriz", "Ranking": 2, "Valor": "178,6 miles de unidades", "Participación": "29,3%"},

    # Chaco
    {"Provincia": "Chaco", "Sector": "Forestal (nativo)", "Ranking": 1, "Valor": "416,1 miles de tn", "Participación": "57,4%"},
    {"Provincia": "Chaco", "Sector": "Algodón", "Ranking": 3, "Valor": "241,7 miles de tn", "Participación": "19,0%"},
    {"Provincia": "Chaco", "Sector": "Ganadería bovina", "Ranking": 7, "Valor": "2.328,4 miles de cabezas", "Participación": "4,5%"},

    # Catamarca
    {"Provincia": "Catamarca", "Sector": "Minería", "Ranking": 5, "Valor": "281,0 millones de USD", "Participación": "6,0%"},
    {"Provincia": "Catamarca", "Sector": "Olivo", "Ranking": 3, "Valor": "15,5 miles de ha", "Participación": "20,0%"},
    {"Provincia": "Catamarca", "Sector": "Vinos", "Ranking": 6, "Valor": "40,0 miles de hl", "Participación": "0,6%"},

    # CABA
    {"Provincia": "CABA", "Sector": "Turismo (hotelería)", "Ranking": 1, "Valor": "8.955,9 miles de noches", "Participación": "25,1%"},
    {"Provincia": "CABA", "Sector": "Industria farmacéutica", "Ranking": 2, "Valor": "17.515,0 empleos", "Participación": "40,8%"},
    {"Provincia": "CABA", "Sector": "Construcción", "Ranking": 2, "Valor": "1.520,1 miles de tn", "Participación": "11,8%"},
    {"Provincia": "CABA", "Sector": "Servicios culturales", "Ranking": 2, "Valor": "2.202,4 (indeterminado)", "Participación": "27,9%"},

    # Buenos Aires
    {"Provincia": "Buenos Aires", "Sector": "Siderurgia", "Ranking": 1, "Valor": "2.310,7 miles de tn", "Participación": "100,0%"},
    {"Provincia": "Buenos Aires", "Sector": "Petroquímica", "Ranking": 1, "Valor": "875,7 miles de tn", "Participación": "100,0%"},
    {"Provincia": "Buenos Aires", "Sector": "Automotriz", "Ranking": 1, "Valor": "391,5 miles de unidades", "Participación": "64,1%"},
    {"Provincia": "Buenos Aires", "Sector": "Ganadería bovina", "Ranking": 1, "Valor": "7.154,7 miles de cabezas", "Participación": "51,4%"},
    {"Provincia": "Buenos Aires", "Sector": "Soja", "Ranking": 1, "Valor": "14,9 millones de tn", "Participación": "30,9%"},
    {"Provincia": "Buenos Aires", "Sector": "Maíz", "Ranking": 2, "Valor": "17,9 millones de tn", "Participación": "31,1%"},
    {"Provincia": "Buenos Aires", "Sector": "Hidrocarburos (Refinación)", "Ranking": 1, "Valor": "22.170,3 miles de m³", "Participación": "74,3%"}
]

sectores_2024 = pd.DataFrame(data)
sectores_2024= sectores_2024.sort_values(by='Provincia').reset_index(drop=True)


#-----------------------------------------------------------EDA por dataset------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------Contexto Macros--------------------------------------------------------------------------------------------------
#poblacion nacional, indice salarios

poblacion_nacional.columns
import matplotlib.pyplot as plt
plt.plot(poblacion_nacional['Año'],poblacion_nacional['Poblacion_Miles'],color='green')
plt.scatter(poblacion_nacional['Año'],poblacion_nacional['Poblacion_Miles'],color='green')
plt.xlabel('Años')
plt.ylabel('Poblacion en miles')
plt.title('Poblacion de la Argentina (2009-2025)')


import seaborn as sns
eda_espacial.columns
df_long = poblacion_por_provincia_miles.melt(
    id_vars=['Provincia'], 
    var_name='Año', 
    value_name='Poblacion'
)

df_long['Año'] = df_long['Año'].astype(int)
plt.figure(figsize=(14, 8))
sns.lineplot(data=df_long, x='Año', y='Poblacion', hue='Provincia', marker='o')
plt.title('Evolución de la Población por Provincia (2009-2025)')
plt.xlabel('Año')
plt.ylabel('Población (en miles)')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()



años = [str(a) for a in range(2009, 2026)]
totales_nacionales = eda_espacial[años].sum()
for año in años:
    eda_espacial[f'pct_{año}'] = (eda_espacial[año] / totales_nacionales[año]) * 100


import geopandas as gpd
#cambiar color
mapa_argentina = gpd.read_file("https://github.com/gianlucafran/Segmentacion-economica-de-Argentina-por-clustering/raw/refs/heads/datas/ar.json")

mapa_argentina['name_norm'] = mapa_argentina['name'].str.lower().str.strip()
eda_espacial['prov_norm'] = eda_espacial['Provincia'].str.lower().str.strip()
mapa_final = mapa_argentina.merge(eda_espacial, left_on='name_norm', right_on='prov_norm')

def graficar_simulacion_limpia(año):
    col_pct = f'pct_{año}'
    fig, ax = plt.subplots(figsize=(10, 15))
    mapa_final.plot(
        column=col_pct,
        cmap='plasma',
        linewidth=0.5,
        ax=ax,
        edgecolor='black',
        legend=True,
        legend_kwds={'label': f"% de Población Nacional ({año})", 'orientation': "horizontal", 'pad': 0.02}
    )
    
    ajustes = {
        'CABA': (1.5, 0.5),
        'Santa Fe': (-1.0, 0.0),      # Se mueve a la izquierda (oeste)
        'Entre Ríos': (1.2, -0.5),    # Se mueve a la derecha (este)
        'Salta': (-1.2, 0.5),         # Se mueve al noroeste
        'Jujuy': (-0.5, 1.2),         # Se mueve al norte
        'Chaco': (0.0, -1.0),         # Se mueve hacia abajo para no pisar a Corrientes
        'Tucumán': (-1.0, -0.5)       # Ajuste extra por cercanía
    }
    
    for idx, row in eda_espacial.iterrows():
        nombre = row['Provincia']
        x, y = row['Longitud'], row['Latitud']
        
        if nombre in ajustes:
            off_x, off_y = ajustes[nombre]
            x_label, y_label = x + off_x, y + off_y
            
            ax.annotate('', xy=(x, y), xytext=(x_label, y_label),
                        arrowprops=dict(arrowstyle='-', color='gray', lw=0.5, alpha=0.5))
        else:
            x_label, y_label = x, y

        ax.text(
            x_label, y_label, 
            f"{nombre}\n{row[col_pct]:.1f}%", 
            fontsize=7, 
            ha='center', 
            fontweight='bold',
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2')
        )

    plt.title(f"Mapa Demográfico Argentina - Año {año}\n(Etiquetas ajustadas para evitar superposición)", fontsize=15)
    ax.set_axis_off()
    plt.show()

for año in años:    
    graficar_simulacion_limpia(año)

indice_salarios.columns
indice_salarios_privados=indice_salarios[['indice_tiempo', 'indice_salarios','indice_salarios_registrado',
       'indice_salarios_registrado_sector_privado',
       'indice_salarios_no_registrado_sector_privado']]
estadistico_descriptivo_indice_salarios_privados=indice_salarios_privados.describe()
desviacion_estandar_indice_salarios_privados=estadistico_descriptivo_indice_salarios_privados.loc['std'].drop('indice_tiempo')
for std in desviacion_estandar_indice_salarios_privados.items():
    print(f'El indice salarial en los siguientes aspectos tiene una varianza de {std}')

nombres_indices_privados = [
    'indice_salarios', 
    'indice_salarios_registrado',
    'indice_salarios_registrado_sector_privado',
    'indice_salarios_no_registrado_sector_privado'
]
for indices in nombres_indices_privados:
    indices_limpios = indices.replace('indice_salarios_', '').replace('indice_salarios', 'General').replace('_', ' ').title()
    plt.figure(figsize=(10, 5))
    plt.scatter(indice_salarios_privados['indice_tiempo'], indice_salarios_privados[indices], s=10, alpha=0.5)
    plt.plot(indice_salarios_privados['indice_tiempo'], indice_salarios_privados[indices], linewidth=1)    
    plt.xlabel('Fecha')
    plt.ylabel('Valor del Índice')
    plt.title(f'Evolución Salarial: {indices_limpios} (2016-2025)')


import statsmodels.api as sm

for indice in nombres_indices_privados:
    # 1. Preparación de la serie y nombre limpio
    serie_datos = indice_salarios_privados[indice]
    nombre_limpio = indice.replace('indice_salarios_', '').replace('indice_salarios', 'General').replace('_', ' ').title()
    
    # 2. Aplicación del Filtro HP (λ=1600 para datos mensuales)
    ciclo, tendencia = sm.tsa.filters.hpfilter(serie_datos, lamb=1600)
    
    # 3. Visualización Profesional
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    # Gráfico Superior: Serie Original vs Tendencia
    # CORRECCIÓN: El eje X debe ser 'indice_tiempo'
    ax1.plot(indice_salarios_privados['indice_tiempo'], serie_datos, 
             label=f'Índice: {nombre_limpio}', alpha=0.3, color='gray', linestyle='--')
    ax1.plot(indice_salarios_privados['indice_tiempo'], tendencia, 
             label='Tendencia Estructural (HP)', color='blue', linewidth=2.5)
    
    ax1.set_title(f'Análisis de Tendencia: {nombre_limpio}\n(Filtro Hodrick-Prescott 2016-2025)', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Gráfico Inferior: El Ciclo (Desviaciones)
    ax2.plot(indice_salarios_privados['indice_tiempo'], ciclo, 
             label='Componente Cíclico (Variaciones)', color='red')
    ax2.axhline(0, color='black', linewidth=1.2) # Línea base en cero
    
    ax2.set_title('Fluctuaciones respecto a la Tendencia (Ciclo)', fontsize=12)
    ax2.set_xlabel('Fecha')
    ax2.set_ylabel('Desviación')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    plt.figure(figsize=(10, 5))
    sns.histplot(ciclo, bins=30, kde=True, color='purple', alpha=0.6)    
    plt.axvline(0, color='black', linestyle='--', linewidth=2)    
    plt.title(f'Distribución de Volatilidad: {nombre_limpio}', fontsize=14)
    plt.xlabel('Desviación respecto a la Tendencia')
    plt.ylabel('Frecuencia (Meses)')    
    plt.grid(True, alpha=0.2)
    plt.show()
    
    # 3. Guardarlos en el DataFrame para comparar
    indice_salarios_privados['industria_tendencia'] = tendencia
    indice_salarios_privados['industria_ciclo'] = ciclo




#-----------------------------------------------------------Empleo Privado---------------------------------------------------------------

#Empleo con estacionalidad vs sin estacionalidad y asalariados sector privado con estacionalidad vs sin estacionalidad
#asalariados por provincia con estacionalidad
descripcion_estadistica_asalariados_estacionalidad=asalariados_sector_privado_con_estacionalidad.describe()
desviacion_estandar_estacionalidad=descripcion_estadistica_asalariados_estacionalidad.loc['std'].drop('indice_tiempo')
for std in desviacion_estandar_estacionalidad.items():
    print(f" Desviacion estandar por Provincia: {std}±")

import matplotlib.pyplot as plt,seaborn as sns


# Lista de columnas proporcionada
nombres_provincias = ['Buenos Aires','CABA','Catamarca','Chaco','Chubut','Cordoba',
                           'Corrientes','Entre ríos','Formosa','Jujuy','La Pampa','La Rioja','Mendoza',
                            'Misiones','Neuquen','Río negro','Salta','San Juan','San Luis','Santa Cruz','Santa Fe',
                           'Santiago del estero','Tierra de fuego','Tucuman']


asalariados_estacionalidad_copia=asalariados_sector_privado_con_estacionalidad.drop('indice_tiempo',axis=1).copy()
asalariados_estacionalidad_copia.columns=nombres_provincias
plt.figure(figsize=(10,5))
matriz_corr_asalariados_estacionalidad=asalariados_estacionalidad_copia.corr(numeric_only=True)
sns.heatmap(matriz_corr_asalariados_estacionalidad,annot=True,cmap='coolwarm',fmt='.2f')
plt.title('Correlación entre provincias en el trabajo privado con estacionalidad históricamente')
asalariados_sector_privado_con_estacionalidad.columns


asalariados_xprovincias = ['asalariados_priv_buenos_aires',
    'asalariados_priv_caba', 'asalariados_priv_catamarca', 'asalariados_priv_chaco', 
    'asalariados_priv_chubut', 'asalariados_priv_cordoba', 'asalariados_priv_corrientes',
    'asalariados_priv_entre_rios', 'asalariados_priv_formosa', 'asalariados_priv_jujuy', 
    'asalariados_priv_la_pampa', 'asalariados_priv_la_rioja', 'asalariados_priv_mendoza',
    'asalariados_priv_misiones', 'asalariados_priv_neuquen', 'asalariados_priv_rio_negro', 
    'asalariados_priv_salta', 'asalariados_priv_san_juan', 'asalariados_priv_san_luis',
    'asalariados_priv_santa_cruz', 'asalariados_priv_santa_fe', 'asalariados_priv_santiago_estero', 
    'asalariados_priv_tierra_fuego', 'asalariados_priv_tucuman'
]
# Configuración global de estilo
sns.set_style("darkgrid")

for provincia in asalariados_xprovincias:
    plt.figure(figsize=(10, 5))
    
    nombre_limpio = provincia.replace('asalariados_priv_', '').replace('_', ' ').title()
    
    
    plt.plot(asalariados_sector_privado_con_estacionalidad['indice_tiempo'], 
             asalariados_sector_privado_con_estacionalidad[provincia], 
             color='blue', linewidth=1, alpha=0.7)
    
    plt.scatter(asalariados_sector_privado_con_estacionalidad['indice_tiempo'], 
                asalariados_sector_privado_con_estacionalidad[provincia], 
                s=8, color='blue')
    
    plt.xlabel('Años', fontsize=10)
    plt.ylabel('Asalariados (en miles)', fontsize=10)
    plt.title(f'Evolución del Empleo Privado con estacionalidad: {nombre_limpio}', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
for provincia in asalariados_xprovincias:
    nombre_limpio = provincia.replace('asalariados_priv_', '').replace('_', ' ').title()   
    idx_max = asalariados_sector_privado_con_estacionalidad[provincia].idxmax()
    idx_min = asalariados_sector_privado_con_estacionalidad[provincia].idxmin()
    valor_max = asalariados_sector_privado_con_estacionalidad.loc[idx_max, provincia]
    valor_min = asalariados_sector_privado_con_estacionalidad.loc[idx_min, provincia]
    fecha_max = asalariados_sector_privado_con_estacionalidad.loc[idx_max, 'indice_tiempo']
    fecha_min = asalariados_sector_privado_con_estacionalidad.loc[idx_min, 'indice_tiempo']
    print(f"{nombre_limpio} tuvo su máximo de {valor_max} mil asalariados el {fecha_max}")
    print(f"{nombre_limpio} tuvo su mínimo de {valor_min} mil asalariados el {fecha_min}")
    print("-" * 50)

#----------------------------------------------------------------------------------------------------------------------------
#Asalariados por provincia sin estacionalidad

estadistico_descriptivo_asalariados_sin_estacionalidad=asalariados_sector_privado_sin_estacionalidad.describe()
desviacion_estandar_sin_estacionalidad=estadistico_descriptivo_asalariados_sin_estacionalidad.loc['std'].drop('indice_tiempo')
asalariados_sin_estacionalidad_copia=asalariados_sector_privado_sin_estacionalidad.drop('indice_tiempo',axis=1).copy()
asalariados_sin_estacionalidad_copia.columns=nombres_provincias
plt.figure(figsize=(10,5))
matriz_corr_asalariados_sin_estacionalidad=asalariados_sin_estacionalidad_copia.corr(numeric_only=True)
sns.heatmap(matriz_corr_asalariados_sin_estacionalidad,annot=True,cmap='coolwarm',fmt='.2f')
plt.title('Correlación entre provincias en el trabajo privado sin estacionalidad históricamente')
for std in desviacion_estandar_sin_estacionalidad.items():
    print(f" Desviacion estandar por Provincia: {std}±")
asalariados_sector_privado_sin_estacionalidad.columns
asalariados_xprovincias_sn_estacionalidad=['asalariados_priv_sin_estac_buenos_aires',
       'asalariados_priv_sin_estac_caba',
       'asalariados_priv_sin_estac_catamarca',
       'asalariados_priv_sin_estac_chaco', 'asalariados_priv_sin_estac_chubut',
       'asalariados_priv_sin_estac_cordoba',
       'asalariados_priv_sin_estac_corrientes',
       'asalariados_priv_sin_estac_entre_rios',
       'asalariados_priv_sin_estac_formosa',
       'asalariados_priv_sin_estac_jujuy',
       'asalariados_priv_sin_estac_la_pampa',
       'asalariados_priv_sin_estac_la_rioja',
       'asalariados_priv_sin_estac_mendoza',
       'asalariados_priv_sin_estac_misiones',
       'asalariados_priv_sin_estac_neuquen',
       'asalariados_priv_sin_estac_rio_negro',
       'asalariados_priv_sin_estac_salta',
       'asalariados_priv_sin_estac_san_juan',
       'asalariados_priv_sin_estac_san_luis',
       'asalariados_priv_sin_estac_santa_cruz',
       'asalariados_priv_sin_estac_santa_fe',
       'asalariados_priv_sin_estac_santiago_estero',
       'asalariados_priv_sin_estac_tierra_fuego',
       'asalariados_priv_sin_estac_tucuman']


for provincia in asalariados_xprovincias_sn_estacionalidad:
    plt.figure(figsize=(10, 5))
    
    nombre_limpio = provincia.replace('asalariados_priv_sin_estac', '').replace('_', ' ').title()
    
    
    plt.plot(asalariados_sector_privado_sin_estacionalidad['indice_tiempo'], 
             asalariados_sector_privado_sin_estacionalidad[provincia], 
             color='blue', linewidth=1, alpha=0.7)
    
    plt.scatter(asalariados_sector_privado_sin_estacionalidad['indice_tiempo'], 
                asalariados_sector_privado_sin_estacionalidad[provincia], 
                s=8, color='blue')
    
    plt.xlabel('Años', fontsize=10)
    plt.ylabel('Asalariados (en miles)', fontsize=10)
    plt.title(f'Evolución del Empleo Privado sin estacionalidad: {nombre_limpio}', fontsize=14, fontweight='bold')

for provincia in asalariados_xprovincias_sn_estacionalidad:
    # 1. Definir el nombre limpio para el print
    nombre_limpio_sin_estacionalidad = provincia.replace('asalariados_priv_sin_estac_', '').replace('_', ' ').title()    
    
    # 2. Obtener los índices de los valores extremos en el DataFrame desestacionalizado
    idx_max = asalariados_sector_privado_sin_estacionalidad[provincia].idxmax()
    idx_min = asalariados_sector_privado_sin_estacionalidad[provincia].idxmin()
    
    # 3. Extraer los VALORES numéricos usando los índices
    valor_max = asalariados_sector_privado_sin_estacionalidad.loc[idx_max, provincia]
    valor_min = asalariados_sector_privado_sin_estacionalidad.loc[idx_min, provincia]
    
    # 4. Extraer las FECHAS usando los mismos índices
    fecha_max = asalariados_sector_privado_sin_estacionalidad.loc[idx_max, 'indice_tiempo']
    fecha_min = asalariados_sector_privado_sin_estacionalidad.loc[idx_min, 'indice_tiempo']
    
    print(f"{nombre_limpio_sin_estacionalidad} (Sin Estacionalidad):")
    print(f"  - Máximo: {valor_max} mil asalariados el {fecha_max}")
    print(f"  - Mínimo: {valor_min} mil asalariados el {fecha_min}")
    print("-" * 50)

#----------------------------------------------------------------------------------------------------------------------------

#empleo con estacionalidad por sectores  en el país
empleo_con_estacionalidad_2009_2025=empleo_con_estacionalidad.iloc[52:117]
empleo_con_estacionalidad_2009_2025=empleo_con_estacionalidad_2009_2025.reset_index(drop=True)
fechas_estac=empleo_con_estacionalidad_2009_2025['indice_tiempo']
numeros_empleos=empleo_con_estacionalidad_2009_2025.drop('indice_tiempo',axis=1)
numeros_empleos_en_miles=numeros_empleos/1000
empleo_con_estacionalidad_sectores = pd.concat([fechas_estac, numeros_empleos_en_miles], axis=1)
descripcion_estadistica_empleo_con_estacionalidad_sectores=empleo_con_estacionalidad_sectores.describe()
estadistico_descriptivo=empleo_con_estacionalidad_2009_2025.describe()
fechas_estadistico=estadistico_descriptivo['indice_tiempo']
estadistico_descriptivo_numeros=estadistico_descriptivo.drop('indice_tiempo',axis=1)/1000
estadistico_descriptivo_asalariados_xsector=pd.merge(fechas_estadistico,estadistico_descriptivo_numeros,left_index=True,right_index=True,how='inner')
desviacion_estandar_xsector=estadistico_descriptivo_asalariados_xsector.loc['std'].drop('indice_tiempo')
for std in desviacion_estandar_xsector.items():
    print(f"Sector: {std}±")

#grafico_barras_sector=sns.barplot(data=empleo_con_estacionalidad_sectores,x='indice_tiempo',y='empleo_registrado_priv_total',hue=emple)
empleo_con_estacionalidad_sectores.columns
empleado_sectores=empleo_con_estacionalidad_sectores.iloc[:,1:-1]
sectores=['empleo_registrado_priv_agricultura_ganaderia_pesca',
       'empleo_registrado_priv_mineria_petroleo',
       'empleo_registrado_priv_industria',
       'empleo_registrado_priv_electricidad_gas_agua',
       'empleo_registrado_priv_construccion',
       'empleo_registrado_priv_comercio', 'empleo_registrado_priv_servicios']

#promedio de asalariados anual
promedio_anual = empleo_con_estacionalidad_sectores.groupby(
    empleo_con_estacionalidad_sectores['indice_tiempo'].dt.year
).mean()
promedio_anual.columns
print(promedio_anual.head(10))
nuevos_nombres=['Año','Asalariados agricultura, ganadería y pesca','Asalariados minería y pretoleo','Asalariados industria',
                'Asalariados electricidad, gas y agua','Asalariados construcción','Asalariados comercio','Asalariados servicios','Asalariados totales']



promedio_anual.columns=nuevos_nombres
promedio_anual.columns
sectores_seleccionados = promedio_anual.iloc[:, 1:-1]
df_final_grafico = pd.concat([promedio_anual[['Año']], sectores_seleccionados], axis=1)

df_tidy = df_final_grafico.melt(
    id_vars='Año', 
    var_name='Categoría', 
    value_name='Miles_Asalariados'
)

df_tidy['Año'] = df_tidy['Año'].astype(str)

plt.figure(figsize=(12, 15)) 
sns.set_style("whitegrid")

grafico = sns.barplot(
    data=df_tidy,
    x='Miles_Asalariados', # Valor numérico en X
    y='Año',               # Categoría temporal en Y
    hue='Categoría',       
    palette='tab10',
    orient='h'             
)

# 5. Personalización
plt.title("Evolución del Empleo Promedio Anual por Sector", fontsize=16)
plt.xlabel("Miles de Asalariados")
plt.ylabel("Año")
plt.legend(title="Sectores Económicos", bbox_to_anchor=(1.01, 1), loc='upper left')
plt.tight_layout()
plt.show()
empleo_con_estacionalidad_sectores_pie=empleo_con_estacionalidad_sectores.columns
empleo_con_estacionalidad_sectores.columns=nuevos_nombres
promedio_historico_asalariados_xsector=empleo_con_estacionalidad_sectores.iloc[:,1:-1].mean()
# Si 'datos_torta' es la serie que calculamos antes
promedio_historico_asalariados_xsector=pd.DataFrame(promedio_historico_asalariados_xsector)

empleo_con_estacionalidad_sectores.columns = nuevos_nombres

# 2. Calculamos el promedio (ESTO DEVUELVE UNA SERIE 1D, ¡NO LO CONVIERTAS A DATAFRAME!)
promedio_historico = empleo_con_estacionalidad_sectores.iloc[:, 1:-1].mean()

# 3. Configuración del gráfico
plt.figure(figsize=(12, 8))
colores = plt.cm.Paired.colors

# IMPORTANTE: Solo un llamado a plt.pie y con los datos en 1D
wedges, texts, autotexts = plt.pie(
    promedio_historico, # <--- Esto es una Serie (1D), ahora sí funciona
    autopct='%1.1f%%', 
    startangle=140, 
    colors=colores,
    pctdistance=0.85
)

# 4. Corregir la Leyenda
plt.legend(
    wedges, 
    promedio_historico.index, # <--- Usamos el INDEX para los nombres de la leyenda
    title="Sectores Económicos",
    loc="center left",
    bbox_to_anchor=(1, 0, 0.5, 1)
)

plt.title("Estructura Promedio del Empleo Privado (2009-2025)", fontsize=15)
plt.tight_layout()
plt.show()

#relacion empleo privado sectores(df: promedio anual) x area y poblacion nacional x año

poblacion_nacional['Poblacion_Miles'] = poblacion_nacional['Poblacion_Argentina_Millones'] * 1000

promedio_anual.columns
sectores_historicos_etiquetas=['Asalariados agricultura, ganadería y pesca',
       'Asalariados minería y pretoleo', 'Asalariados industria',
       'Asalariados electricidad, gas y agua', 'Asalariados construcción',
       'Asalariados comercio', 'Asalariados servicios', 'Asalariados totales']

lista_de_años=['2009',
'2010',
'2011',
'2012',
'2013',
'2014',
'2015',
'2016',
'2017',
'2018',
'2019',
'2020',
'2021',
'2022',
'2023',
'2024',
'2025']
import numpy as np

vector_poblacion_anual=np.array(poblacion_nacional['Poblacion_Miles'])

for sector in sectores_historicos_etiquetas:
    promedio=(promedio_anual[sector]/vector_poblacion_anual)*100
    print(f"\nEl sector de {sector} tuvo una proporcion de:")  
    print(f"{promedio}%")
    print("respecto a la poblacion de la nación a lo largo de los años indicados")
    print("-" * 50)
#mencionar pico y descrpcion estadistica
estadistico_descriptivo_promedio_anual_asalariados=promedio_anual.describe()
desviacion_estandar_promedio_anual_asalariados=estadistico_descriptivo_promedio_anual_asalariados.loc['std'].drop('Año')
for std in desviacion_estandar_promedio_anual_asalariados.items():
    print(std)
    

plt.figure(figsize=(10,5))
matriz_corr_promedio_anual=promedio_anual.corr(numeric_only=True)
matriz_corr_promedio_anual=matriz_corr_promedio_anual.drop('Asalariados totales',axis=1)
matriz_corr_promedio_anual=matriz_corr_promedio_anual.drop('Asalariados totales',axis=0)
sns.heatmap(matriz_corr_promedio_anual,annot=True,cmap='coolwarm',fmt='.2f')
plt.title('Correlación entre sectores de trabajo históricamente')

#----------------------------------------------------------------------------------------------------------------------------
#Empleo sin estacionalidad por sector en el país 
empleo_sin_estacionalidad_2009_2025=empleo_sin_estacionalidad.iloc[52:117]
empleo_sin_estacionalidad_2009_2025=empleo_sin_estacionalidad_2009_2025.reset_index(drop=True)
fechas_estac=empleo_sin_estacionalidad_2009_2025['indice_tiempo']
numeros_empleos_sin_estacionalidad=empleo_sin_estacionalidad_2009_2025.drop('indice_tiempo',axis=1)
numeros_empleos_en_miles_sin_estacionalidad=numeros_empleos_sin_estacionalidad/1000
empleo_sin_estacionalidad_sectores = pd.concat([fechas_estac, numeros_empleos_en_miles_sin_estacionalidad], axis=1)
descripcion_estadistica_empleo_sin_estacionalidad_sectores=empleo_sin_estacionalidad_sectores.describe()
desviacion_estandar_xsector_sin_estacionalidad=descripcion_estadistica_empleo_sin_estacionalidad_sectores.loc['std'].drop('indice_tiempo')
for std in desviacion_estandar_xsector_sin_estacionalidad.items():
    print(f"Sector: {std}±")

empleado_sectores_sin_estacionalidad=empleo_sin_estacionalidad_sectores.iloc[:,1:-1]
sectores=['empleo_registrado_priv_agricultura_ganaderia_pesca',
       'empleo_registrado_priv_mineria_petroleo',
       'empleo_registrado_priv_industria',
       'empleo_registrado_priv_electricidad_gas_agua',
       'empleo_registrado_priv_construccion',
       'empleo_registrado_priv_comercio', 'empleo_registrado_priv_servicios']

#promedio de asalariados anual
promedio_anual_sin_estacionalidad = empleo_sin_estacionalidad_sectores.groupby(
    empleo_sin_estacionalidad_sectores['indice_tiempo'].dt.year
).mean()
promedio_anual_sin_estacionalidad.columns
print(promedio_anual_sin_estacionalidad.head(10))
promedio_anual_sin_estacionalidad.columns=nuevos_nombres
promedio_anual_sin_estacionalidad.columns
sectores_seleccionados_sin_estacionalidad = promedio_anual_sin_estacionalidad.iloc[:, 1:-1]
df_final_grafico_sin_estacionalidad = pd.concat([promedio_anual_sin_estacionalidad[['Año']], sectores_seleccionados_sin_estacionalidad], axis=1)
df_tidy_sin_estacionalidad= df_final_grafico_sin_estacionalidad.melt(
    id_vars='Año', 
    var_name='Categoría', 
    value_name='Miles_Asalariados'
)

df_tidy_sin_estacionalidad['Año'] = df_tidy_sin_estacionalidad['Año'].astype(str)

plt.figure(figsize=(12, 15)) 
sns.set_style("whitegrid")

grafico_sin_estacionalidad = sns.barplot(
    data=df_tidy_sin_estacionalidad,
    x='Miles_Asalariados', # Valor numérico en X
    y='Año',               # Categoría temporal en Y
    hue='Categoría',       
    palette='tab10',
    orient='h'             
)
plt.title("Evolución del Empleo Promedio Anual por Sector sin estacionalidad", fontsize=16)
plt.xlabel("Miles de Asalariados")
plt.ylabel("Año")
plt.legend(title="Sectores Económicos", bbox_to_anchor=(1.01, 1), loc='upper left')
plt.tight_layout()
plt.show()

empleo_sin_estacionalidad_sectores_pie=empleo_sin_estacionalidad_sectores.columns
empleo_sin_estacionalidad_sectores.columns=nuevos_nombres
promedio_historico_asalariados_xsector_sin_estacionalidad=empleo_sin_estacionalidad_sectores.iloc[:,1:-1].mean()
# Si 'datos_torta' es la serie que calculamos antes
promedio_historico_asalariados_xsector_sin_estacionalidad=pd.DataFrame(promedio_historico_asalariados_xsector_sin_estacionalidad)

empleo_sin_estacionalidad_sectores.columns = nuevos_nombres
promedio_historico_sin_estacionalidad = empleo_sin_estacionalidad_sectores.iloc[:, 1:-1].mean()

# 3. Configuración del gráfico
plt.figure(figsize=(12, 8))
colores = plt.cm.Paired.colors

# IMPORTANTE: Solo un llamado a plt.pie y con los datos en 1D
wedges, texts, autotexts = plt.pie(
    promedio_historico_sin_estacionalidad, # <--- Esto es una Serie (1D), ahora sí funciona
    autopct='%1.1f%%', 
    startangle=140, 
    colors=colores,
    pctdistance=0.85
)

# 4. Corregir la Leyenda
plt.legend(
    wedges, 
    promedio_historico_sin_estacionalidad.index, # <--- Usamos el INDEX para los nombres de la leyenda
    title="Sectores Económicos",
    loc="center left",
    bbox_to_anchor=(1, 0, 0.5, 1)
)

plt.title("Estructura Promedio del Empleo Privado sin estacionalidad(2009-2025)", fontsize=15)
plt.tight_layout()
plt.show()
for sector in sectores_historicos_etiquetas:
    promedio_sin_estacionalidad=(promedio_anual_sin_estacionalidad[sector]/vector_poblacion_anual)*100
    print(f"\nEl sector de {sector} tuvo una proporcion de:")  
    print(f"{promedio_sin_estacionalidad}%")
    print("respecto a la poblacion de la nación a lo largo de los años indicados")
    print("-" * 50)
#mencionar pico y descrpcion estadistica
estadistico_descriptivo_promedio_anual_asalariados_sin_estacionalidad=promedio_anual_sin_estacionalidad.describe()
desviacion_estandar_promedio_anual_asalariados_sin_estacionalidad=estadistico_descriptivo_promedio_anual_asalariados_sin_estacionalidad.loc['std'].drop('Año')
for std in desviacion_estandar_promedio_anual_asalariados.items():
    print(std)
plt.figure(figsize=(10,5))
matriz_corr_promedio_anual_sin_estacionalidad=promedio_anual_sin_estacionalidad.corr(numeric_only=True)
sns.heatmap(matriz_corr_promedio_anual_sin_estacionalidad,annot=True,cmap='coolwarm',fmt='.2f')
plt.title('Correlación entre sectores de trabajo históricamente sin estacionalidad')


#------------------------------------------------------------Producción VAB------------------------------------------------------------------------------------
#VAB_anuales, VAB_provincias_2018_2021, VAB_por_cadena_provincias_2018, #Tasa de empleo historico
#calcular la proporcion de la poblacion por año mediante tasa de ocupacion y a partir de ello hacer la operación:
    #tasa_sector_privado=asalariados_privados/proporcion_poblacional_tasa_ocupación

porcentajes_tasa_empleo=historico_tasa_empleo.drop('Provincia',axis=1)/100
porcentajes_empleo_xprovincia_total=pd.concat([provincias,porcentajes_tasa_empleo],axis=1)
porcentaje_historico_privado=historico_empleo_privado.drop('Provincia',axis=1)/100
porcentajes_empleo_privado_xprovincia=pd.concat([provincias,porcentaje_historico_privado],axis=1)
#poblacion_por_provincia_miles
añitos=['2009','2014','2019','2022']
for año in añitos:
    proporciones=poblacion_por_provincia_miles[añitos]*porcentajes_empleo_xprovincia_total

asalariados_sin_provincia=proporciones.drop(['2025', 'Provincia'],axis=1)
asalariados_totales_2009_2022=pd.concat([provincias,asalariados_sin_provincia],axis=1)

for año in añitos:
    proporciones_privadas=poblacion_por_provincia_miles[añitos]*porcentajes_empleo_privado_xprovincia

asalariados_sin_provincia_privado=proporciones_privadas.drop(['2025', 'Provincia'],axis=1)
asalariados_privados_2009_2022=pd.concat([provincias,asalariados_sin_provincia_privado],axis=1)
asalariados_privados_2009_2022.columns
plt.figure(figsize=(12, 8))
df_heatmap = asalariados_privados_2009_2022.set_index('Provincia')

# 2. Creamos el gráfico
plt.figure(figsize=(10, 12))
sns.heatmap(df_heatmap, 
            annot=True,   
            cmap="YlGnBu",  
            fmt=".1f",       
            linewidths=.5,
            cbar_kws={'label': 'Tasa de Empleo en miles de asalariados'})

plt.title('Evolución de la Tasa de Empleo por Provincia (2009-2022)', fontsize=15)
plt.xlabel('Año de Medición')
plt.ylabel('Jurisdicción')
plt.show()
provincias_VAB=['CABA', 'Buenos Aires', 'Catamarca', 'Córdoba', 'Corrientes',
       'Chaco', 'Chubut', 'Entre Ríos', 'Formosa', 'Jujuy', 'La Pampa',
       'La Rioja', 'Mendoza', 'Misiones', 'Neuquén', 'Río Negro', 'Salta',
       'San Juan', 'San Luis', 'Santa Cruz', 'Santa Fe',
       'Santiago del Estero', 'Tucumán', 'Tierra del Fuego']
años_VAB=["2004", "2005" ,"2006", "2007", "2008" ,"2009" ,"2010" ,"2011", "2012" ,"2013" ,"2014" ,"2015" ,"2016", "2017", "2018", "2019", "2020", "2021", "2022" ,"2023" ]
plt.figure(figsize=(15, 8))

for provincia in provincias_VAB:
    # Filtramos la fila de la provincia y seleccionamos solo las columnas de años
    fila_provincia = VAB_anuales[VAB_anuales['Provincia'] == provincia]
    valores_vab = fila_provincia[años_VAB].values.flatten()
    
    # Graficamos
    plt.plot(años_VAB, valores_vab, label=provincia, marker='o', markersize=4)

plt.xticks(rotation=45)
plt.title('Evolución Temporal del VAB por Provincia (2004-2023)')
plt.xlabel('Año')
plt.ylabel('VAB en miles de pesos del 2004')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left') # Leyenda afuera para que no tape
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
fechas_eje = pd.to_datetime(años_VAB, format='%Y')

for provincia in provincias_VAB:
    # 1. Preparación de la serie para la provincia actual
    # Extraemos la fila y la convertimos en un array unidimensional
    fila_provincia = VAB_anuales[VAB_anuales['Provincia'] == provincia]
    
    # Verificación de seguridad por si una provincia no está en el DF
    if fila_provincia.empty:
        continue
        
    serie_datos = fila_provincia[años_VAB].values.flatten().astype(float)
    
    # 2. Aplicación del Filtro HP 
    # IMPORTANTE: Lambda = 6.25 es el estándar para datos ANUALES. 
    # (1600 es para mensuales, 14400 para trimestrales)
    ciclo, tendencia = sm.tsa.filters.hpfilter(serie_datos, lamb=6.25)
    
    # 3. Visualización Profesional
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    # --- Gráfico Superior: VAB Original vs Tendencia ---
    ax1.plot(fechas_eje, serie_datos, 
             label=f'VAB Real: {provincia}', alpha=0.5, color='gray', linestyle='--', marker='o', markersize=3)
    ax1.plot(fechas_eje, tendencia, 
             label='Tendencia de Largo Plazo (HP)', color='blue', linewidth=2.5)
    
    ax1.set_title(f'Análisis de Tendencia del VAB: {provincia}\n(Filtro Hodrick-Prescott $\\lambda=6.25$)', fontsize=14)
    ax1.set_ylabel('Miles de $pesos del 2004 (VAB)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # --- Gráfico Inferior: El Ciclo (Recesiones y Expansiones) ---
    # Rellenamos el área para ver mejor las crisis (rojo) y bonanzas (verde)
    ax2.plot(fechas_eje, ciclo, label='Componente Cíclico', color='red')
    ax2.fill_between(fechas_eje, ciclo, 0, where=(ciclo < 0), color='red', alpha=0.2, label='Recesión/Caída')
    ax2.fill_between(fechas_eje, ciclo, 0, where=(ciclo > 0), color='green', alpha=0.2, label='Expansión/Recuperación')
    ax2.axhline(0, color='black', linewidth=1.2)
    
    ax2.set_title(f'Ciclos Económicos: {provincia} (Desviación respecto a la tendencia)', fontsize=12)
    ax2.set_xlabel('Año')
    ax2.set_ylabel('Desviación del VAB')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # --- Histograma de Volatilidad ---
    plt.figure(figsize=(10, 5))
    sns.histplot(ciclo, bins=10, kde=True, color='purple', alpha=0.6) # bins=10 porque son pocos datos (20 años)
    plt.axvline(0, color='black', linestyle='--', linewidth=2)    
    plt.title(f'Distribución de Volatilidad Económica: {provincia} (2004-2023)', fontsize=14)
    plt.xlabel('Magnitud del Shock (Desviación del VAB)')
    plt.ylabel('Frecuencia (Años)')    
    plt.grid(True, alpha=0.2)
    plt.show()

        
#que aporte tiene el sector proivado al VAB?
#los asalariados totales aportan formalmente un 100% del VAB, entonces que proporción lo hace el sector privado?
#proporciones asalariados privados/asalariados totales
porcentaje_trabajo_privado_vs_publico=asalariados_privados_2009_2022.drop('Provincia',axis=1)/asalariados_totales_2009_2022.drop('Provincia',axis=1)
VAB_provincias_2009=VAB_anuales['2009'].iloc[:-2]
VAB_provincias_2014=VAB_anuales['2014'].iloc[:-2]
VAB_provincias_2019=VAB_anuales['2019'].iloc[:-2]
VAB_provincias_2022=VAB_anuales['2022'].iloc[:-2]
VAB_2009_2022=pd.concat([VAB_provincias_2009,VAB_provincias_2014,VAB_provincias_2019,VAB_provincias_2022],axis=1)
VAB_2009_2022=VAB_2009_2022.reset_index(drop=True)
orden_index=pd.DataFrame([
    'CABA', 'Buenos Aires', 'Catamarca', 'Córdoba', 'Corrientes', 
    'Chaco', 'Chubut', 'Entre Ríos', 'Formosa', 'Jujuy', 'La Pampa', 
    'La Rioja', 'Mendoza', 'Misiones', 'Neuquén', 'Río Negro', 'Salta', 
    'San Juan', 'San Luis', 'Santa Cruz', 'Santa Fe', 
    'Santiago del Estero', 'Tucumán', 'Tierra del Fuego'
])
VAB_2009_2022=pd.concat([orden_index,VAB_2009_2022],axis=1)
orden_provincias = [
    'Buenos Aires', 'CABA', 'Catamarca', 'Chaco', 'Chubut', 'Córdoba',
    'Corrientes', 'Entre Ríos', 'Formosa', 'Jujuy', 'La Pampa',
    'La Rioja', 'Mendoza', 'Misiones', 'Neuquén', 'Río Negro', 'Salta',
    'San Juan', 'San Luis', 'Santa Cruz', 'Santa Fe',
    'Santiago del Estero', 'Tierra del Fuego', 'Tucumán'
]

VAB_2009_2022[0] = pd.Categorical(
    VAB_2009_2022[0],
    categories=orden_provincias,
    ordered=True
)
VAB_2009_2022 = VAB_2009_2022.sort_values(0).reset_index(drop=True)
VAB_privado=VAB_2009_2022*porcentaje_trabajo_privado_vs_publico
VAB_privado=pd.concat([provincias,VAB_privado],axis=1)
VAB_sector_privado=VAB_privado.drop(0,axis=1)#en miles de pesos del 2004
VAB_total_nacional_2009_2022=VAB_sector_privado.sum()
VAB_total_nacional_2009_2022=VAB_total_nacional_2009_2022.iloc[1:]
#que porcentaje de la economía VAB sel sector provado representa cada provincia por año?"""
totales_nacionales = VAB_total_nacional_2009_2022[0] # Extraemos la columna de valores
participacion_vab_privado = VAB_sector_privado.set_index('Provincia').div(totales_nacionales, axis=1) * 100
estadistico_descriptivo_vab_privado=participacion_vab_privado.describe()
desviacion_estandar_vab_privado=estadistico_descriptivo_vab_privado.loc['std']
for año, std in zip(añitos, desviacion_estandar_vab_privado):
    print(f"En {año}, la dispersión del VAB privado fue de: ${std:,.2f} miles pesos del 2004")
for año in añitos:
    mayor_menor=participacion_vab_privado.sort_values(by=año,ascending=True)
    plt.figure(figsize=(10,8))
    plt.barh(mayor_menor.index, mayor_menor[año], color='skyblue')
    plt.xlabel('Participación en el VAB Privado Nacional (%)')
    plt.title(f'Ranking de Participación Provincial al VAB  {año}')
    plt.grid(axis='x', linestyle='--', alpha=0.7)


#VAB por provincias 2018
sectores= [
    'Agroindustriales', 
    'Energía y minería', 
    'Industria manufacturera', 
    'Servicios'
]
df_provincias_limpio = VAB_por_cadena_provincias_2018[
    (VAB_por_cadena_provincias_2018['alcance_nombre'] != 'Argentina') & 
    (VAB_por_cadena_provincias_2018['Categoría_desc'].isin(sectores))
].copy()
nombres_provincias_2018=['BUENOS AIRES', 'CAPITAL FEDERAL', 'CATAMARCA', 'CORDOBA',
       'CORRIENTES', 'CHACO', 'CHUBUT', 'ENTRE RIOS', 'FORMOSA', 'JUJUY',
       'LA PAMPA', 'LA RIOJA', 'MENDOZA', 'MISIONES', 'NEUQUEN',
       'RIO NEGRO', 'SALTA', 'SAN JUAN', 'SAN LUIS', 'SANTA CRUZ',
       'SANTA FE', 'SANTIAGO DEL ESTERO', 'TUCUMAN', 'TIERRA DEL FUEGO']

def giro_provincial(provincia_nombre):
    # Filtramos la provincia (asume que df_provincias_limpio existe globalmente)
    prov = df_provincias_limpio[df_provincias_limpio['alcance_nombre'] == provincia_nombre.upper()].copy()
    
    # Seleccionamos columnas y calculamos totales
    prov = prov[['Categoría_desc', 'Cadenas_desc', 'valor']]
    total_vab_prov = prov['valor'].sum()
    
    # Calculamos la participación y ordenamos de mayor a menor
    prov['Participación_Interna_%'] = (prov['valor'] / total_vab_prov) * 100
    prov = prov.sort_values(by='Participación_Interna_%', ascending=False)
    
    return prov

def giros_dominantes(provincia_nombre):
    prov = df_provincias_limpio[df_provincias_limpio['alcance_nombre'] == provincia_nombre.upper()].copy()
    
    # Seleccionamos columnas y calculamos totales
    prov = prov[['Categoría_desc', 'Cadenas_desc', 'valor']]
    total_vab_prov = prov['valor'].sum()
    
    # Calculamos la participación y ordenamos de mayor a menor
    prov['Participación_Interna_%'] = (prov['valor'] / total_vab_prov) * 100
    prov = prov.sort_values(by='Participación_Interna_%', ascending=False)
    df=pd.DataFrame(prov)
    df=prov.drop(['Categoría_desc','valor'],axis=1)
    df=df[df['Participación_Interna_%'] > 1]
    return df
    
giros_dominantes('Santa Fe')
    
    
    
    
def grafico_giro_provincial(df_prov, nombre_prov):
    # 1. Filtramos sectores irrelevantes (< 1%) para limpiar el gráfico
    df_filtrado = df_prov[df_prov['Participación_Interna_%'] > 1].copy()
    
    # 2. Ordenamos ascendente para que barh() ponga la más grande arriba
    df_filtrado = df_filtrado.sort_values(by='Participación_Interna_%', ascending=True)

    plt.figure(figsize=(10, 10))
    plt.barh(df_filtrado['Cadenas_desc'], df_filtrado['Participación_Interna_%'], color='teal')
    
    # 3. Estética y etiquetas
    plt.xlabel('Participación en el VAB Provincial (%)')
    plt.title(f'Giro Económico: {nombre_prov}\n(Cadenas con impacto > 1%)', fontsize=14)
    plt.grid(axis='x', linestyle='--', alpha=0.4)
    
    # Añadimos el texto de los porcentajes
    for i, v in enumerate(df_filtrado['Participación_Interna_%']):
        plt.text(v + 0.2, i, f"{v:.1f}%", va='center', fontsize=9)

    plt.tight_layout()
    plt.show() # O plt.savefig(f"{nombre_prov}.png")

for provincia in nombres_provincias_2018:
    df_prov=giro_provincial(provincia)
    grafico_giro_provincial(df_prov, provincia)
giros_por_provincia = {}

for provincia in nombres_provincias_2018:
    # Generamos el análisis individual
    df_individual = giro_provincial(provincia)
    
    # Guardamos en el diccionario usando el nombre de la provincia como clave
    giros_por_provincia[provincia] = df_individual
    
df_total = pd.concat(giros_por_provincia, names=["Provincia"])
df_total = df_total.reset_index(level=0)
cadenas_relevantes = df_total.loc[
    df_total["Participación_Interna_%"] > 1,
    "Cadenas_desc"
].unique()
df_filtrado = df_total[df_total["Cadenas_desc"].isin(cadenas_relevantes)].copy()
df_cluster = df_filtrado.pivot_table(
    index="Provincia",
    columns="Cadenas_desc",
    values="Participación_Interna_%",
    fill_value=0
)
df_cluster = df_cluster.reset_index()
tasa_empleo_privado_2018.name = 'Tasa_Empleo_Privado_2018'
#df_cluster=pd.concat([df_cluster,tasa_empleo_privado_2018],axis=1)
df_cluster['Provincia'].unique()
X = df_cluster.drop(columns=["Provincia"], errors="ignore")

# Calculamos matriz de correlación
correlacion_cadenas = X.corr()

def obtener_relaciones_top(df, n):
    df_numeric = df.select_dtypes(include=[np.number])
    if 'Provincia' in df_numeric.columns:
        df_numeric = df_numeric.drop('Provincia', axis=1)
    corr = df_numeric.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    upper = corr.where(mask) 
    top_corr = upper.unstack()    
    top_corr.index.names = ['Variable_A', 'Variable_B']
    top_corr = top_corr.dropna().reset_index()
    top_corr.columns = ['Var_1', 'Var_2', 'Correlación']
    top_corr['Fuerza'] = top_corr['Correlación'].abs()
    
    return top_corr.sort_values(by='Fuerza', ascending=False).head(n)

top_15 = obtener_relaciones_top(df_cluster, n=20)
print(top_15)
sectores_produccion=['Algodón textil', 'Aluminio', 'Aparatos de uso doméstico',
       'Arrocera', 'Automotriz y autopartista', 'Avícola', 'Azucarera',
       'Bienes de capital', 'Bovina', 'Cebada', 'Comercio', 'Construcción',
       'Cítricos dulces', 'Educación', 'Electrónica', 'Energía eléctrica',
       'Forestal, papel y muebles', 'Girasol', 'Hidrocarburos',
       'Industrias culturales', 'Legumbres', 'Limón', 'Láctea', 'Maicera',
       'Maní', 'Maquinaria agrícola', 'Medicamentos', 'Minería metalífera',
       'Minería no metalífera', 'Olivícola', 'Ovina', 'Peras y Manzanas',
       'Pesca', 'Plástica', 'Porcina', 'Quimica básica', 'Químicos de consumo',
       'Salud', 'Servicios empresariales', 'Servicios financieros',
       'Siderurgia', 'Software y servicios informáticos', 'Sojera',
       'Tabacalera', 'Telecomunicaciones', 'Transporte y logística',
       'Triguera', 'Turismo', 'Vitivinícola', 'Yerba mate']

for sector in sectores_produccion:
    if sector!=sector:
        sns.relplot(data=df_cluster,x=sector,y=sector)
        
        
corr_pearson = df_cluster.drop('Provincia',axis=1).corr(method='pearson')

# 2. Matriz No-Lineal (Spearman)
corr_spearman = df_cluster.drop('Provincia',axis=1).corr(method='spearman')

# 3. Calculamos la diferencia
diferencia = (corr_spearman - corr_pearson).abs()

# 4. Buscamos dónde la diferencia es grande (> 0.15 es sospechoso)
print("Pares de variables que son CURVAS (No lineales):")
print(diferencia[diferencia > 0.15].stack().dropna().head(10))
promedio_error = diferencia.mean().mean()

print(f"Diferencia Promedio: {promedio_error:.4f}")

if promedio_error < 0.1:
    print("Los datos son suficientemente LINEALES.")
else:
    print("Hay relaciones CURVAS importantes. Mejor usar Spearman.")


def obtener_relaciones_top_spearman(df, n):
    df_numeric = df.select_dtypes(include=[np.number])
    if 'Provincia' in df_numeric.columns:
        df_numeric = df_numeric.drop('Provincia', axis=1)
    corr = df_numeric.corr(method='spearman')
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    upper = corr.where(mask) 
    top_corr = upper.unstack()    
    top_corr.index.names = ['Variable_A', 'Variable_B']
    top_corr = top_corr.dropna().reset_index()
    top_corr.columns = ['Var_1', 'Var_2', 'Correlación']
    top_corr['Fuerza'] = top_corr['Correlación'].abs()
    
    return top_corr.sort_values(by='Fuerza', ascending=False).head(n)
#correlcionar las variables con mayor relacion lineal y asignarles un significado 
obtener_relaciones_top_spearman(df_cluster, n=20)

#aplicar logaritmo para que spearman tienda a pearson es decir se vuelva lineal la información 

cols_numericas = df_cluster.select_dtypes(include=[np.number]).columns
df_log_cluster = np.log1p(df_cluster[cols_numericas])
df_log_cluster =pd.concat([df_log_cluster,df_cluster['Provincia']],axis=1)


df_log_cluster.info()
df_log_cluster.describe()
df_log_cluster.columns
from sklearn.preprocessing import StandardScaler
normalizado=StandardScaler()
columnas_num_escalar=df_log_cluster[['Algodón textil', 'Aluminio', 'Aparatos de uso doméstico',
       'Arrocera', 'Automotriz y autopartista', 'Avícola', 'Azucarera',
       'Bienes de capital', 'Bovina', 'Cebada', 'Comercio', 'Construcción',
       'Cítricos dulces', 'Educación', 'Electrónica', 'Energía eléctrica',
       'Forestal, papel y muebles', 'Girasol', 'Hidrocarburos',
       'Industrias culturales', 'Legumbres', 'Limón', 'Láctea', 'Maicera',
       'Maní', 'Maquinaria agrícola', 'Medicamentos', 'Minería metalífera',
       'Minería no metalífera', 'Olivícola', 'Ovina', 'Peras y Manzanas',
       'Pesca', 'Plástica', 'Porcina', 'Quimica básica', 'Químicos de consumo',
       'Salud', 'Servicios empresariales', 'Servicios financieros',
       'Siderurgia', 'Software y servicios informáticos', 'Sojera',
       'Tabacalera', 'Telecomunicaciones', 'Transporte y logística',
       'Triguera', 'Turismo', 'Vitivinícola', 'Yerba mate']]

columnas_num_norm=normalizado.fit_transform(columnas_num_escalar)
df_log_cluster_normalizado=pd.DataFrame(columnas_num_norm,columns=columnas_num_escalar.columns)
provincias_log_norm_cluster=df_cluster['Provincia']
df_cluster_norm=pd.concat([provincias_log_norm_cluster,df_log_cluster_normalizado],axis=1)

#-----------------------------------------------------------Reducción de dimensiones mediante PCA-------------------------------------------------------------- 
df_cluster_norm.columns

from sklearn.preprocessing import StandardScaler  # to standardize the features
from sklearn.decomposition import PCA  # to apply PCA
import seaborn as sns  # to plot the heat maps

obtener_relaciones_top_spearman(df_cluster_norm, 15)
#justificación del uso de PCA tras la normalizacion y aplicación de operaciones logaritmicas

X_pca=df_cluster_norm[['Algodón textil', 'Aluminio', 'Aparatos de uso doméstico',
       'Arrocera', 'Automotriz y autopartista', 'Avícola', 'Azucarera',
       'Bienes de capital', 'Bovina', 'Cebada', 'Comercio', 'Construcción',
       'Cítricos dulces', 'Educación', 'Electrónica', 'Energía eléctrica',
       'Forestal, papel y muebles', 'Girasol', 'Hidrocarburos',
       'Industrias culturales', 'Legumbres', 'Limón', 'Láctea', 'Maicera',
       'Maní', 'Maquinaria agrícola', 'Medicamentos', 'Minería metalífera',
       'Minería no metalífera', 'Olivícola', 'Ovina', 'Peras y Manzanas',
       'Pesca', 'Plástica', 'Porcina', 'Quimica básica', 'Químicos de consumo',
       'Salud', 'Servicios empresariales', 'Servicios financieros',
       'Siderurgia', 'Software y servicios informáticos', 'Sojera',
       'Tabacalera', 'Telecomunicaciones', 'Transporte y logística',
       'Triguera', 'Turismo', 'Vitivinícola', 'Yerba mate']]
                      
y_pca=df_cluster_norm['Provincia']
pca_test = PCA()
# Usamos el X_scaled que ya tiene Logaritmo + StandardScaler
pca_test.fit(X_pca) 

# 2. Calculamos la varianza acumulada
varianza = pca_test.explained_variance_ratio_
varianza_acum = np.cumsum(varianza)

# 3. Graficamos el "Scree Plot" (Gráfico de sedimentación)
plt.figure(figsize=(10, 6))

# Barras de varianza individual
plt.bar(range(1, len(varianza)+1), varianza, alpha=0.5, align='center',
        label='Varianza Individual')

# Línea de varianza acumulada
plt.step(range(1, len(varianza)+1), varianza_acum, where='mid',
         label='Varianza Acumulada', color='red')

plt.ylabel('Ratio de Varianza Explicada')
plt.xlabel('Componentes Principales')
plt.title('Gráfico de codo: ¿Cuánta información retiene cada componente?')
plt.axhline(y=0.80, color='g', linestyle='--', label='Umbral 80%')
plt.axvline(x=4, color='black', linestyle='--', label='Corte Sugerido (4)')
plt.legend(loc='best')
plt.grid(True)
plt.show()

# Imprimimos los valores exactos
print("Varianza acumulada:")
print(f"PC1: {varianza_acum[0]*100:.1f}%")
print(f"PC1+PC2: {varianza_acum[1]*100:.1f}%")
print(f"PC1+PC2+PC3: {varianza_acum[2]*100:.1f}%")
print(f"PC1+PC2+PC3+PC4: {varianza_acum[3]*100:.1f}%")

pca=PCA(n_components=4)
pca.fit(X_pca)
data_pca=pca.transform(X_pca)
data_pca_df=pd.DataFrame(data_pca,columns=['Componente 1','Componente 2','Componente 3','Componente 4'])
sns.heatmap(data_pca_df.corr())
columnas_num=df_cluster.drop('Provincia',axis=1).columns

df_cargas = pd.DataFrame(
    pca.components_.T, 
    columns=['Componente 1','Componente 2','Componente 3','Componente 4'],
    index=columnas_num
)

# 2. VISUALIZACIÓN RÁPIDA (Heatmap)
# Esto te permite ver patrones a simple vista (Rojo fuerte = Muy importante)
plt.figure(figsize=(10, 15))
sns.heatmap(df_cargas, cmap='RdBu_r', center=0, annot=False)
plt.title('Matriz de Cargas: ¿Qué define a cada Componente?', fontsize=16)
plt.show()

# 3. EL REPORTE DETALLADO (Top 5 ingredientes por componente)
print("--- ANÁLISIS DE COMPOSICIÓN ---")
for col in df_cargas.columns:
    print(f"\n🔹 {col} está hecho principalmente de:")
    
    # Ordenamos por valor absoluto (importa la fuerza, no el signo)
    top_5 = df_cargas[col].abs().sort_values(ascending=False).head(8).index
    
    # Mostramos los valores reales
    for sector in top_5:
        peso = df_cargas.loc[sector, col]
        signo = "(+)" if peso > 0 else "(-)"
        print(f"   • {sector}: {peso:.3f} {signo}")


#------------------------------------------------------------cluster jerarquico-------------------------------------------------
import scipy.cluster.hierarchy as sch
X_para_jerarquico = data_pca_df.values 

# 2. Calculamos el Linkage (la distancia entre provincias)
# 'ward' es el método estándar que minimiza la varianza (coincide con la lógica de K-Means)
linked = sch.linkage(X_para_jerarquico, method='ward')

# 3. Graficamos el Dendrograma
plt.figure(figsize=(15, 8)) # Hacemos el gráfico ancho para que entren los nombres

dendrograma = sch.dendrogram(
    linked,
    orientation='top',
    labels=df_cluster['Provincia'].values, # <--- ¡CLAVE! Aquí ponemos los nombres reales
    distance_sort='descending',
    show_leaf_counts=True,
    leaf_rotation=90.,  # Rotamos los nombres para que se lean bien verticalmente
    leaf_font_size=11.
)

plt.title('Dendrograma: Jerarquía Económica de las Provincias (Basado en 4 PCs)', fontsize=16)
plt.ylabel('Distancia Euclidiana (Disimilitud)', fontsize=12)
plt.xlabel('Provincias', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.5)

# Opcional: Dibujar una línea de corte donde se forman los 4 grupos
# (Ajusta el valor de 'y' visualmente según la altura de las barras azules más largas)
# plt.axhline(y=15, c='r', ls='--', lw=2, label='Corte de 4 Clusters') 

plt.tight_layout()
plt.show()
umbral_k4 = (linked[-3, 2] + linked[-4, 2]) / 2

print(f"Altura de corte calculada para 4 grupos: {umbral_k4:.2f}")

# 2. Graficamos aplicando ese umbral
plt.figure(figsize=(15, 8))

dendrograma = sch.dendrogram(
    linked,
    orientation='top',
    labels=df_cluster['Provincia'].values,
    distance_sort='descending',
    show_leaf_counts=True,
    leaf_rotation=90.,
    leaf_font_size=11.,
    # ESTA ES LA LÍNEA MÁGICA:
    color_threshold=umbral_k4 
)

# Dibujamos la línea roja para mostrar dónde cortaste
plt.axhline(y=umbral_k4, c='red', ls='--', lw=2, label=f'Corte k=4 (Altura {umbral_k4:.1f})')

plt.title('Dendrograma Forzado a 4 Regiones Económicas', fontsize=16)
plt.ylabel('Distancia (Disimilitud)')
plt.legend()
plt.tight_layout()
plt.show()

from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
kmeans=KMeans()
for k in range(2, 8): # La silueta requiere al menos 2 grupos
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(data_pca_df.values)
    score = silhouette_score(X_pca, labels)
    print(f"Para k={k}, el puntaje de silueta es: {score:.2f}")

"""
Grupo 1: Cordoba, Buenos Aires, San Luis y Santa Fé cooor

#se justifica el porque los componentes se han seraparado acertadamente y así se cumplen los objetivos del PCA
""" 
X_pca=df_cluster_norm[['Algodón textil', 'Aluminio', 'Aparatos de uso doméstico',
       'Arrocera', 'Automotriz y autopartista', 'Avícola', 'Azucarera',
       'Bienes de capital', 'Bovina', 'Cebada', 'Comercio', 'Construcción',
       'Cítricos dulces', 'Educación', 'Electrónica', 'Energía eléctrica',
       'Forestal, papel y muebles', 'Girasol', 'Hidrocarburos',
       'Industrias culturales', 'Legumbres', 'Limón', 'Láctea', 'Maicera',
       'Maní', 'Maquinaria agrícola', 'Medicamentos', 'Minería metalífera',
       'Minería no metalífera', 'Olivícola', 'Ovina', 'Peras y Manzanas',
       'Pesca', 'Plástica', 'Porcina', 'Quimica básica', 'Químicos de consumo',
       'Salud', 'Servicios empresariales', 'Servicios financieros',
       'Siderurgia', 'Software y servicios informáticos', 'Sojera',
       'Tabacalera', 'Telecomunicaciones', 'Transporte y logística',
       'Triguera', 'Turismo', 'Vitivinícola', 'Yerba mate']]
y_pca=df_cluster_norm['Provincia']
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans

for k in range(2, 8): # La silueta requiere al menos 2 grupos
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_pca)
    score = silhouette_score(X_pca, labels)
    print(f"Para k={k}, el puntaje de silueta es: {score:.2f}")


cluster_verde=['Buenos Aires','Cordoba','Santa Fe','San Luis']
cluster_rojo=['Rio negro','Neuquen','Tierra del fuego','Chubut','Mendoza','Santa Cruz']
cluster_naranja=['Tucuman','Capital Federal','La Rioja','Catamarca','San Juan','Salta','Formosa','Jujuy','Misiones','Corrientes','La Pampa','Entre Rios','Santiago del estero','Chaco']

for provincia in cluster_naranja:
    print(f'{provincia},{giros_dominantes(provincia)}')

#cluster verde:(Perfil Agroindustrial y de Manufactura y aplicadas)
#cluster rojo:Perfil Extractivo y Exportador
#cluster rojo: Perfil de Servicios, Economías Regionales y Norte/Centro y Producción Regional Diversificada

#---------------------------------------------------Perfil sectorial complementario--------------------------------------------------------------------
#cadenas productivas, sectores 2024

columnas_vab = ['VAB_Agro_Pct', 'VAB_Energia_Pct', 'VAB_Ind_Pct', 'VAB_Serv_Pct']

# 2. Preparamos los datos usando tu DataFrame
df_vab = cadenas_productivas_2022.set_index('Provincia')[columnas_vab]
nombres_nuevos = {
    'VAB_Agro_Pct': 'Agropecuario',
    'VAB_Energia_Pct': 'Energía',
    'VAB_Ind_Pct': 'Industria',
    'VAB_Serv_Pct': 'Servicios'
}

# Renombramos las columnas en nuestro sub-dataframe antes de graficar
df_vab = df_vab.rename(columns=nombres_nuevos)

# 3. Creamos el gráfico de barras horizontales apiladas
# Usamos colormap='viridis' (o 'Set2') para colores contrastantes
df_vab.plot(kind='barh', stacked=True, figsize=(14, 10), colormap='viridis', alpha=0.85)

# 4. Ajustes visuales
plt.title('Composición del Valor Agregado Bruto (VAB) por Provincia', fontsize=16, pad=20)
plt.xlabel('Porcentaje de la economía provincial (%)', fontsize=12)
plt.ylabel('Provincia', fontsize=12)

# Invertimos el eje Y para que la primera provincia (Buenos Aires) quede arriba
plt.gca().invert_yaxis()

# Movemos la leyenda fuera del gráfico para no tapar los datos
plt.legend(title='Sectores', bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()

# Mostrar gráfico
plt.show()



plt.figure(figsize=(14, 9))

# 1. Crear el gráfico de dispersión (burbujas)
sns.scatterplot(
    data=cadenas_productivas_2022,
    x='VAB_Serv_Pct',
    y='Impacto_Covid_2020',
    hue='Cadena_Principal',    # Color según su rubro principal
    size='VAB_Nacional_Pct',   # Tamaño de la burbuja según su peso nacional
    sizes=(50, 800),           # Rango de tamaños mínimo y máximo de las burbujas
    alpha=0.7,                 # Transparencia para ver si se superponen
    palette='Set1'
)

# 2. Agregar los nombres de las provincias a cada burbuja
for i in range(cadenas_productivas_2022.shape[0]):
    plt.text(
        x=cadenas_productivas_2022['VAB_Serv_Pct'].iloc[i] + 0.5, # Ajuste mínimo en X
        y=cadenas_productivas_2022['Impacto_Covid_2020'].iloc[i],
        s=cadenas_productivas_2022['Provincia'].iloc[i],
        fontsize=9
    )

# 3. Ajustes visuales
plt.title('Impacto COVID-19 (2020) vs. Dependencia del Sector Servicios', fontsize=16, pad=15)
plt.xlabel('VAB Sector Servicios (%)', fontsize=12)
plt.ylabel('Caída / Impacto COVID-19 (%)', fontsize=12)

# Añadir una cuadrícula sutil para facilitar la lectura de los valores
plt.grid(True, linestyle='--', alpha=0.5)

# Ajustar la leyenda fuera del gráfico
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)
plt.tight_layout()

# Mostrar gráfico
plt.show()







sectores_2024_rank=sectores_2024.sort_values(by='Provincia')
sectores_2024_rank.drop('Valor',axis=1)
sectores_2024_rank['Participación'] = sectores_2024_rank['Participación'].str.replace('%', '').str.replace(',', '.').astype(float)

# 2. Crear un panel de gráficos (uno por provincia)
g = sns.catplot(
    data=sectores_2024_rank,
    x='Participación',
    y='Sector',
    col='Provincia',   # Esto es la magia: crea un sub-gráfico por cada provincia
    col_wrap=4,        # Cuántos gráficos quieres por fila (puedes cambiarlo a 3)
    kind='bar',        # Queremos gráficos de barras
    sharey=False,      # ¡Clave! Hace que cada provincia muestre SOLO sus propios sectores
    height=4,          # Altura de cada mini-gráfico
    aspect=1.5,        # Proporción de ancho vs alto
    palette='viridis'  # Opcional: una paleta de colores agradable
)

# 3. Ajustes visuales para que quede profesional
g.set_titles("Provincia: {col_name}", size=14) # Título de cada mini-gráfico
g.set_axis_labels("Participación Nacional (%)", "") # Nombres de los ejes
plt.tight_layout()

# Mostrar el gráfico
plt.show()
