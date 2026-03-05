Taxonomía Económica de Argentina (2009-2025) 🇦🇷 📊

Este repositorio contiene el código fuente y los recursos de datos para la investigación: **"Estructura productiva y empleo privado en Argentina: un enfoque de reducción dimensional y clustering jerárquico"**. 

El objetivo de este proyecto es modelar la morfología económica de las 24 jurisdicciones argentinas mediante un enfoque *Data-Driven*, superando la bidimensionalidad de los análisis macroeconómicos clásicos.

## 🛠 Metodología Algorítmica

El pipeline de datos está estructurado en las siguientes fases:
1. **Extracción y Limpieza (ETL):** Estandarización ISO 8601, escalamiento de variables y tratamiento de valores deflactados (VAB Base 2004).
2. **Análisis de Series Temporales:** Aplicación del filtro estadístico **Hodrick-Prescott** ($\lambda = 1600$ y $\lambda = 6.25$) para aislar el componente cíclico y medir la volatilidad salarial y productiva.
3. **Reducción de Dimensionalidad:** Uso de **Análisis de Componentes Principales (PCA)** sobre 52 cadenas de valor, tras aplicar una transformación `log1p` justificada por matrices de divergencia Spearman-Pearson.
4. **Agrupamiento Topológico:** Segmentación territorial mediante **Clustering Jerárquico Aglomerativo** (Método de Ward) validado con el *Silhouette Score*.

## 📂 Estructura del Proyecto

* `/data`: Contiene los archivos GeoJSON y los datasets del INDEC, CEPAL y Ministerio de Economía.
* `/source`: Código fuente en Python (`main_analysis.py`).
* `/graphics`: Compendio visual que respalda la investigación (Dendrogramas, Mapas de Calor, Gráficos de Varianza).



```bash
cd taxonomia-economica-argentina
pip install -r requirements.txt
