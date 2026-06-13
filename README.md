# Predicting University Student Dropout in Peru Through Behavioral Pattern Mining and Big Data Analytics: A Multi-Source Early Warning System Using PySpark and Gradient Boosting

> **Título en español:** Sistema de Alerta Temprana para Predicción de Deserción Estudiantil Universitaria mediante Minería de Patrones de Comportamiento y Big Data  
> **Curso:** Big Data DD283 | Universidad Autónoma del Perú | 2026-1  
> **Grupo:** 2 | **Sector:** Educación Superior / EdTech

---

## Equipo

| Nombre | GitHub | Rol |
|--------|--------|-----|
| [Apellido Nombre 1] | [@usuario1](https://github.com/usuario1) | Líder + Diseño de Datos |
| [Apellido Nombre 2] | [@usuario2](https://github.com/usuario2) | Ingeniería de Datos (PySpark + ETL) |
| [Apellido Nombre 3] | [@usuario3](https://github.com/usuario3) | Machine Learning (GBT + SHAP) |
| [Apellido Nombre 4] | [@usuario4](https://github.com/usuario4) | Dashboard + Análisis de Resultados |

---

## 1. Caso de Negocio

### Contexto
Las universidades peruanas enfrentan tasas de deserción del **35-45%** (SUNEDU 2023). En universidades de gestión privada con estudiantes trabajadores, la deserción ocurre principalmente en los primeros 3 ciclos y está asociada a factores económicos, académicos y de involucramiento. El problema: la deserción se **detecta cuando ya ocurrió**, no antes.

**Situación actual (punto de dolor):**
- Detección post-hecho: el estudiante ya dejó de pagar / de asistir
- Intervención tardía: servicios de bienestar actúan cuando es demasiado tarde
- Datos dispersos: notas en un sistema, pagos en otro, asistencia en otro
- Sin modelo predictivo: las decisiones se basan en intuición del tutor

**Impacto económico:**
- Cada deserción = ~S/ 3,500 perdidos en matrículas proyectadas
- 30% de deserción en cohorte de 1,000 estudiantes = S/ 1.05M perdidos/año

### El Problema
> Construir un **sistema de alerta temprana** que prediga qué estudiantes tienen riesgo de desertar con **4 semanas de anticipación**, cruzando datos académicos, financieros, de asistencia y comportamiento en plataforma virtual, para que la universidad intervenga proactivamente.

**¿Por qué Big Data?**
| V | Justificación |
|---|--------------|
| **Volumen** | 50K estudiantes activos × 8 semanas × múltiples fuentes = 10M+ eventos/semestre |
| **Velocidad** | Alertas semanales automáticas (near real-time) |
| **Variedad** | Notas (SQL), pagos (CSV), asistencia (logs), Moodle (JSON/clickstream) |
| **Veracidad** | Registros duplicados, notas sin corregir, pagos pendientes de confirmar |
| **Valor** | Reducción del 15% de deserción = S/ 157K adicionales por cohorte |

---

## 2. Objetivo del Proyecto

**Objetivo general:**
Desarrollar un pipeline Big Data que integre múltiples fuentes de datos estudiantiles para generar predicciones semanales de riesgo de deserción con AUC-ROC > 0.85 y recall > 80%.

**Objetivos específicos:**
1. Diseñar y poblar un dataset sintético de 10,000 estudiantes con 40+ variables
2. Construir el pipeline de integración de datos multi-fuente con PySpark
3. Implementar feature engineering temporal (tendencias, ratios, ventanas deslizantes)
4. Entrenar modelo Gradient Boosting Trees con PySpark MLlib
5. Analizar importancia de variables con SHAP para interpretabilidad
6. Construir dashboard de riesgo para tutores académicos
7. Evaluar equidad del modelo: ¿predice igual para hombres y mujeres, zonas geográficas?

---

## 3. Arquitectura Kappa Propuesta

```
┌──────────────────────────────────────────────────────────────┐
│                  ARQUITECTURA KAPPA                          │
│         (procesamiento unificado en streaming)               │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  FUENTES DE DATOS (múltiples sistemas universitarios)        │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐        │
│  │ Sistema  │ │ Sistema  │ │ Moodle   │ │ Sistema  │        │
│  │ Notas    │ │ Pagos    │ │ (clicks, │ │ Asist.   │        │
│  │ (CSV/SQL)│ │ (CSV)    │ │ entregas)│ │ (logs)   │        │
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘        │
│       └────────────┴────────────┴────────────┘              │
│                            │                                  │
│  ┌─────────────────────────▼──────────────────────┐          │
│  │         CAPA DE INGESTA UNIFICADA              │          │
│  │    Python ETL → Apache Kafka (simulado)         │          │
│  │    Tópicos: notas, pagos, asistencia, moodle   │          │
│  └─────────────────────────┬──────────────────────┘          │
│                            │                                  │
│  ┌─────────────────────────▼──────────────────────┐          │
│  │         PROCESAMIENTO UNIFICADO                │          │
│  │         PySpark (batch semanal)                │          │
│  │         Medallion: Bronze → Silver → Gold      │          │
│  │         Feature Store: 40+ variables/estudiante│          │
│  └─────────────────────────┬──────────────────────┘          │
│                            │                                  │
│  ┌─────────────────────────▼──────────────────────┐          │
│  │         MODELO GBT + SHAP                      │          │
│  │    Predicción semanal de riesgo (0-100%)        │          │
│  │    Explicación por estudiante (top 3 factores)  │          │
│  └─────────────────────────┬──────────────────────┘          │
│                            │                                  │
│  ┌─────────────────────────▼──────────────────────┐          │
│  │    MongoDB Atlas (alertas) + Dashboard Tutor   │          │
│  │    "Juan Pérez: 78% riesgo — principales causas│          │
│  │     1) 0 pagos semana 3  2) notas < 11 en 2    │          │
│  │     cursos  3) sin login en Moodle 10 días"    │          │
│  └────────────────────────────────────────────────┘          │
└──────────────────────────────────────────────────────────────┘
```

---

## 4. Stack Tecnológico (100% Gratuito)

| Capa | Tecnología | Plataforma | Para qué |
|------|-----------|------------|---------|
| Generación de datos | Faker + Python | Local | 10K estudiantes sintéticos |
| ETL Multi-fuente | PySpark 3.5 | Google Colab | Integrar 4 sistemas |
| Almacenamiento | Parquet + Delta | Databricks Community | Medallion layers |
| NoSQL | MongoDB Atlas M0 | Atlas Free | Alertas, perfiles de riesgo |
| ML | PySpark MLlib + SHAP | Google Colab | GBT + interpretabilidad |
| Calidad de Datos | Great Expectations | pip install | Validación de datos |
| Dashboard | Streamlit | Streamlit Cloud | Portal del tutor académico |
| Visualización | Matplotlib + Plotly | pip install | Gráficos de riesgo |

---

## 5. Metodología

### Features del Modelo (40+ variables)

**Bloque Académico (15 variables):**
- Promedio ponderado acumulado / semestral
- Número de cursos reprobados / desaprobados
- Tendencia de notas (últimas 3 semanas)
- Ratio notas parciales vs finales

**Bloque Financiero (10 variables):**
- Número de semanas con pago atrasado
- Monto promedio de deuda
- Historial de fraccionamiento de pagos
- ¿Tiene beca? ¿Beca en riesgo?

**Bloque Comportamental/Moodle (10 variables):**
- Días sin login en plataforma virtual
- Entregas tardías / no entregadas
- Tiempo en plataforma por semana
- Participación en foros

**Bloque Asistencia (5 variables):**
- Porcentaje de asistencia global
- Faltas consecutivas
- Patrón de ausencias (lunes, semanas específicas)

### Análisis de Equidad del Modelo
```python
# Verificar que el modelo no discrimina por:
# - Género (hombre vs mujer)
# - Sede (Lima Norte vs Lima Sur vs Provincias)
# - Turno (mañana vs tarde vs noche)
# Métricas de equidad: Equal Opportunity, Demographic Parity
```

---

## 6. Plan de Entregables por Semana

| Semana | Entregable | Notebook | Criterio de éxito |
|--------|-----------|----------|-------------------|
| **S1** | Dataset sintético 10K + EDA inicial | `01_EDA_estudiantes.ipynb` | 10K registros, análisis por sede/turno/ciclo |
| **S2** | Pipeline PySpark multi-fuente | `02_pipeline_integración.ipynb` | Join de 4 fuentes, 40+ features creadas |
| **S3** | MongoDB Atlas + perfiles de riesgo | `03_mongodb_riesgo.ipynb` | 3 colecciones, pipeline de alertas |
| **S4** | **EP: Arquitectura + EDA + Pipeline** | `presentacion_EP_grupo2.pdf` | 60% proyecto presentado en 20 min |
| **S5** | Spark SQL + análisis temporal | `04_spark_sql_temporal.ipynb` | Window functions, tendencias 8 semanas |
| **S6** | Modelo GBT + análisis SHAP | `05_modelo_gbt_shap.ipynb` | AUC-ROC > 0.85, top 5 features explicadas |
| **S7** | Great Expectations + calidad | `06_calidad_datos.ipynb` | 8 validaciones, reporte de calidad |
| **S8** | **EF: Sistema completo + paper** | `presentacion_EF_grupo2.pdf` | Demo en vivo, resultados reales |

---

## 7. Estructura del Repositorio

```
grupo2-desercion-estudiantil-bd/
├── README.md
├── notebooks/
│   ├── 01_EDA_estudiantes.ipynb
│   ├── 02_pipeline_integracion.ipynb
│   ├── 03_mongodb_riesgo.ipynb
│   ├── 04_spark_sql_temporal.ipynb
│   ├── 05_modelo_gbt_shap.ipynb
│   ├── 06_calidad_datos.ipynb
│   └── 07_dashboard_tutor.ipynb
├── src/
│   ├── generador_datos.py           ← Faker: 10K estudiantes sintéticos
│   ├── pipeline_integracion.py      ← joins multi-fuente
│   ├── feature_engineering.py
│   └── modelo_desercion.py
├── data/
│   ├── README_datos.md
│   └── sample/
├── docs/
│   ├── arquitectura_kappa.png
│   ├── presentacion_EP_semana4.pdf
│   └── presentacion_EF_semana8.pdf
├── .gitignore
└── requirements.txt
```

---

## 8. Cómo Usar Este Repositorio

```bash
# Configuración inicial (una sola vez)
git clone https://github.com/TU-USUARIO/grupo2-desercion-estudiantil-bd.git
cd grupo2-desercion-estudiantil-bd
git remote add upstream https://github.com/LIDER-GRUPO/grupo2-desercion-estudiantil-bd.git

# Cada semana de trabajo
git checkout main
git pull upstream main
git checkout -b feature/descripcion-tuapellido

# Trabajar, guardar y subir
git add notebooks/05_modelo_gbt_shap.ipynb
git commit -m "feat: modelo GBT con AUC 0.87 - TuApellido"
git push origin feature/descripcion-tuapellido
# → GitHub: crear Pull Request → líder revisa → merge

# Sincronizar después de un merge aprobado
git checkout main && git pull upstream main && git push origin main
```

---

## 9. Recursos y Referencias

### Datasets de referencia
- [SUNEDU — Estadísticas de Educación Superior](https://www.sunedu.gob.pe/estadisticas/)
- [UCI Student Performance Dataset](https://archive.ics.uci.edu/ml/datasets/student+performance)
- [Open University Learning Analytics](https://www.kaggle.com/datasets/rocki37/open-university-learning-analytics-dataset)

### Repositorios GitHub similares
- [Student Dropout Prediction — DrivenData](https://github.com/dssg/student-intervention)
- [Learning Analytics with PySpark](https://github.com/Piyush-Ohri-1-1-1/Big-Data-Analytics-for-Education)
- [SHAP for Model Interpretability](https://github.com/slundberg/shap)
- [Great Expectations Examples](https://github.com/great-expectations/great_expectations)
- [Fairness Indicators — Google](https://github.com/tensorflow/fairness-indicators)

### Papers para artículo Scopus
- Delen (2010) — "A comparative analysis of machine learning techniques for student retention management" — Decision Support Systems (Q1)
- Márquez-Vera et al. (2016) — "Predicting school failure and dropout using data mining techniques" — IEEE Latin America Transactions
- Berens et al. (2019) — "Early Detection of Students at Risk — Predicting Student Dropouts" — Applied Sciences

---

## 10. Tracker de Progreso

| Semana | Entregable | Estado | Link al PR |
|--------|-----------|--------|-----------|
| S1 | EDA + Dataset 10K | ⬜ Pendiente | — |
| S2 | Pipeline Multi-fuente | ⬜ Pendiente | — |
| S3 | MongoDB Atlas | ⬜ Pendiente | — |
| S4 | **Sustentación EP** | ⬜ Pendiente | — |
| S5 | Spark SQL Temporal | ⬜ Pendiente | — |
| S6 | Modelo GBT + SHAP | ⬜ Pendiente | — |
| S7 | Calidad de Datos | ⬜ Pendiente | — |
| S8 | **Sustentación EF** | ⬜ Pendiente | — |

---

*Big Data DD283 | Universidad Autónoma del Perú | 2026-1*
