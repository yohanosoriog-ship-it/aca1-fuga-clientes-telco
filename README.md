# Predicción de fuga de clientes en telecomunicaciones (Telco Customer Churn, IBM)

Proyecto ACA 1 de Aprendizaje Automático, Especialización en Inteligencia Artificial, CUN.
Integrante: Yohan Sebastian Osorio Gil. Docente: Hamilton Rivera Flor.
Tema 2: CRM y retención. Modalidad: predicción de fuga de clientes.

Tres modelos estiman qué clientes de telefonía e internet cancelarán su servicio, para que el equipo de CRM contacte primero a los de mayor riesgo.

## Resultados en prueba (1.409 clientes)

| Modelo | ROC-AUC | PR-AUC | Precisión | Recall | F1 |
|---|---|---|---|---|---|
| Regresión logística | 0,896 | 0,749 | 0,705 | 0,695 | 0,700 |
| XGBoost (elegido) | 0,913 | 0,797 | 0,687 | 0,767 | 0,725 |
| Red neuronal MLP | 0,899 | 0,749 | 0,691 | 0,725 | 0,708 |

Contactar al 20 % de clientes con mayor riesgo alcanza a cerca del 60 % de quienes se iban a ir.

## Contenido

- `ACA1_Fuga_de_Clientes_Telco.ipynb`: integración, limpieza, entrenamiento y comparación.
- `app.py`: aplicación en Streamlit.
- `modelos/`: los tres modelos entrenados y sus métricas.
- `datos/`: predicciones de prueba y un CSV de ejemplo para la app.

## Ejecutar la app

Requiere Python 3.12 o 3.13.

```
pip install -r requirements.txt
streamlit run app.py
```

## Ejecutar el notebook

Abre el archivo en Jupyter o Google Colab y ejecuta todas las celdas. Los datos se descargan solos y tarda pocos minutos. Con otras versiones de las librerías las métricas pueden variar un poco. Para la app usa los modelos de este repositorio.

## Datos

IBM Sample Data Sets. (2018). *Telco Customer Churn* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Se complementa con la versión ampliada de IBM (Cognos Analytics 11.1.3). Son datos de demostración de una empresa ficticia.
