# E-commerce Returns Prediction Challenge

Desafío de Data Science para predicción de devoluciones en plataforma e-commerce ShopFlow.

## Estructura del Proyecto

```
.
├── data/                          # Datasets
│   ├── ecommerce_returns_train.csv    # Datos de entrenamiento (8,000 órdenes)
│   └── ecommerce_returns_test.csv     # Datos de prueba (2,000 órdenes)
│
├── models/                        # Modelos y scripts
│   ├── baseline_model.py              # Modelo baseline de regresión logística
│   └── .gitkeep
│
├── notebooks/                     # Jupyter Notebooks
│   └── .gitkeep                       # Aquí van tus notebooks de trabajo
│
├── docs/                          # Documentación
│   ├── GUIA_RAPIDA.md                 # Guía rápida del proyecto
│   └── *.pdf                          # PDF del desafío original
│
├── src/                           # Pipeline: data, features, models, evaluate, train
├── Makefile                       # make train
├── pyproject.toml                 # Dependencias (uv, package = false)
├── uv.lock                        # Lock file de dependencias
├── .gitignore                     # Archivos ignorados por Git
└── README.md                      # Este archivo
```

## Inicio Rápido

### 1. Activar el entorno

```bash
uv sync
source .venv/bin/activate
```

### 2. Iniciar Jupyter Notebook

```bash
jupyter notebook
```

### 3. Seleccionar el kernel

En Jupyter Notebook:
- Kernel → Change Kernel → "Python (E-commerce Returns)"

## Dependencias Instaladas

- **pandas** (2.3.3) - Manipulación de datos
- **numpy** (2.3.5) - Computación numérica
- **scikit-learn** (1.7.2) - Machine learning
- **joblib** (1.5.2) - Serialización de modelos
- **jupyter** (1.1.1) - Notebooks interactivos
- **matplotlib** (3.10.7) - Visualización
- **seaborn** (0.13.2) - Visualización estadística
- **ipykernel** (7.1.0) - Kernel de Jupyter

## Contexto del Desafío

**Duración:** 90 minutos

**Objetivo:** Construir un modelo que maximice el ROI identificando clientes correctos para aplicar intervenciones que reduzcan devoluciones.

### Problema de Negocio

- 22% de productos son devueltos
- Costo por devolución: $18
- Costo de intervención: $3
- Efectividad de intervención: Reduce probabilidad de devolución en 35%
- Costo mensual actual: ~$400,000

### Tareas

1. **Parte 1: Evaluación Baseline** (10 min)
2. **Parte 2: Métricas Alineadas al Negocio** (20 min)
3. **Parte 3: Mejora del Modelo** (20 min)
4. **Parte 4: Plan de Deployment** (10 min)

## Documentación Completa

Lee `docs/GUIA_RAPIDA.md` para:
- Descripción detallada de features
- Matriz de costos-beneficios
- Criterios de evaluación
- Tips y mejores prácticas
- Red flags a evitar

## Comandos Útiles

```bash
# Instalar entorno
uv sync

# Entrenar los 3 modelos y guardar métricas/artefactos
make train

# Agregar librería
uv add nombre-libreria

# Actualizar dependencias
uv lock --upgrade

# Ejecutar script
uv run python script.py

# Salir del entorno
exit
```

## Entregables

1. Jupyter Notebook (`apellido_nombre_challenge.ipynb`)
2. Resumen Ejecutivo (`summary.md`)
3. Modelo entrenado (`model.pkl`)

## Recursos

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Documentation](https://pandas.pydata.org/)
- [Seaborn Gallery](https://seaborn.pydata.org/examples/index.html)

---

**Nota:** Este es un proyecto educativo con fines de evaluación técnica.
