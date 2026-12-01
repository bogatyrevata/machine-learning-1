# machine-learning-1

Repositorio con los proyectos de aprendizaje automático y análisis de datos que realicé durante mis estudios en la **Tecnicatura en Ciencia de Datos e Inteligencia Artificial** (Córdoba, Argentina).

Cada proyecto está organizado en su propia carpeta, con un notebook de código, un archivo `teoria.md` con el marco teórico y las conclusiones.

## Proyectos

| Carpeta | Tema | Contenido |
|---|---|---|
| `arbol-decision/` | Árboles de decisión | Clasificación estelar (`01_stellar_classification`) y puntaje crediticio (`02_credit_score`), con las conclusiones en `conclusiones.md` |
| `evaluacion-validacion/` | Evaluación y validación de modelos | Notebook `Unidad6_Evaluacion_Validacion` y su teoría |
| `olist-lead-time/` | Regresión con datos reales | Predicción del tiempo de entrega (lead time) con el dataset de Olist, consigna en `tarea.md` |

Además:

- `common/`: código compartido entre varios proyectos
- `reports/figures/`: gráficos y matrices de confusión generados en los notebooks

## Cómo ejecutar

Requiere Python 3.11 o superior (desarrollado con Python 3.14).

```bash
# 1. Clonar el repositorio
git clone https://github.com/bogatyrevata/machine-learning-1.git
cd machine-learning-1

# 2. Crear y activar el entorno virtual
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt
```

Luego abre cualquier notebook (`.ipynb`) desde VS Code o Jupyter y ejecuta las celdas en orden.

## Autora

Taisiia Bogatyreva — [GitHub](https://github.com/bogatyrevata) · [Portfolio](https://bogatyrevata.com)