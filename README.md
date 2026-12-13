# rag-proactivo-demo

Demo de la tesis *Análisis de latencia y precisión en índices de búsqueda vectorial para flujos de texto continuo en tiempo real* (Universidad Nacional de Ingeniería, Ciencia de la Computación).

Escucha una conversación por el micrófono y, por cada frase, muestra los fragmentos más parecidos de una carpeta de documentos, con el nombre del documento y la página. Funciona en una computadora personal, solo con CPU y sin red.

Es el repositorio de la demo del Apéndice A de la tesis. Los experimentos están en otro repositorio, [rag-proactivo-experimentos](https://github.com/GersoZz/rag-proactivo-experimentos).

## Entorno

Python 3.12 en Windows y solo CPU:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

`requirements.txt` fija las versiones exactas. Las del *embedding* y la búsqueda son las mismas que en los experimentos.

## Licencia

El código está bajo la licencia MIT (`LICENSE`).
