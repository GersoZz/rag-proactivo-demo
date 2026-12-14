# Base documental de prueba

Documentos **sintéticos** para la demo de RAG proactivo: un estatuto, actas, planes y bases de una agrupación estudiantil. Siguen la estructura de documentos reales de una agrupación estudiantil universitaria, pero su contenido es inventado. La agrupación, la universidad, las personas, los acuerdos, las cifras, los eventos y las empresas son ficticios; algunos nombres aluden levemente a los reales. Los textos se escribieron con Claude Opus 5.5.

- `fuentes/*.md`: el texto de cada documento, con los saltos de página explícitos (`<<<pagina>>>`).
- `*.pdf`, `*.docx`, `*.txt`: los documentos generados con `python generar_documentos.py` (18 documentos, 55 páginas: 8 PDF, 8 Word y 2 de texto).
- `pruebas/hechos.csv`: las 42 preguntas, cada una con su respuesta, el documento y la página donde está. La columna `clave` es un texto literal de esa página, que sirve para comprobar el número de página. La columna `tambien` lista otras páginas donde el mismo dato aparece de forma válida, con el formato `documento#página` y separadas por `;`.
- `pruebas/conversacion.csv`: una reunión de Junta simulada de 25 frases. Cada frase trae el documento y la página esperados; las frases de relleno, como «Ok, entendido.», no tienen documento esperado. La columna `hecho` enlaza con `hechos.csv` cuando corresponde.

Los saltos de página son explícitos para que la página de cada dato se conozca de antemano y la cita «documento, p. N» sea correcta.

En los PDF y los .txt, la página es la física. Un archivo Word no guarda números de página: Word los calcula al dibujarlo. En los .docx, la página es la que marcan los saltos de página explícitos, y se comprobó en Word que coincide con la que muestra.

## Licencia

Los textos de `fuentes/`, los documentos generados y los archivos de `pruebas/` están bajo la licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es). Se pueden usar y modificar citando la tesis.
