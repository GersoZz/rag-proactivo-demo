# Base documental de prueba

Documentos **sintéticos** para la demo de RAG proactivo: un estatuto, actas, planes y bases de una agrupación estudiantil. Siguen la estructura de documentos reales de una agrupación estudiantil universitaria, pero su contenido es inventado. La agrupación, la universidad, las personas, los acuerdos, las cifras, los eventos y las empresas son ficticios; algunos nombres aluden levemente a los reales. Los textos se escribieron con Claude Opus 5.5.

- `fuentes/*.md`: el texto de cada documento, con los saltos de página explícitos (`<<<pagina>>>`).
- `*.pdf`, `*.docx`, `*.txt`: los documentos generados con `python generar_documentos.py` (18 documentos, 55 páginas: 8 PDF, 8 Word y 2 de texto).
- `pruebas/hechos.csv`: las 42 preguntas, cada una con su respuesta, el documento y la página donde está. La columna `clave` es un texto literal de esa página, que sirve para comprobar el número de página. La columna `tambien` lista otras páginas donde el mismo dato aparece de forma válida, con el formato `documento#página` y separadas por `;`.
- `pruebas/conversacion.csv`: una reunión de Junta simulada de 25 frases. Cada frase trae el documento y la página esperados; las frases de relleno, como «Ok, entendido.», no tienen documento esperado. La columna `hecho` enlaza con `hechos.csv` cuando corresponde.
- `pruebas/topics.*.tsv`: las consultas en el formato de MIRACL (`qid <TAB> consulta`, sin encabezado). `preguntas` tiene H01–H42; `reunion` tiene F01–F25, también las frases de relleno. Se generan desde los CSV con `python documentos-demo/pruebas/exportar_tsv.py`.
- `pruebas/qrels.*.tsv`: los juicios por fragmento, en el formato de MIRACL: `qid <TAB> Q0 <TAB> docid <TAB> 0 o 1`. El docid es `archivo#página.k`, el k-ésimo fragmento de la página, el mismo que guarda el índice (en MIRACL es `artículo#pasaje`). Un acierto es el fragmento exacto, no la página.
  - Son 486 pares juzgados para las preguntas (78 relevantes) y 304 para las frases (45 relevantes). Una consulta sin relevantes es de relleno y no entra en las métricas.
  - Criterio: un fragmento es relevante si responde la consulta, al menos en parte; no basta con que hable del mismo tema. Los fragmentos sin juicio cuentan como no relevantes.
  - Se juzgaron, como en MIRACL, los fragmentos de un pool: todos los fragmentos de las páginas de `hechos.csv` y `conversacion.csv`, los que contienen la clave o las cifras de la respuesta, y el top-10 de cada consulta y de la sesión de voz del 12-12-2026, con el guion cortado y la transcripción. Así aparecieron 19 pares (consulta, fragmento) relevantes en páginas que los CSV no daban para esa consulta; por ejemplo, el 80 % de asistencia también está en el Plan de Capacitaciones, p. 1.
  - Los juicios los hizo Claude (13-12-2026). No los generan los CSV: `exportar_tsv.py` solo comprueba que cada consulta con página esperada tenga algún fragmento relevante.
  - Los fragmentos dependen de los documentos y del largo de fragmento de `indexar_carpeta.py`. Si cambia alguno, hay que revisar los juicios; `busqueda.py evaluar` avisa si un juicio nombra un fragmento que ya no existe.
  - En el PDF del Plan de Relaciones Públicas, pypdf pierde los montos de los paquetes Oro y Plata de la tabla. Por eso, para H28 («¿Cuánto cuesta el paquete Oro?») solo es relevante el Acta N° 5, que trae el monto en el texto.

Los saltos de página son explícitos para que la página de cada dato se conozca de antemano y la cita «documento, p. N» sea correcta.

En los PDF y los .txt, la página es la física. Un archivo Word no guarda números de página: Word los calcula al dibujarlo. En los .docx, la página es la que marcan los saltos de página explícitos, y se comprobó en Word que coincide con la que muestra.

## Licencia

Los textos de `fuentes/`, los documentos generados y los archivos de `pruebas/` están bajo la licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es). Se pueden usar y modificar citando la tesis.
