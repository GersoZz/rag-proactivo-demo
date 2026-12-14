# Exposición sobre MIRACL-es

Prueba de la demo con voz sobre la base de los experimentos: el índice HNSW32 de 10⁶ pasajes de MIRACL-es (efSearch 256). Un acierto exige el pasaje exacto (`artículo#pasaje`), como en MIRACL. En la base «documentos» también se exige el fragmento exacto (`archivo#página.k`).

Las conversaciones de los experimentos mezclan temas cada minuto. Esta prueba usa algo más parecido a una clase: una exposición de unos 5 minutos sobre un solo tema, el Imperio incaico. Se eligió porque la base tiene muchos pasajes sobre él, por ejemplo 20 de «Imperio incaico», 36 de «Conquista del Tahuantinsuyo» y 8 de «Machu Picchu».

## Archivos

| Archivo | Contenido |
|---|---|
| `guion.tsv` | El texto de la exposición en 14 unidades: `qid <TAB> texto`. X01 y X02 son el saludo y la despedida (relleno, sin juicios); E01–E12 son los párrafos, uno por subtema. |
| `guion.md` | El mismo texto para leer en voz alta, con las pausas marcadas. |
| `topics.exposicion.tsv` | La pregunta de cada unidad E, en el formato de MIRACL (`qid <TAB> pregunta`). Es el criterio de los juicios. |
| `candidatos.py` | Junta los pasajes a juzgar (pool). |
| `candidatos.tsv` | Los 1 595 pares (unidad, pasaje) del pool, con su origen, título y texto. |
| `qrels.exposicion.tsv` | Los juicios, en el formato de MIRACL (`qid <TAB> Q0 <TAB> docid <TAB> 0/1`): 158 relevantes entre 1 652 pares juzgados (1 597 antes de la sesión con voz real y 55 del top-10 de esa sesión, juzgados después y sin saber si venían del guion o de la voz). |

## Cómo se hicieron los juicios

1. **Pool.** `candidatos.py` junta, para cada unidad, los 10 primeros de varias consultas y de dos buscadores, como hizo MIRACL:
   - denso: el índice de la demo con efSearch 1024, consultado con la pregunta, con el párrafo, con cada oración y con ventanas de 20 y 40 palabras sobre el guion (la voz corta frases a mitad de oración);
   - léxico: BM25 (k1 = 0.9, b = 0.4) con la pregunta y con el párrafo;
   - todos los pasajes de los artículos de Wikipedia sobre el tema de la unidad, como control de que no falten relevantes.
2. **Juicio.** Cada par se juzgó leyendo el pasaje contra la pregunta de la unidad. La relevancia es binaria: un pasaje es relevante si trata el tema de la pregunta y aporta información que la responde, al menos en parte. Que solo mencione a los incas no basta.
   - Los juicios los hizo Claude (Claude Opus 5.5), igual que el texto del guion, antes de la sesión con voz real. Las pruebas con voz sintética solo comprobaron el programa y no cambiaron ningún juicio.
   - Un pasaje que aparece en otro pool y responde claramente a una unidad también se marcó para esa unidad (2 casos).
3. **Pares sin juzgar.** Como en MIRACL, un pasaje sin juicio cuenta como no relevante. Las frases de una sesión real cortan el guion por otros lugares, así que su top-10 puede traer pasajes sin juzgar. `evaluar_voz.py` los cuenta y los guarda en `registros/sesion_X.sin_juzgar.tsv`.
   - Se juzgan después, en una sola tanda.
   - El archivo junta los del guion y los de la voz, sin decir de cuál viene cada uno, para no favorecer a ninguno.

## Uso

```
python demo_voz.py --base miracl                                  # leer guion.md; terminar con q
python evaluar_voz.py registros\sesion_X.jsonl --base miracl      # WER, métricas y tiempos
```

`evaluar_voz.py --base miracl` alinea la transcripción con el guion palabra por palabra. Cada frase emitida hereda la unidad de la mayoría de sus palabras, como las frases de los experimentos heredan la pregunta de su fragmento.

El script da tres resultados:
- el guion por unidad, con el párrafo completo como consulta;
- el guion cortado igual que la voz;
- la transcripción.

Para los tres da acierto@1/3/10, MRR@10, nDCG@10 y Recall@10 por pasaje.

## La sesión de la tesis

`registros/sesion_20261213_214335.jsonl` es la exposición leída en voz alta el 13-12-2026, la que cita la tesis. Se evalúa con:

```
python evaluar_voz.py registros\sesion_20261213_214335.jsonl --base miracl
```

Esa sesión se grabó con otro entorno de Python 3.12 (Anaconda: torch 2.6.0, sentence-transformers 3.4.1, faiss-cpu 1.15.1), no con el de `requirements.txt`. Los tiempos y la memoria de su registro son de ese entorno. La evaluación da los mismos resultados con los dos.

## Origen y licencias

- Pasajes: MIRACL (Zhang et al., 2023, TACL), Apache 2.0, a partir de Wikipedia en español.
- `candidatos.tsv` trae el texto de esos pasajes, así que sigue bajo Apache 2.0.
- Guion, preguntas y juicios: escritos con Claude Opus 5.5 para esta prueba. Los datos del guion son conocimiento general de historia, pero no se verificaron uno por uno. Están bajo la licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es).
