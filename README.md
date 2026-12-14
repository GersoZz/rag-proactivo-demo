# rag-proactivo-demo

Demo de la tesis *Análisis de latencia y precisión en índices de búsqueda vectorial para flujos de texto continuo en tiempo real* (Universidad Nacional de Ingeniería, Ciencia de la Computación).

Escucha una conversación por el micrófono y, por cada frase, muestra los fragmentos más parecidos de una carpeta de documentos, con el nombre del documento y la página. Funciona en una computadora personal, solo con CPU y sin red.

Es el repositorio de la demo del Apéndice A de la tesis (Sección 6.5). Los experimentos están en otro repositorio, [rag-proactivo-experimentos](https://github.com/GersoZz/rag-proactivo-experimentos).

No es una aplicación terminada, sino dos programas que se ejecutan en una terminal: `indexar_carpeta.py`, que prepara la carpeta de documentos, y `demo_voz.py`, que escucha la conversación y muestra los resultados.

## Contenido

| Carpeta o archivo | Contenido |
|---|---|
| `demo_voz.py` | La demo: micrófono o archivo de audio, faster-whisper, segmentación, *embedding* y búsqueda |
| `indexar_carpeta.py` | El indexador de una carpeta de documentos PDF, Word y texto |
| `busqueda.py`, `embedding.py` | La búsqueda y el *embedding*, comunes a la demo y a la evaluación |
| `segmentacion.py` | Copia idéntica de `src/segmentacion.py` de los experimentos (misma SHA-256) |
| `evaluar_voz.py` | La evaluación de una sesión con voz: WER, métricas y tiempos |
| `documentos-demo/` | Los 18 documentos de la base de prueba, sus textos de origen y, en `pruebas/`, las consultas y los juicios. Tiene su propio README. |
| `generar_documentos.py` | El script que convirtió los textos en archivos PDF, Word y de texto |
| `documentos-demo/pruebas/exportar_tsv.py` | Pasa las consultas al formato de MIRACL y comprueba que cada consulta con página esperada tenga un fragmento relevante |
| `exposicion-miracl/` | El guion, las preguntas y los juicios de la exposición sobre MIRACL; `candidatos.py` elige los pasajes que se juzgan. Tiene su propio README. |
| `preparar_pasajes.py` | Prepara la base de 10⁶ pasajes a partir de los archivos de los experimentos |
| `generar_audio_prueba.ps1` | Genera `prueba.wav`, un audio de prueba de 64 s con la voz española de Windows |
| `registros/` | Las dos sesiones con voz que cita la tesis: la reunión (12-12-2026) y la exposición (13-12-2026) |

El repositorio no incluye los modelos, que se descargan de Hugging Face la primera vez, ni los índices, que se construyen con `indexar_carpeta.py` o se copian de los experimentos. Los dos van en carpetas que Git ignora: `modelos/` y `datos/`.

## Entorno

Python 3.12 en Windows y solo CPU:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

`requirements.txt` fija las versiones exactas. Las del *embedding* (torch, transformers, sentence-transformers) y la de FAISS son las mismas que en los experimentos.

La primera ejecución descarga a `modelos/` Whisper `small` (≈ 480 MB) y multilingual-e5-small (≈ 470 MB). Después la demo funciona sin red: si e5-small ya está en `modelos/`, activa `HF_HUB_OFFLINE=1`.

Las cifras de la tesis se midieron en una PC con un AMD Ryzen 7 5700G de 8 núcleos, 62 GiB de RAM y Windows 10, sin usar la GPU.

## Uso

**Base «documentos».** Indexa `documentos-demo/` (u otra carpeta) en `datos/documentos.*`. Con menos de 10⁴ fragmentos usa HNSW16 con efSearch 128, según la regla de recomendación de la tesis:

```powershell
.\.venv\Scripts\python indexar_carpeta.py
.\.venv\Scripts\python indexar_carpeta.py "C:/ruta/a/mi/carpeta"
.\.venv\Scripts\python busqueda.py --base documentos "¿cuánto costaban los polos?"
.\.venv\Scripts\python demo_voz.py --base documentos
```

**Base «miracl».** Los 10⁶ pasajes de MIRACL-es con el índice HNSW32 de los experimentos (efSearch 256). Se preparan una vez a partir de los archivos de rag-proactivo-experimentos:

```
python preparar_pasajes.py --base rag-proactivo-experimentos/datos/bases/base_1000000.txt \
    --corpus rag-proactivo-experimentos/datos/miracl/miracl-corpus-v1.0-es --salida pasajes_1000000.sqlite
```

Luego se copian a `datos/` el SQLite y `rag-proactivo-experimentos/indices/hnsw32_1000000.faiss`, cuya SHA-256 está en `resultados/indices/sumas.txt` de los experimentos.

```powershell
.\.venv\Scripts\python demo_voz.py                        # micrófono, base miracl
```

**Opciones de la demo:**

```powershell
.\.venv\Scripts\python demo_voz.py --archivo prueba.wav   # un audio reproducido a velocidad real
.\.venv\Scripts\python demo_voz.py --modelo base          # más rápido, con más errores
.\.venv\Scripts\python demo_voz.py --hilos 4              # menos hilos para Whisper
.\.venv\Scripts\python demo_voz.py --sin-embedding        # solo voz y segmentación
.\.venv\Scripts\python demo_voz.py --listar-dispositivos  # elegir micrófono con --dispositivo N
.\.venv\Scripts\python demo_voz.py --help
```

`q` o Ctrl+C termina la sesión y muestra un resumen. En pantalla, el texto blanco ya está confirmado y el gris es la hipótesis que todavía puede cambiar. Cada frase muestra el motivo de corte (`silencio`, `l_max` o `final`), su retraso, el tiempo de *embedding* y búsqueda, y los tres fragmentos más cercanos, cada uno como «documento, p. N» con su coseno.

`--archivo` acepta un WAV de 16 kHz, mono y 16 bits, como el de `generar_audio_prueba.ps1`, y otros formatos (mp3, m4a…) a través de PyAV:

```powershell
powershell -ExecutionPolicy Bypass -File generar_audio_prueba.ps1
```

Cada ejecución guarda `registros/sesion_*.jsonl`, con un evento por pasada de Whisper, por palabra (tiempos y retraso) y por frase (texto, motivo, instantes ideal y real, tiempos y resultados), y un resumen final con la configuración y la memoria pico.

## Cómo funciona

- **Segmentación.** El mismo código que los experimentos, con τ = 1.5 s, L_min = 8 y L_max = 64.
- **Transcripción en vivo.** faster-whisper `small`, con enteros de 8 bits y tantos hilos como núcleos físicos. Whisper no está hecho para transcribir en vivo, así que cada segundo se vuelve a transcribir el audio acumulado, y una palabra se confirma cuando dos pasadas seguidas coinciden (LocalAgreement-2, de Whisper-Streaming). Solo las palabras confirmadas llegan al segmentador.
- ***Embedding*.** La misma revisión de multilingual-e5-small que los experimentos, con el prefijo `query: `. Se calcula entre dos pasadas de Whisper, así que los dos no compiten por la CPU.
- **Indexador.** Fragmentos de unas 100 palabras que no cruzan de una página a otra. La página es la física en los PDF, la de los saltos de página explícitos en los Word y la del carácter `\f` en los `.txt`. Se vectorizan como los pasajes de MIRACL: prefijo `passage: ` y el nombre del documento como título.

Ajustes de faster-whisper elegidos en las pruebas:

| Ajuste | Motivo |
|---|---|
| `temperature=0` | Los reintentos con temperatura llegaron a tardar 9.8 s en una pasada de 2 s de audio |
| Sin `initial_prompt` (`--prompt` lo activa) | El texto previo se repetía en los silencios |
| Recorte del buffer solo en silencios (`--recorte-agresivo` corta tras cada palabra) | Cortar tras cada palabra dejaba bordes a mitad de palabra y producía alucinaciones |
| Descartar pasadas con más de 6 palabras por segundo | Filtro simple de alucinaciones |
| VAD de Silero (`vad_filter=True`) | Evita transcribir silencio o ruido |

## Cómo reproducir las cifras de la tesis

**Mismas piezas que los experimentos.** `verificar` necesita en `datos/verificacion/` las frases y los vectores de los experimentos y sus resultados de E2 (ver el comienzo de `embedding.py` y de `busqueda.py`):

```powershell
.\.venv\Scripts\python embedding.py verificar   # coseno mínimo 0.9999999 con los vectores de EC2
.\.venv\Scripts\python busqueda.py verificar    # top-10 igual en conjunto al de E2 en las 3905 frases
```

**Resultados con texto escrito** (base de prueba, 142 fragmentos):

```powershell
.\.venv\Scripts\python indexar_carpeta.py
.\.venv\Scripts\python busqueda.py --base documentos evaluar
```

| Consultas | acierto@1 | acierto@3 | acierto@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| 42 preguntas | 33/42 | 38/42 | 42/42 | 0.864 | 0.817 |
| 21 frases de la reunión | 11/21 | 18/21 | 20/21 | 0.700 | 0.701 |

**Resultados con voz: la reunión.** `--grupos` dice qué líneas del guion forman cada frase emitida: dos líneas de relleno cortas se unieron a la siguiente, y una pausa menor que τ unió la línea 21 con la 22 y la 23.

```powershell
.\.venv\Scripts\python evaluar_voz.py registros\sesion_20261212_220717.jsonl --grupos "1;2;3;4;5;6;7;8,9;10;11;12;13;14;15;16;17;18;19;20;21,22,23;24;25"
```

| Entrada (20 frases con juicio) | acierto@1 | acierto@3 | acierto@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| Guion escrito, cortado como la voz | 10/20 | 17/20 | 19/20 | 0.685 | 0.690 |
| Transcripción de Whisper | 11/20 | 18/20 | 19/20 | 0.715 | 0.740 |

WER 13.6 % (8.8 % sin contar las cifras escritas con dígitos). Tiempo de respuesta T (*embedding*, búsqueda y lectura del texto): mediana 27 ms y p95 35 ms. Retraso de la voz por frase: mediana 5.1 s y p95 11.7 s.

**Resultados con voz: la exposición sobre MIRACL** (HNSW32, efSearch 256, 10⁶ pasajes; ver `exposicion-miracl/README.md`):

```powershell
.\.venv\Scripts\python evaluar_voz.py registros\sesion_20261213_214335.jsonl --base miracl
```

| Entrada (12 párrafos con juicio) | acierto@1 | acierto@3 | acierto@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| Guion, un párrafo por consulta | 8/12 | 10/12 | 10/12 | 0.750 | 0.450 |
| Guion cortado como la voz | 8/12 | 9/12 | 10/12 | 0.720 | 0.397 |
| Transcripción de Whisper | 8/12 | 8/12 | 10/12 | 0.695 | 0.334 |

WER 15.1 % (13.5 %). T: mediana 43 ms y p95 51 ms. Retraso de la voz: mediana 7.1 s y p95 20.2 s.

**Memoria y procesadores más modestos.** Con el audio de prueba y la base «documentos», el resumen de la demo da la memoria pico (1.6 GiB en la tesis). Con menos hilos, la mediana del retraso de la voz pasó de 4.1 s con 8 hilos a 6.4 s con 4 y 7.7 s con 2, y con el modelo `base` y 2 hilos fue de 2.0 s:

```powershell
.\.venv\Scripts\python demo_voz.py --archivo prueba.wav --base documentos --hilos 4
.\.venv\Scripts\python demo_voz.py --archivo prueba.wav --base documentos --modelo base --hilos 2
```

Los tiempos y la memoria dependen del equipo y de la voz, así que una nueva sesión no los repite exactamente. Las métricas de las sesiones de `registros/` sí se repiten: dan lo mismo con el entorno de `requirements.txt` y con el de Anaconda con que se grabó la exposición.

## Licencia

- **Código**: MIT, ver `LICENSE`.
- **Datos propios** (`documentos-demo/`, `exposicion-miracl/` salvo `candidatos.tsv`, y `registros/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es). Se pueden usar y modificar citando la tesis.
- **MIRACL**: `exposicion-miracl/candidatos.tsv` trae el texto de pasajes de MIRACL (Zhang et al., 2023), a partir de Wikipedia en español, con licencia Apache 2.0. Los demás pasajes no están en este repositorio: se descargan con los scripts de rag-proactivo-experimentos.
