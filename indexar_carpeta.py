"""Indexa una carpeta de documentos propios (PDF, Word y texto) para la demo: la base «documentos».

Cada documento se lee página por página y cada página se divide en fragmentos de unas
100 palabras que no cruzan de una página a otra, así cada resultado se cita como
«documento, p. N». Los fragmentos se vectorizan como los pasajes de MIRACL en los
experimentos: e5-small, prefijo "passage: ", texto = título (nombre del archivo) + espacio +
texto, vectores normalizados.

Cómo se cuenta la página:
  .pdf   la página física (pypdf). Se quitan las líneas que se repiten en la mayoría de las
         páginas (pie y encabezado) y las líneas cortas que terminan en «Página N».
  .docx  un Word no guarda números de página (Word los calcula al dibujarlo): se cuentan los
         saltos de página explícitos. El pie del Word está fuera del cuerpo y no se lee.
  .txt   las páginas se separan con el carácter de salto de página (\\f), si lo hay.

Índice: la regla de recomendación de la tesis (Tabla de recomendaciones del Capítulo 7,
con frases y 4 GiB o más). Hasta 10^4 fragmentos, HNSW16 con efSearch 128; más, HNSW32 con
efSearch 256. Mismos ajustes de construcción que los experimentos: L2, efConstruction 200.

Salida, en datos/ (mismo esquema que la base de MIRACL, para que busqueda.py use las dos):
  documentos.faiss     el índice
  documentos.sqlite    posición -> docid («archivo#página.k», el k-ésimo fragmento de la
                       página, como «artículo#pasaje» en MIRACL), título («documento, p. N»),
                       texto, documento, página; y la tabla meta (incluye efSearch)

Los juicios de documentos-demo/pruebas/qrels.*.tsv nombran fragmentos. Los fragmentos salen
siempre iguales de los mismos documentos; si se cambia un documento o el largo de los
fragmentos, hay que revisar los juicios (busqueda.py evaluar avisa si alguno ya no existe).
El texto de los PDF depende también de la versión de pypdf: requirements.txt fija la que
se usó para los juicios.

Uso:
  python indexar_carpeta.py                       # documentos-demo/
  python indexar_carpeta.py "C:/ruta/a/mi/carpeta"
  python indexar_carpeta.py --ver 5               # muestra 5 fragmentos al azar al terminar
"""

import argparse
import hashlib
import random
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
CARPETA = AQUI / "documentos-demo"
DATOS = AQUI / "datos"
EXTENSIONES = (".pdf", ".docx", ".txt")

PALABRAS_OBJETIVO = 100    # largo deseado de un fragmento
PALABRAS_MAX = 130         # una oración más no puede pasar de aquí
PALABRAS_MIN = 25          # un resto más corto se une al fragmento anterior de la misma página
EF_CONSTRUCCION = 200      # como en los experimentos


# ------------------------------------------------------------------ lectura por página

def paginas_pdf(ruta: Path) -> list[str]:
    from pypdf import PdfReader
    paginas = [(p.extract_text() or "").splitlines() for p in PdfReader(ruta).pages]
    # pie y encabezado: líneas que, sin sus números, se repiten en más de la mitad de las páginas
    def forma(l):
        return re.sub(r"\d+", "#", l.strip())
    repetidas = set()
    if len(paginas) > 1:
        cuenta = Counter(f for lineas in paginas for f in {forma(l) for l in lineas if l.strip()})
        repetidas = {f for f, n in cuenta.items() if n > len(paginas) / 2}
    salida = []
    for lineas in paginas:
        limpias = []
        for l in lineas:
            if forma(l) in repetidas:
                continue
            if re.search(r"Página \d+\s*$", l) and len(l.split()) <= 15:
                continue                                    # línea corta con «Página N»: es el pie
            limpias.append(l)
        salida.append("\n".join(limpias))
    return salida


def paginas_docx(ruta: Path) -> list[str]:
    """Recorre el cuerpo en orden (párrafos y tablas) y corta en cada salto de página explícito."""
    from docx import Document
    from docx.oxml.ns import qn
    cuerpo = Document(ruta).element.body
    paginas, actual = [], []
    for el in cuerpo.iterchildren():
        if el.tag == qn("w:p"):
            parrafo = []
            for r in el.iter(qn("w:r")):
                for hijo in r.iterchildren():
                    if hijo.tag == qn("w:br") and hijo.get(qn("w:type")) == "page":
                        actual.append("".join(parrafo))
                        paginas.append("\n".join(actual))
                        actual, parrafo = [], []
                    elif hijo.tag == qn("w:t"):
                        parrafo.append(hijo.text or "")
                    elif hijo.tag == qn("w:tab"):
                        parrafo.append(" ")
            actual.append("".join(parrafo))
        elif el.tag == qn("w:tbl"):
            for fila in el.iter(qn("w:tr")):
                celdas = ["".join(t.text or "" for t in c.iter(qn("w:t"))).strip()
                          for c in fila.iter(qn("w:tc"))]
                actual.append(" | ".join(c for c in celdas if c) + ".")
    paginas.append("\n".join(actual))
    return paginas


def paginas_txt(ruta: Path) -> list[str]:
    return ruta.read_text(encoding="utf-8", errors="replace").split("\f")


LECTORES = {".pdf": paginas_pdf, ".docx": paginas_docx, ".txt": paginas_txt}


# ------------------------------------------------------------------ fragmentos

def oraciones(texto: str) -> list[str]:
    """Une las líneas de la página y la corta en oraciones (o en filas de tabla)."""
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"(\w)-\n(\w)", r"\1\2", texto)          # palabra cortada con guion al final de línea
    texto = re.sub(r"\s*\n\s*", " ", texto).strip()
    partes = re.split(r"(?<=[.!?:;])\s+(?=[¿¡«(A-ZÁÉÍÓÚÑ0-9\-•*|])", texto)
    salida = []
    for p in partes:                                         # una «oración» demasiado larga (p. ej. una tabla sin puntos)
        w = p.split()
        for i in range(0, len(w), PALABRAS_MAX):
            salida.append(" ".join(w[i:i + PALABRAS_MAX]))
    return [s for s in salida if s]


def fragmentos(texto: str) -> list[str]:
    grupos, actual, n = [], [], 0
    for o in oraciones(texto):
        k = len(o.split())
        if actual and (n + k > PALABRAS_MAX or n >= PALABRAS_OBJETIVO):
            grupos.append(actual)
            actual, n = [], 0
        actual.append(o)
        n += k
    if actual:
        if grupos and n < PALABRAS_MIN:
            grupos[-1] += actual
        else:
            grupos.append(actual)
    return [" ".join(g) for g in grupos]


# ------------------------------------------------------------------ índice

def regla_recomendacion(n: int) -> tuple[int, int]:
    """(M, efSearch) según la tabla de recomendaciones (frases, 4 GiB o más)."""
    return (16, 128) if n <= 10_000 else (32, 256)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("carpeta", nargs="?", type=Path, default=CARPETA)
    ap.add_argument("--nombre", default="documentos", help="nombre de los archivos de salida en datos/")
    ap.add_argument("--ver", type=int, default=0, help="fragmentos al azar para revisar al terminar")
    args = ap.parse_args()

    t0 = time.perf_counter()
    archivos = sorted(p for p in args.carpeta.iterdir() if p.suffix.lower() in EXTENSIONES)
    if not archivos:
        raise SystemExit(f"No hay .pdf, .docx ni .txt en {args.carpeta}")

    filas = []   # (docid, titulo, texto, documento, pagina)
    huella = hashlib.sha256()
    print(f"Leyendo {len(archivos)} documentos de {args.carpeta}")
    for ruta in archivos:
        huella.update(ruta.name.encode() + ruta.read_bytes())
        paginas = LECTORES[ruta.suffix.lower()](ruta)
        antes = len(filas)
        for n_pag, texto in enumerate(paginas, 1):
            for k, frag in enumerate(fragmentos(texto), 1):
                filas.append((f"{ruta.name}#{n_pag}.{k}", f"{ruta.stem}, p. {n_pag}", frag, ruta.name, n_pag))
        largos = [len(f[2].split()) for f in filas[antes:]]
        print(f"  {ruta.name[:58]:58s} {len(paginas):2d} págs. · {len(largos):3d} fragmentos "
              f"({min(largos, default=0)}–{max(largos, default=0)} palabras)")
    n = len(filas)
    largos = [len(f[2].split()) for f in filas]
    print(f"{n} fragmentos · {np.mean(largos):.0f} palabras de media · "
          f"lectura en {time.perf_counter() - t0:.1f} s")

    from embedding import PREFIJO_PASAJE, Codificador
    t = time.perf_counter()
    cod = Codificador()
    # title_text, como en los experimentos: título + espacio + texto
    textos = [f"{Path(doc).stem} {texto}" for _, _, texto, doc, _ in filas]
    vectores = cod.codificar(textos, prefijo=PREFIJO_PASAJE, progreso=True)
    s_emb = time.perf_counter() - t
    print(f"Vectores: {vectores.shape} en {s_emb:.1f} s ({n / s_emb:.0f} fragmentos por segundo)")

    import faiss
    M, ef = regla_recomendacion(n)
    indice = faiss.IndexHNSWFlat(vectores.shape[1], M)           # L2, como en los experimentos
    indice.hnsw.efConstruction = EF_CONSTRUCCION
    indice.add(vectores)
    DATOS.mkdir(exist_ok=True)
    ruta_indice = DATOS / f"{args.nombre}.faiss"
    ruta_sqlite = DATOS / f"{args.nombre}.sqlite"
    faiss.write_index(indice, str(ruta_indice))

    if ruta_sqlite.exists():
        ruta_sqlite.unlink()
    con = sqlite3.connect(ruta_sqlite)
    con.execute("CREATE TABLE pasajes (pos INTEGER PRIMARY KEY, docid TEXT NOT NULL, titulo TEXT NOT NULL, "
                "texto TEXT NOT NULL, documento TEXT NOT NULL, pagina INTEGER NOT NULL)")
    con.execute("CREATE TABLE meta (clave TEXT PRIMARY KEY, valor TEXT)")
    con.executemany("INSERT INTO pasajes VALUES (?, ?, ?, ?, ?, ?)",
                    [(i, *f) for i, f in enumerate(filas)])
    con.executemany("INSERT INTO meta VALUES (?, ?)", [
        ("pasajes", str(n)),
        ("documentos", str(len(archivos))),
        ("carpeta", str(args.carpeta)),
        ("carpeta_sha256", huella.hexdigest()),
        ("indice", f"HNSW{M}"),
        ("ef_search", str(ef)),
        ("ef_construction", str(EF_CONSTRUCCION)),
        ("palabras_fragmento", f"{PALABRAS_OBJETIVO} (máx. {PALABRAS_MAX})"),
    ])
    con.commit()
    con.close()

    # comprobación: cada fragmento debe encontrarse a sí mismo como primer resultado
    indice.hnsw.efSearch = ef
    _, I = indice.search(vectores, 1)
    propios = float(np.mean(I[:, 0] == np.arange(n)))
    print(f"Índice HNSW{M} (efSearch {ef}) en {ruta_indice.name} y textos en {ruta_sqlite.name}; "
          f"cada fragmento se encuentra a sí mismo en el {propios * 100:.1f} % de los casos. "
          f"Total {time.perf_counter() - t0:.1f} s.")

    for f in random.Random(0).sample(filas, min(args.ver, n)):
        print(f"\n[{f[1]}] {f[2]}")


if __name__ == "__main__":
    main()
