"""Búsqueda de la demo sobre una de dos bases, elegida con --base:

  miracl       índice HNSW32 de los experimentos sobre 10^6 pasajes de MIRACL-es, la
               configuración recomendada en el Capítulo 7 (efSearch = 256).
  documentos   los documentos propios de documentos-demo/, indexados con indexar_carpeta.py
               (HNSW16, efSearch 128 según la misma regla). Cada resultado es un fragmento
               («archivo#página.k») y se cita como «documento, p. N».

FAISS devuelve posiciones; un SQLite da el título y el texto de cada una.

Archivos en datos/:
  hnsw32_1000000.faiss      copia de indices/ de rag-proactivo-experimentos (src/construir_indices.py)
  pasajes_1000000.sqlite    posición -> docid, título, texto (preparar_pasajes.py)
  documentos.faiss          índice de la base «documentos» (indexar_carpeta.py)
  documentos.sqlite         posición -> «archivo#página.k», «documento, p. N», texto

verificar y medir leen además datos/verificacion/, de rag-proactivo-experimentos:
  frases.jsonl, frases.npy  las frases y sus vectores (ver embedding.py)
  e2_hnsw32_ef256.csv       las filas de resultados/e2/e2.csv con config 1000000-hnsw32-ef256
                            e hilos 1, con solo las columnas consulta y resultados

El índice usado tiene la SHA-256 de SHA256_INDICE (resultados/indices/sumas.txt). HNSW se
construye con varios hilos, así que un índice reconstruido puede no ser idéntico, y entonces
verificar puede mostrar algunas diferencias con E2.

Uso:
  python busqueda.py "texto de una frase"                    # top-3 en MIRACL
  python busqueda.py --base documentos "texto de una frase"  # top-3 en los documentos
  python busqueda.py verificar              # MIRACL: compara con los resultados de E2 (EC2)
  python busqueda.py medir                  # MIRACL: tiempo de búsqueda por frase
  python busqueda.py --base documentos evaluar [--detalle]
      # documentos: consultas de pruebas/topics.*.tsv y juicios de pruebas/qrels.*.tsv;
      # acierto@1/3/10, MRR@10, nDCG@10 y Recall@10 por fragmento, como en MIRACL
"""

import argparse
import csv
import json
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
DATOS = AQUI / "datos"
INDICE = DATOS / "hnsw32_1000000.faiss"
PASAJES = DATOS / "pasajes_1000000.sqlite"
VERIFICACION = DATOS / "verificacion"
EF_SEARCH = 256
# la de hnsw32_1000000.faiss en resultados/indices/sumas.txt de los experimentos
SHA256_INDICE = "a12aa3af7407e6323258c366d504a64b0c784a83975e1eee24d3a461a320a301"
PRUEBAS = AQUI / "documentos-demo" / "pruebas"

# base -> (índice, textos). efSearch: el de la tabla meta del SQLite si lo trae; si no, EF_SEARCH.
BASES = {
    "miracl": (INDICE, PASAJES),
    "documentos": (DATOS / "documentos.faiss", DATOS / "documentos.sqlite"),
}


@dataclass
class Resultado:
    pos: int
    puntaje: float     # coseno entre la frase y el pasaje (vectores normalizados)
    docid: str = ""
    titulo: str = ""
    texto: str = ""


class Buscador:
    def __init__(self, base: str = "miracl", ef: int | None = None, hilos: int | None = None):
        import faiss
        if hilos:
            faiss.omp_set_num_threads(hilos)
        indice, pasajes = BASES[base]
        if not indice.exists():
            raise SystemExit(f"No existe {indice}. "
                             + ("Corre: python indexar_carpeta.py" if base == "documentos" else ""))
        self.base = base
        meta = {}
        if pasajes.exists():
            with sqlite3.connect(f"file:{pasajes.as_posix()}?mode=ro", uri=True) as c:
                meta = dict(c.execute("SELECT clave, valor FROM meta"))
        ef = ef or int(meta.get("ef_search", EF_SEARCH))
        self.indice = faiss.read_index(str(indice))
        hnsw = faiss.downcast_index(self.indice)
        hnsw.hnsw.efSearch = ef
        self.ef = ef
        # Los índices de los experimentos usan L2 al cuadrado; con vectores de norma 1,
        # L2² = 2 - 2·coseno, así que coseno = 1 - L2²/2 (mismo orden de resultados).
        self.es_l2 = self.indice.metric_type == faiss.METRIC_L2
        # en HNSW, la capa 0 tiene 2M vecinos y las superiores M
        self.descripcion = (f"base «{base}» · {type(hnsw).__name__} · {'L2' if self.es_l2 else 'IP'} · "
                            f"M = {hnsw.hnsw.nb_neighbors(1)} · "
                            f"efSearch = {ef} · {self.indice.ntotal:,} pasajes · d = {self.indice.d}")
        self.con = None
        if pasajes.exists():
            # solo lectura; check_same_thread=False permite usarlo desde un hilo de trabajo
            self.con = sqlite3.connect(f"file:{pasajes.as_posix()}?mode=ro", uri=True,
                                       check_same_thread=False)
            n = int(self.con.execute("SELECT valor FROM meta WHERE clave = 'pasajes'").fetchone()[0])
            assert n == self.indice.ntotal, f"el SQLite tiene {n} pasajes y el índice {self.indice.ntotal}"

    def buscar(self, vector: np.ndarray, k: int = 3) -> tuple[list[Resultado], float, float]:
        """(resultados, segundos de búsqueda FAISS, segundos de lectura del texto)."""
        t0 = time.perf_counter()
        D, I = self.indice.search(np.ascontiguousarray(vector, dtype=np.float32), k)
        t1 = time.perf_counter()
        res = [Resultado(int(i), float(1 - d / 2) if self.es_l2 else float(d))
               for i, d in zip(I[0], D[0]) if i >= 0]
        if self.con is not None:
            for r in res:
                r.docid, r.titulo, r.texto = self.con.execute(
                    "SELECT docid, titulo, texto FROM pasajes WHERE pos = ?", (r.pos,)).fetchone()
        return res, t1 - t0, time.perf_counter() - t1


def leer_frases() -> list[dict]:
    with open(VERIFICACION / "frases.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def cmd_verificar(b: Buscador) -> bool:
    """Con los vectores de las frases de los experimentos, el índice copiado debe devolver
    los mismos top-10 que E2 en EC2 (hnsw32, efSearch 256, 10^6, un hilo)."""
    import faiss
    faiss.omp_set_num_threads(1)              # como en E2
    frases = leer_frases()
    vectores = np.load(VERIFICACION / "frases.npy")
    with open(VERIFICACION / "e2_hnsw32_ef256.csv", encoding="utf-8", newline="") as f:
        e2 = {r["consulta"]: [int(x) for x in r["resultados"].split()] for r in csv.DictReader(f)}
    iguales_orden = iguales_conjunto = 0
    coincidencia = []
    t = time.perf_counter()
    for fr, v in zip(frases, vectores):
        ref = e2[f"{fr['sesion']}-{fr['frase']}"]
        _, I = b.indice.search(v[None, :], 10)
        mio = [int(x) for x in I[0]]
        iguales_orden += mio == ref
        iguales_conjunto += set(mio) == set(ref)
        coincidencia.append(len(set(mio) & set(ref)) / 10)
    s = time.perf_counter() - t
    n = len(frases)
    print(f"{n} frases buscadas en {s:.1f} s")
    print(f"top-10 idéntico y en el mismo orden que E2: {iguales_orden}/{n}")
    print(f"mismo conjunto top-10:                       {iguales_conjunto}/{n}")
    print(f"coincidencia media del top-10:               {np.mean(coincidencia) * 100:.3f} %")
    ok = iguales_conjunto == n
    print("VERIFICACIÓN:", "correcta" if ok else "DIFERENTE: revisar el índice o la versión de FAISS")
    return ok


def leer_topics(ruta: Path) -> list[tuple[str, str]]:
    """Formato de MIRACL: qid <TAB> consulta, sin encabezado."""
    with open(ruta, encoding="utf-8") as f:
        return [tuple(l.rstrip("\n").split("\t", 1)) for l in f if l.strip()]


def leer_qrels(ruta: Path) -> dict[str, set[str]]:
    """Formato de MIRACL: qid <TAB> Q0 <TAB> docid <TAB> relevancia. Solo cuentan los > 0."""
    out: dict[str, set[str]] = {}
    with open(ruta, encoding="utf-8") as f:
        for l in filter(str.strip, f):
            qid, _, docid, rel = l.rstrip("\n").split("\t")
            if int(rel) > 0:
                out.setdefault(qid, set()).add(docid)
    return out


def leer_juzgados(ruta: Path) -> dict[str, set[str]]:
    """Todos los docid juzgados de cada consulta, relevantes o no (para contar el top-10 sin juzgar)."""
    out: dict[str, set[str]] = {}
    with open(ruta, encoding="utf-8") as f:
        for l in filter(str.strip, f):
            qid, _, docid, _ = l.rstrip("\n").split("\t")
            out.setdefault(qid, set()).add(docid)
    return out


def _metricas(ids: list[str], relevantes: set[str]) -> dict:
    """Sobre el top-10 de pasajes (o fragmentos), en orden. Relevancia binaria, como en MIRACL:
    los docid relevantes de los qrels de la consulta; uno sin juicio cuenta como no relevante."""
    aciertos = [p in relevantes for p in ids[:10]]
    primero = next((i for i, a in enumerate(aciertos) if a), None)
    dcg = sum(1 / np.log2(i + 2) for i, a in enumerate(aciertos) if a)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevantes), 10)))
    return {"a1": primero == 0, "a3": primero is not None and primero < 3,
            "a10": primero is not None, "rr": 0 if primero is None else 1 / (primero + 1),
            "ndcg": dcg / idcg, "recall": sum(aciertos) / len(relevantes), "rango": primero}


def cmd_evaluar(b: Buscador, detalle: bool = False):
    """La base «documentos» con sus juicios, en el formato de MIRACL: pruebas/topics.*.tsv
    (consultas) y pruebas/qrels.*.tsv (fragmentos juzgados, docid «archivo#página.k», 0 o 1).
    Una consulta sin relevantes es de relleno: no entra en las métricas, solo en los cosenos."""
    if b.base != "documentos":
        raise SystemExit("evaluar es para --base documentos (MIRACL se evalúa en los experimentos).")
    from embedding import Codificador
    cod = Codificador()
    # docid de cada fragmento de la base, para detectar juicios que no apuntan a nada
    existentes = {d for (d,) in b.con.execute("SELECT docid FROM pasajes")}
    conjuntos = [("Preguntas", "preguntas"), ("Frases de la reunión", "reunion")]
    for nombre, archivo in conjuntos:
        topics = leer_topics(PRUEBAS / f"topics.{archivo}.tsv")
        qrels = leer_qrels(PRUEBAS / f"qrels.{archivo}.tsv")
        juzgados = leer_juzgados(PRUEBAS / f"qrels.{archivo}.tsv")
        faltan = sorted({d for ds in juzgados.values() for d in ds} - existentes)
        if faltan:
            raise SystemExit(f"qrels.{archivo}.tsv nombra fragmentos que no están en la base "
                             f"(¿se cambió un documento?): {faltan[:5]}")
        con_juicio = [q for q, _ in topics if q in qrels]
        sin_juicio = [q for q, _ in topics if q not in qrels]
        vec = cod.codificar([t for _, t in topics])
        m, coseno_1, margen, sin_juzgar = [], {}, {}, 0
        print(f"\n{nombre} (topics.{archivo}.tsv): {len(con_juicio)} con juicio"
              + (f", {len(sin_juicio)} de relleno" if sin_juicio else ""))
        for (qid, texto), v in zip(topics, vec):
            res, _, _ = b.buscar(v[None, :], 10)
            coseno_1[qid] = res[0].puntaje
            margen[qid] = res[0].puntaje - res[-1].puntaje
            if qid not in qrels:
                if detalle:
                    print(f"  {qid}  relleno   coseno {res[0].puntaje:.3f} · margen {margen[qid]:.3f}  "
                          f"→ {res[0].titulo}  «{texto[:60]}»")
                continue
            r = _metricas([x.docid for x in res], qrels[qid])
            m.append(r)
            sin_juzgar += sum(x.docid not in juzgados.get(qid, set()) for x in res)
            if detalle:
                rango = "—" if r["rango"] is None else f"#{r['rango'] + 1}"
                print(f"  {qid}  {rango:>3}  coseno {res[0].puntaje:.3f} · margen {margen[qid]:.3f}  "
                      f"→ {res[0].titulo}" + ("" if r["a1"] else f"   [relevantes: {'; '.join(sorted(qrels[qid]))}]"))
        n = len(m)
        print(f"  acierto@1 {sum(r['a1'] for r in m)}/{n} · acierto@3 {sum(r['a3'] for r in m)}/{n} · "
              f"acierto@10 {sum(r['a10'] for r in m)}/{n} · MRR@10 {np.mean([r['rr'] for r in m]):.3f} · "
              f"nDCG@10 {np.mean([r['ndcg'] for r in m]):.3f} · Recall@10 {np.mean([r['recall'] for r in m]):.3f}")
        print(f"  top-10 sin juzgar: {sin_juzgar}/{10 * n}; cuentan como no relevantes")
        if sin_juicio:
            con = [coseno_1[q] for q in con_juicio]
            sin = [coseno_1[q] for q in sin_juicio]
            mc = [margen[q] for q in con_juicio]
            ms = [margen[q] for q in sin_juicio]
            print(f"  coseno del 1.er resultado: con documento {np.mean(con):.3f} (mín {min(con):.3f}) · "
                  f"relleno {np.mean(sin):.3f} (máx {max(sin):.3f})")
            print(f"  margen (1.º − 10.º):        con documento {np.mean(mc):.3f} (mín {min(mc):.3f}) · "
                  f"relleno {np.mean(ms):.3f} (máx {max(ms):.3f})")


def cmd_medir(b: Buscador, n: int = 1000):
    vectores = np.load(VERIFICACION / "frases.npy")[:n]
    t_faiss, t_texto = [], []
    for v in vectores:
        _, a, c = b.buscar(v[None, :], 3)
        t_faiss.append(a * 1000)
        t_texto.append(c * 1000)
    print(f"{n} frases, una a la vez, top-3:")
    print(f"  búsqueda FAISS   p50 {np.percentile(t_faiss, 50):.2f} ms · p95 {np.percentile(t_faiss, 95):.2f} ms")
    print(f"  lectura de texto p50 {np.percentile(t_texto, 50):.2f} ms · p95 {np.percentile(t_texto, 95):.2f} ms")


def main():
    os.system("")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("accion", help='"verificar", "medir", "evaluar" o un texto entre comillas')
    ap.add_argument("--base", choices=list(BASES), default="miracl", help="def. miracl")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--ef-search", type=int, help="efSearch de HNSW (def. el de la base: 256 o 128)")
    ap.add_argument("--hilos", type=int, help="hilos de FAISS (def. los de OpenMP)")
    ap.add_argument("--detalle", action="store_true", help="evaluar: una línea por consulta")
    args = ap.parse_args()

    t = time.perf_counter()
    b = Buscador(args.base, ef=args.ef_search, hilos=args.hilos)
    print(f"Índice cargado en {time.perf_counter() - t:.1f} s: {b.descripcion}")

    if args.accion == "verificar":
        if args.base != "miracl":
            raise SystemExit("verificar compara con E2: solo para --base miracl")
        sys.exit(0 if cmd_verificar(b) else 1)
    elif args.accion == "medir":
        if args.base != "miracl":
            raise SystemExit("medir usa las frases de los experimentos: solo para --base miracl")
        cmd_medir(b)
    elif args.accion == "evaluar":
        cmd_evaluar(b, args.detalle)
    else:
        from embedding import Codificador
        cod = Codificador()
        v, s_emb = cod.frase(args.accion)
        res, s_busq, s_txt = b.buscar(v, args.k)
        print(f"embedding {s_emb * 1000:.1f} ms · búsqueda {s_busq * 1000:.2f} ms · texto {s_txt * 1000:.2f} ms\n")
        for j, r in enumerate(res, 1):
            print(f"{j}. [{r.puntaje:.3f}] {r.titulo}  ({r.docid})")
            print(f"   {r.texto[:300]}{'…' if len(r.texto) > 300 else ''}\n")


if __name__ == "__main__":
    main()
