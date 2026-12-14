"""Candidatos a juzgar para la exposición (guion.tsv), sobre los 10^6 pasajes de MIRACL-es.

Como en MIRACL, los juicios se hacen sobre un conjunto de candidatos (pool) que juntan dos
buscadores distintos, para no juzgar solo lo que encuentra el sistema que se evalúa:
  - denso: el índice HNSW32 de la demo con efSearch 1024 (más cerca de la búsqueda exacta), con
    cuatro formas de consulta por unidad: la pregunta, el párrafo completo, cada oración y
    ventanas de 20 y 40 palabras cada 10 palabras sobre todo el guion (la voz corta frases a
    mitad de oración y entre dos unidades; la ventana va a la unidad de la mayoría de sus palabras);
  - léxico: BM25 sobre título + texto, con la pregunta y con el párrafo.
De cada consulta se toman los 10 primeros. Como control de que no falten relevantes, se suman
todos los pasajes de los artículos de Wikipedia sobre el tema de cada unidad (ARTICULOS).
Las unidades X (saludo y despedida) son de relleno: no tienen pregunta ni candidatos.

Salida: candidatos.tsv (qid, docid, origen, título, texto), con encabezado, ordenado por qid.
Los juicios se escriben aparte, en qrels.exposicion.tsv (formato de MIRACL).

Uso:
  python exposicion-miracl\\candidatos.py
"""

import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))

from busqueda import Buscador, leer_topics  # noqa: E402

K = 10
EF_POOL = 1024
VENTANAS, PASO = (20, 40), 10
# artículos de la base (títulos exactos) que tratan el tema de cada unidad
ARTICULOS = {
    "E01": ["Imperio incaico", "Manco Cápac", "Civilización incaica", "Mitología incaica"],
    "E02": ["Pachacútec", "Guerra chanca-inca", "Batalla de Yahuarpampa", "Expansión incaica",
            "Tercera expansión incaica", "Imperio incaico"],
    "E03": ["Imperio incaico", "Suyos del Imperio incaico", "Gobierno del Imperio incaico",
            "Expansión incaica", "Civilización incaica"],
    "E04": ["Imperio incaico", "Civilización incaica", "Gobierno del Imperio incaico", "Aillu", "Panaca"],
    "E05": ["Imperio incaico", "Civilización incaica", "Gobierno del Imperio incaico", "Agricultura incaica"],
    "E06": ["Imperio incaico", "Civilización incaica", "Agricultura incaica", "Andén (agricultura)", "Chuño",
            "Acueductos incas"],
    "E07": ["Red vial del Tahuantinsuyo", "Chasqui", "Puente de cuerda inca", "Civilización incaica"],
    "E08": ["Quipu", "Quipucamayoc", "Imperio incaico", "Civilización incaica"],
    "E09": ["Religión incaica", "Mitología incaica", "Inti", "Huiracocha (dios)", "Pachamama", "Huaca",
            "Inti Raymi", "Coricancha", "Cosmovisión incaica", "Imperio incaico"],
    "E10": ["Arquitectura incaica", "Machu Picchu", "Hiram Bingham III", "Imperio incaico",
            "Civilización incaica"],
    "E11": ["Guerra civil incaica", "Huáscar", "Atahualpa", "Huayna Cápac", "Imperio incaico"],
    "E12": ["Conquista del Tahuantinsuyo", "Captura de Atahualpa", "Atahualpa", "Cuarto del Rescate",
            "Incas de Vilcabamba", "Túpac Amaru I", "Imperio incaico"],
}
# palabras vacías del español para BM25 (las más frecuentes; no cambian el orden de forma apreciable)
VACIAS = set("""a al algo algunas algunos ante antes como con contra cual cuando de del desde donde
dos e el ella ellas ellos en entre era eran es esa esas ese eso esos esta estaba estas este esto
estos fue fueron ha han hasta hay la las le les lo los mas me mi mucho muy ni no nos o otra otro
para pero por porque que quien se ser si sin sobre su sus tambien te tiene tienen todo todos tu
un una uno unos y ya""".split())


def normalizar(t: str) -> list[str]:
    t = "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")
    return [w for w in re.findall(r"[a-z0-9ñ]+", t) if w not in VACIAS and len(w) > 1]


def oraciones(t: str) -> list[str]:
    return [o.strip() for o in re.split(r"(?<=[.?!])\s+", t) if len(o.split()) >= 4]


class BM25:
    """BM25 (k1 = 0.9, b = 0.4, los valores de Pyserini que usó MIRACL) con matrices dispersas."""

    def __init__(self, textos: list[str], k1: float = 0.9, b: float = 0.4):
        from sklearn.feature_extraction.text import CountVectorizer
        self.vec = CountVectorizer(analyzer=normalizar, dtype=np.float32)
        tf = self.vec.fit_transform(textos).tocsc()            # pasajes x términos
        n = tf.shape[0]
        largo = np.asarray(tf.sum(axis=1)).ravel()
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        norma = k1 * (1 - b + b * largo / largo.mean())
        tf = tf.tocoo()
        datos = tf.data * (k1 + 1) / (tf.data + norma[tf.row])
        from scipy.sparse import csc_matrix
        self.peso = csc_matrix((datos.astype(np.float32), (tf.row, tf.col)), shape=tf.shape)

    def buscar(self, consulta: str, k: int = K) -> list[int]:
        q = self.vec.transform([consulta])
        cols = q.indices
        if not len(cols):
            return []
        puntaje = self.peso[:, cols] @ (self.idf[cols] * q.data)
        puntaje = np.asarray(puntaje).ravel()
        top = np.argpartition(-puntaje, k)[:k]
        return [int(i) for i in top[np.argsort(-puntaje[top])]]


def main():
    from embedding import Codificador

    guion = dict(l.rstrip("\n").split("\t", 1) for l in open(AQUI / "guion.tsv", encoding="utf-8") if l.strip())
    topics = leer_topics(AQUI / "topics.exposicion.tsv")
    b = Buscador("miracl", ef=EF_POOL)
    cod = Codificador()

    pool: dict[str, dict[int, set[str]]] = {q: {} for q, _ in topics}
    for qid, pregunta in topics:
        consultas = [("pregunta", pregunta), ("parrafo", guion[qid])] + \
                    [(f"oracion{i}", o) for i, o in enumerate(oraciones(guion[qid]), 1)]
        for (nombre, texto), v in zip(consultas, cod.codificar([t for _, t in consultas])):
            res, _, _ = b.buscar(v[None, :], K)
            for r in res:
                pool[qid].setdefault(r.pos, set()).add("denso")
    palabras, unidad = [], []
    for qid, texto in guion.items():
        palabras += texto.split()
        unidad += [qid] * len(texto.split())
    ventanas = []
    for largo in VENTANAS:
        for i in range(0, max(1, len(palabras) - largo + PASO), PASO):
            q = Counter(unidad[i:i + largo]).most_common(1)[0][0]
            if q in pool:                                  # las X (relleno) no tienen juicios
                ventanas.append((q, " ".join(palabras[i:i + largo])))
    for (qid, _), v in zip(ventanas, cod.codificar([t for _, t in ventanas])):
        res, _, _ = b.buscar(v[None, :], K)
        for r in res:
            pool[qid].setdefault(r.pos, set()).add("denso")
    for qid, titulos in ARTICULOS.items():
        for t in titulos:
            filas = b.con.execute("SELECT pos FROM pasajes WHERE titulo = ?", (t,)).fetchall()
            if not filas:
                raise SystemExit(f"{qid}: el artículo «{t}» no está en la base")
            for (pos,) in filas:
                pool[qid].setdefault(pos, set()).add("articulo")
    print("denso y artículos listos; cargando textos para BM25 (unos minutos)...", flush=True)

    textos = [f"{t} {x}" for t, x in b.con.execute("SELECT titulo, texto FROM pasajes ORDER BY pos")]
    bm25 = BM25(textos)
    for qid, pregunta in topics:
        for texto in (pregunta, guion[qid]):
            for pos in bm25.buscar(texto):
                pool[qid].setdefault(pos, set()).add("bm25")

    salida = AQUI / "candidatos.tsv"
    with open(salida, "w", encoding="utf-8", newline="\n") as f:
        f.write("qid\tdocid\torigen\ttitulo\ttexto\n")
        for qid, _ in topics:
            for pos, origen in sorted(pool[qid].items()):
                docid, titulo, texto = b.con.execute(
                    "SELECT docid, titulo, texto FROM pasajes WHERE pos = ?", (pos,)).fetchone()
                texto = " ".join(texto.split())
                f.write(f"{qid}\t{docid}\t{'+'.join(sorted(origen))}\t{titulo}\t{texto}\n")
    n = {q: len(p) for q, p in pool.items()}
    print(f"{sum(n.values())} candidatos en {salida.name}: " + ", ".join(f"{q} {c}" for q, c in n.items()))


if __name__ == "__main__":
    main()
