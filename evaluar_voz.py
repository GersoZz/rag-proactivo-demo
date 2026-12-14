"""Evalúa una sesión de voz de demo_voz.py contra su guion y sus juicios de relevancia.

Dos guiones, uno por base (--base):
  documentos  la reunión de documentos-demo/pruebas/topics.reunion.tsv (F01–F25, en orden),
              con qrels.reunion.tsv; un acierto es un fragmento relevante («archivo#página.k»).
  miracl      la exposición de exposicion-miracl/guion.tsv (X01, E01–E12, X02), con
              qrels.exposicion.tsv sobre los 10^6 pasajes de MIRACL-es; un acierto es el pasaje
              exacto («artículo#pasaje»).
En las dos, como en MIRACL y en los experimentos, la unidad es el pasaje exacto y uno sin juicio
cuenta como no relevante. Los pares del top-10 sin juzgar se guardan en
registros/sesion_X.sin_juzgar.tsv, para juzgarlos después de la sesión.

Compara tres cosas:
  - la transcripción: WER de Whisper frente al guion (también con las cifras normalizadas,
    para que «28» frente a «veintiocho» no cuente como error);
  - la recuperación: acierto@1/3/10, MRR@10, nDCG@10 y Recall@10 de la frase
    transcrita y del guion escrito cortado igual que la voz, para separar el efecto de Whisper
    del de la segmentación. El top-10 se vuelve a buscar con el texto de cada frase (la demo
    solo guarda el top-3);
  - los tiempos: retraso de la voz por frase, T = embedding + búsqueda + texto, y el factor
    de tiempo real (RTF) de Whisper.

La voz no siempre corta donde el guion. En documentos hay que decir qué líneas forman cada
frase emitida, con --grupos: una entrada por frase, separadas por «;», y las líneas de una
frase por «,» (se leen con --frases). En miracl no hace falta: cada palabra transcrita se
alinea con el guion (distancia de edición) y la frase hereda la unidad de la mayoría de sus
palabras, como las frases de los experimentos heredan la pregunta del fragmento.
Una frase sin qrels (saludo, despedida, relleno) no entra en las métricas.

Uso:
  python evaluar_voz.py registros\\sesion_X.jsonl --frases       # lista las frases emitidas
  python evaluar_voz.py registros\\sesion_X.jsonl --grupos "1;2;3;4;5;6;7;8,9;10;...;21,22,23;24;25"
  python evaluar_voz.py registros\\sesion_X.jsonl --base miracl
"""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from busqueda import PRUEBAS, Buscador, _metricas, leer_juzgados, leer_qrels, leer_topics

EXPOSICION = Path(__file__).resolve().parent / "exposicion-miracl"

# Cifras que Whisper escribe con dígitos y el guion con letras (las largas primero)
CIFRAS = {
    "documentos": [("veintiocho", "28"), ("veinticinco", "25"), ("treinta", "30"), ("tres mil", "3 mil"),
                   ("setenta y dos", "72"), ("ciento cuarenta", "140"), ("ochenta", "80"),
                   ("seis meses", "6 meses"), ("tres eventos", "3 eventos"), ("tres punto cinco", "3.5"),
                   ("siete", "7"), ("seiscientos", "600"), ("quinientos", "500")],
    "miracl": [("mil cuatrocientos treinta y ocho", "1438"), ("mil quinientos treinta y dos", "1532"),
               ("mil novecientos once", "1911"), ("cinco minutos", "5 minutos"),
               ("noveno", "9"), ("9.º", "9"), ("9º", "9")],
}


def palabras(t: str, cifras: list[tuple[str, str]] | None = None) -> list[str]:
    """Minúsculas, sin tildes ni puntuación; con cifras, números del guion en dígitos."""
    t = t.lower()
    if cifras:
        for a, b in cifras:
            t = t.replace(a, b)
        t = t.replace("3 .5", "3.5")
        t = re.sub(r"(\d)[.,](\d{3})\b", r"\1\2", t)      # 1.438 -> 1438
    t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", t)


def distancia(a: list[str], b: list[str]) -> int:
    """Distancia de edición por palabras (sustituciones + inserciones + borrados)."""
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


def alinear(a: list[str], b: list[str]) -> list[int | None]:
    """Para cada palabra de b, la posición en a con la que se alinea (acierto o sustitución),
    o None si es una inserción. Distancia de edición con retroceso."""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    out: list[int | None] = [None] * m
    i, j = n, m
    while i > 0 and j > 0:
        if d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            out[j - 1] = i - 1
            i, j = i - 1, j - 1
        elif d[i, j] == d[i, j - 1] + 1:
            j -= 1
        else:
            i -= 1
    return out


def leer_sesion(ruta: str):
    eventos = [json.loads(l) for l in open(ruta, encoding="utf-8") if l.strip()]
    return [d for d in eventos if d["tipo"] == "frase"], [d for d in eventos if d["tipo"] == "pasada"]


def filas_documentos(frases, grupos_txt):
    """(etiqueta, texto del guion, texto de la voz, relevantes) por frase emitida."""
    topics = dict(leer_topics(PRUEBAS / "topics.reunion.tsv"))
    qrels = leer_qrels(PRUEBAS / "qrels.reunion.tsv")
    grupos = [[f"F{int(x):02d}" for x in g.split(",")] for g in grupos_txt.split(";")]
    if len(grupos) != len(frases):
        raise SystemExit(f"--grupos tiene {len(grupos)} entradas y la sesión {len(frases)} frases")
    faltan = {q for g in grupos for q in g} ^ set(topics)
    if faltan:
        print(f"Aviso: líneas del guion que no están en --grupos o no existen: {sorted(faltan)}")
    return [("+".join(g), " ".join(topics[q] for q in g), d["texto"],
             set().union(*(qrels.get(q, set()) for q in g))) for g, d in zip(grupos, frases)], len(topics)


def filas_miracl(frases):
    """Alinea la transcripción con el guion; cada frase hereda la unidad de la mayoría de sus
    palabras, y su «guion cortado igual» va de la primera a la última palabra alineada."""
    guion = [l.rstrip("\n").split("\t", 1) for l in open(EXPOSICION / "guion.tsv", encoding="utf-8") if l.strip()]
    qrels = leer_qrels(EXPOSICION / "qrels.exposicion.tsv")
    tokens = []                                  # tokens originales del guion (con tildes y puntuación)
    ref, unidad, token_de = [], [], []           # palabra normalizada, su unidad y su token
    for qid, texto in guion:
        for tok in texto.split():
            tokens.append(tok)
            for w in palabras(tok):              # «Q'eswachaka» da dos palabras del mismo token
                ref.append(w)
                unidad.append(qid)
                token_de.append(len(tokens) - 1)
    hip, frase_de = [], []
    for k, d in enumerate(frases):
        for w in palabras(d["texto"]):
            hip.append(w)
            frase_de.append(k)
    a = alinear(ref, hip)
    filas = []
    for k, d in enumerate(frases):
        pos = [a[j] for j in range(len(hip)) if frase_de[j] == k and a[j] is not None]
        if not pos:
            filas.append(("—", "", d["texto"], set()))
            continue
        votos = Counter(unidad[p] for p in pos)
        q, n = votos.most_common(1)[0]
        etiqueta = q if n == len(pos) else f"{q}*"            # * = la frase abarca dos unidades
        texto_guion = " ".join(tokens[token_de[min(pos)]:token_de[max(pos)] + 1])
        filas.append((etiqueta, texto_guion, d["texto"], qrels.get(q, set())))
    vistas = {f[0].rstrip("*") for f in filas}
    faltan = [q for q, _ in guion if q not in vistas]
    if faltan:
        print(f"Aviso: unidades del guion sin ninguna frase propia: {faltan}")
    return filas, len(guion), [(q, t, qrels.get(q, set())) for q, t in guion]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sesion", help="registros/sesion_*.jsonl")
    ap.add_argument("--base", choices=["documentos", "miracl"], default="documentos",
                    help="la base con la que se corrió demo_voz.py (def. documentos)")
    ap.add_argument("--grupos", help="documentos: líneas del guion de cada frase emitida (ver arriba)")
    ap.add_argument("--frases", action="store_true", help="solo listar las frases emitidas")
    args = ap.parse_args()

    frases, pasadas = leer_sesion(args.sesion)
    if args.frases or (args.base == "documentos" and not args.grupos):
        for d in frases:
            print(f"{d['n']:>2}. {d['texto']}")
        if not args.frases:
            print("\nIndica con --grupos qué líneas del guion forman cada frase.")
        return

    unidades = None
    if args.base == "documentos":
        filas, n_guion = filas_documentos(frases, args.grupos)
        print(f"Sesión: {Path(args.sesion).name} · {len(frases)} frases emitidas para {n_guion} líneas del guion")
    else:
        filas, n_guion, unidades = filas_miracl(frases)
        print(f"Sesión: {Path(args.sesion).name} · {len(frases)} frases emitidas para {n_guion} unidades del guion")
        for k, (e, g, h, _) in enumerate(filas, 1):
            print(f"  {k:>2}. {e:<4} {h[:90]}")

    cif = CIFRAS[args.base]
    if args.base == "miracl":      # la WER, sobre el guion completo (incluye lo que la voz no emitió)
        r_txt = " ".join(t for _, t, _ in unidades)
        h_txt = " ".join(d["texto"] for d in frases)
        pares = [(r_txt, h_txt)]
    else:
        pares = [(r, h) for _, r, h, _ in filas]
    for nombre, c in [("WER", None), ("WER con cifras normalizadas", cif)]:
        e = sum(distancia(palabras(r, c), palabras(h, c)) for r, h in pares)
        n = sum(len(palabras(r, c)) for r, _ in pares)
        print(f"{nombre}: {e}/{n} = {e / n:.1%}")

    from embedding import Codificador
    cod = Codificador()
    b = Buscador(args.base)

    # pares (consulta, pasaje o fragmento) juzgados, relevantes o no, para contar el top-10 sin juzgar
    juzgados = leer_juzgados(EXPOSICION / "qrels.exposicion.tsv" if args.base == "miracl"
                             else PRUEBAS / "qrels.reunion.tsv")
    sin_juzgar: list[tuple[str, str, str, str]] = []

    def evaluar(consultas, nombre, detalle=False):
        """consultas: (etiqueta, texto, relevantes). Una consulta sin relevantes es de relleno."""
        m, con, sin, faltan = [], [], [], 0
        for (g, _, rel), v in zip(consultas, cod.codificar([c[1] for c in consultas])):
            res, _, _ = b.buscar(v[None, :], 10)
            if not rel:
                sin.append(res[0].puntaje)
                continue
            con.append(res[0].puntaje)
            r = _metricas([x.docid for x in res], rel) | {"g": g}
            m.append(r)
            # la etiqueta puede unir varias líneas del guion («F08+F09»); las de relleno no tienen juicios
            qids = [q for q in g.rstrip("*").split("+") if q in juzgados]
            for x in res:
                faltan += all(x.docid not in juzgados[q] for q in qids)
                sin_juzgar.extend((q, x.docid, x.titulo, x.texto) for q in qids if x.docid not in juzgados[q])
            if detalle:
                rango = "—" if r["rango"] is None else f"#{r['rango'] + 1}"
                print(f"    {g:<4} {rango:>3}  {res[0].titulo}")
        n = len(m)
        print(f"\n{nombre}: {n} con juicio" + (f", {len(sin)} de relleno" if sin else ""))
        print(f"  acierto@1 {sum(r['a1'] for r in m)}/{n} · acierto@3 {sum(r['a3'] for r in m)}/{n} · "
              f"acierto@10 {sum(r['a10'] for r in m)}/{n} · MRR@10 {np.mean([r['rr'] for r in m]):.3f} · "
              f"nDCG@10 {np.mean([r['ndcg'] for r in m]):.3f} · Recall@10 {np.mean([r['recall'] for r in m]):.3f}")
        print(f"  coseno del 1.er resultado: con juicio {np.mean(con):.3f} (mín {min(con):.3f})"
              + (f" · relleno {np.mean(sin):.3f} (máx {max(sin):.3f})" if sin else ""))
        print(f"  top-10 sin juzgar: {faltan}/{10 * n} ({faltan / (10 * n):.0%}); cuentan como no relevantes")
        return m

    if unidades:
        evaluar(unidades, "Guion escrito, una consulta por unidad (párrafo completo)", detalle=True)
    guion = evaluar([(f[0], f[1], f[3]) for f in filas], "Guion escrito, cortado como la voz")
    voz = evaluar([(f[0], f[2], f[3]) for f in filas], "Transcripción de Whisper")
    if sin_juzgar:
        # para ampliar los juicios después de la sesión, como en un pool de TREC
        ruta = Path(args.sesion).with_suffix(".sin_juzgar.tsv")
        with open(ruta, "w", encoding="utf-8", newline="\n") as f:
            for q, d, t, x in dict.fromkeys(sin_juzgar):
                f.write(f"{q}\t{d}\t{t}\t{' '.join(x.split())}\n")
        print(f"\nPares (consulta, pasaje) sin juzgar en algún top-10: {len(dict.fromkeys(sin_juzgar))}, en {ruta.name}")
    primero = "del primer pasaje" if args.base == "miracl" else "del primer fragmento"
    cambios = [(a["g"], a["rango"], h["rango"]) for a, h in zip(guion, voz) if a["rango"] != h["rango"]]
    if cambios:
        print(f"\nPuesto {primero} relevante (guion → voz):")
        f = lambda r: "—" if r is None else f"#{r + 1}"
        for g, a, h in cambios:
            print(f"  {g}: {f(a)} → {f(h)}")

    retraso = [d["retraso"] for d in frases]
    t = [d["embedding_ms"] + d["busqueda_ms"] + d["texto_ms"] for d in frases if d["embedding_ms"] is not None
         and d["busqueda_ms"] is not None]
    print(f"\nRetraso de la voz por frase: mediana {np.median(retraso):.2f} s · p95 {np.percentile(retraso, 95):.2f} s"
          f" · máx {max(retraso):.2f} s")
    if t:
        busq = [d["busqueda_ms"] for d in frases if d["busqueda_ms"] is not None]
        print(f"T = embedding + búsqueda + texto: mediana {np.median(t):.1f} ms · p95 {np.percentile(t, 95):.1f} ms"
              f" · máx {max(t):.1f} ms · búsqueda sola p95 {np.percentile(busq, 95):.2f} ms")
    # solo hasta la última frase: después la sesión puede quedar abierta en silencio
    fin = max(d["emision_real"] for d in frases)
    dts = [p["dt"] for p in pasadas if p["reloj"] <= fin]
    print(f"Whisper hasta la última frase: {len(dts)} pasadas en {fin:.0f} s · RTF ≈ {sum(dts) / fin:.2f}"
          f" · pasada mediana {np.median(dts):.2f} s, p95 {np.percentile(dts, 95):.2f} s")


if __name__ == "__main__":
    main()
