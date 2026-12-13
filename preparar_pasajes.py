"""Arma la tabla de pasajes que la demo muestra para cada resultado de la búsqueda.

FAISS devuelve posiciones: la posición i del índice es la línea i de base_<n>.txt
(los índices se construyeron con add() en ese orden). Este script recorre el corpus
MIRACL-es una vez y guarda, en un SQLite, posición → docid, título y texto.
Solo usa la biblioteca estándar, así que se corre donde estén la base y el corpus,
los de rag-proactivo-experimentos (src/preparar_bases.py y src/descargar_miracl.py):

  python3 preparar_pasajes.py \
      --base   rag-proactivo-experimentos/datos/bases/base_1000000.txt \
      --corpus rag-proactivo-experimentos/datos/miracl/miracl-corpus-v1.0-es \
      --salida pasajes_1000000.sqlite

Luego se copia a datos/ de la demo. Si el corpus está en WSL, conviene escribir el
SQLite en el disco de Linux y copiarlo después: sus bloqueos no funcionan bien sobre /mnt/.
"""

import argparse
import gzip
import hashlib
import json
import sqlite3
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--salida", required=True, type=Path)
    args = ap.parse_args()

    t0 = time.time()
    contenido = args.base.read_bytes()
    docids = contenido.decode("utf-8").splitlines()
    posicion = {d: i for i, d in enumerate(docids)}
    assert len(posicion) == len(docids), "docids repetidos en la base"
    print(f"base: {len(docids)} pasajes ({args.base.name})")

    if args.salida.exists():
        args.salida.unlink()
    con = sqlite3.connect(args.salida)
    con.execute("PRAGMA journal_mode = OFF")
    con.execute("PRAGMA synchronous = OFF")
    con.execute("CREATE TABLE pasajes (pos INTEGER PRIMARY KEY, docid TEXT NOT NULL, "
                "titulo TEXT NOT NULL, texto TEXT NOT NULL)")
    con.execute("CREATE TABLE meta (clave TEXT PRIMARY KEY, valor TEXT)")

    partes = sorted(args.corpus.glob("docs-*.jsonl.gz"),
                    key=lambda p: int(p.name.split("-")[1].split(".")[0]))
    lote, encontrados, leidos = [], 0, 0
    for parte in partes:
        with gzip.open(parte, "rt", encoding="utf-8") as f:
            for linea in f:
                leidos += 1
                p = json.loads(linea)
                i = posicion.get(p["docid"])
                if i is not None:
                    lote.append((i, p["docid"], p["title"], p["text"]))
                    if len(lote) >= 50_000:
                        con.executemany("INSERT INTO pasajes VALUES (?, ?, ?, ?)", lote)
                        encontrados += len(lote)
                        lote = []
        print(f"  {parte.name}: {leidos} leídos, {encontrados + len(lote)} de la base "
              f"({time.time() - t0:.0f} s)", flush=True)
    con.executemany("INSERT INTO pasajes VALUES (?, ?, ?, ?)", lote)
    encontrados += len(lote)

    n = con.execute("SELECT COUNT(*) FROM pasajes").fetchone()[0]
    assert n == len(docids), f"faltan {len(docids) - n} pasajes de la base en el corpus"
    # comprobación de orden: la posición i debe tener el docid de la línea i
    for i in (0, 1, len(docids) // 2, len(docids) - 1):
        d = con.execute("SELECT docid FROM pasajes WHERE pos = ?", (i,)).fetchone()[0]
        assert d == docids[i], (i, d, docids[i])

    con.executemany("INSERT INTO meta VALUES (?, ?)", [
        ("base", args.base.name),
        ("base_sha256", hashlib.sha256(contenido).hexdigest()),
        ("pasajes", str(n)),
    ])
    con.commit()
    con.execute("VACUUM")
    con.close()
    print(f"listo: {n} pasajes en {args.salida} ({args.salida.stat().st_size / 2**20:.0f} MiB, "
          f"{time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
