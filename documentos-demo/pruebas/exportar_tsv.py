"""Exporta las consultas al formato de MIRACL y comprueba los juicios por fragmento.

Los CSV son la fuente de las consultas: hechos.csv trae la pregunta, la respuesta, la página
donde está y la clave (un texto literal de esa página); conversacion.csv trae las frases de la
reunión y su página esperada. Este script deja junto a ellos:

  topics.preguntas.tsv   qid <TAB> consulta     H01..H42
  topics.reunion.tsv     qid <TAB> frase        F01..F25, también las de relleno

Los juicios (qrels.preguntas.tsv y qrels.reunion.tsv) no se generan aquí: se juzgaron por
fragmento, como en MIRACL: qid <TAB> Q0 <TAB> «archivo#página.k» <TAB> 0 o 1. Un fragmento es
relevante si responde la consulta, al menos en parte; uno sin juicio cuenta como no relevante.
El script solo comprueba que sigan de acuerdo con los CSV: cada consulta con página esperada
tiene al menos un fragmento relevante, y las de relleno no tienen ninguno.

Uso:  python documentos-demo/pruebas/exportar_tsv.py
"""

import csv
from pathlib import Path

AQUI = Path(__file__).resolve().parent


def escribir(nombre: str, filas: list[tuple[str, str, bool]]):
    """filas: (qid, texto, tiene página esperada)."""
    with open(AQUI / f"topics.{nombre}.tsv", "w", encoding="utf-8", newline="") as f:
        for qid, texto, _ in filas:
            assert "\t" not in texto and "\n" not in texto, qid
            f.write(f"{qid}\t{texto}\n")
    juicios = relevantes = 0
    con_relevante = set()
    with open(AQUI / f"qrels.{nombre}.tsv", encoding="utf-8") as f:
        for l in filter(str.strip, f):
            qid, _, _, rel = l.rstrip("\n").split("\t")
            juicios += 1
            if int(rel) > 0:
                relevantes += 1
                con_relevante.add(qid)
    esperadas = {q for q, _, e in filas if e}
    if con_relevante != esperadas:
        raise SystemExit(f"qrels.{nombre}.tsv no coincide con el CSV: {sorted(con_relevante ^ esperadas)}")
    print(f"{nombre}: {len(filas)} consultas ({len(esperadas)} con juicio) · "
          f"{juicios} juicios por fragmento, {relevantes} relevantes")


def main():
    with open(AQUI / "hechos.csv", encoding="utf-8", newline="") as f:
        escribir("preguntas", [(h["id"], h["pregunta"], bool(h["documento"])) for h in csv.DictReader(f)])
    with open(AQUI / "conversacion.csv", encoding="utf-8", newline="") as f:
        escribir("reunion", [(f"F{int(c['n']):02d}", c["frase"], bool(c["documento"]))
                             for c in csv.DictReader(f)])


if __name__ == "__main__":
    main()
