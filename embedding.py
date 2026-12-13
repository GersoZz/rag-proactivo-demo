"""Embedding de las frases para la demo: e5-small con la misma configuración de los experimentos.

Copia de config/vectores.yaml de rag-proactivo-experimentos (no cambiar sin cambiar los experimentos):
  modelo intfloat/multilingual-e5-small, revisión 614241f6…, d = 384,
  prefijo "query: " en las frases y "passage: " en los pasajes (título + espacio + texto),
  vectores normalizados (norma 1), float32.

Uso:
  python embedding.py "texto de prueba"     # vector de una frase y su tiempo
  python embedding.py verificar             # compara con los vectores de los experimentos
  python embedding.py medir                 # tiempo por frase, una a la vez (como en vivo)

verificar y medir leen datos/verificacion/frases.jsonl y frases.npy, copiados de
rag-proactivo-experimentos: conversaciones/frases.jsonl y datos/vectores/frases.npy
(este último se calcula con src/vectores.py; su SHA-256 está en resultados/vectores/sumas.json).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

MODELO = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DIMENSION = 384
PREFIJO_CONSULTA = "query: "
PREFIJO_PASAJE = "passage: "     # texto del pasaje: título + espacio + texto (texto_pasaje: title_text)
LOTE = 16                      # el mismo lote de los experimentos (afecta el relleno, no el resultado)

AQUI = Path(__file__).resolve().parent
VERIFICACION = AQUI / "datos" / "verificacion"


class Codificador:
    def __init__(self, hilos: int | None = None):
        import torch
        from sentence_transformers import SentenceTransformer
        if hilos:
            torch.set_num_threads(hilos)
        self.modelo = SentenceTransformer(MODELO, revision=REVISION, device="cpu",
                                          cache_folder=str(AQUI / "modelos"))
        self.codificar(["calentamiento"])   # la primera llamada es más lenta

    def codificar(self, textos: list[str], lote: int = LOTE, progreso: bool = False,
                  prefijo: str = PREFIJO_CONSULTA) -> np.ndarray:
        """Vectores normalizados. prefijo = PREFIJO_PASAJE al indexar documentos."""
        v = self.modelo.encode([prefijo + t for t in textos], batch_size=lote,
                               normalize_embeddings=True, convert_to_numpy=True,
                               show_progress_bar=progreso)
        v = np.asarray(v, dtype=np.float32)
        assert v.shape == (len(textos), DIMENSION)
        return v

    def frase(self, texto: str) -> tuple[np.ndarray, float]:
        """Vector (1, 384) de una frase y segundos que tomó."""
        t = time.perf_counter()
        v = self.codificar([texto])
        return v, time.perf_counter() - t


def leer_frases() -> list[str]:
    with open(VERIFICACION / "frases.jsonl", encoding="utf-8") as f:
        return [json.loads(l)["texto"] for l in f]


def cmd_verificar(cod: Codificador):
    """Los vectores de esta PC deben coincidir con los de los experimentos (frases.npy)."""
    textos = leer_frases()
    ref = np.load(VERIFICACION / "frases.npy")
    assert ref.shape == (len(textos), DIMENSION), ref.shape
    t = time.perf_counter()
    v = cod.codificar(textos, progreso=True)
    s = time.perf_counter() - t
    cos = (v * ref).sum(axis=1)                 # ambos normalizados: producto punto = coseno
    dif = np.abs(v - ref).max(axis=1)
    normas = np.linalg.norm(v, axis=1)
    print(f"\n{len(textos)} frases en {s:.1f} s ({len(textos) / s:.0f} por segundo)")
    print(f"normas                {normas.min():.6f} – {normas.max():.6f}")
    print(f"coseno con los experimentos  mín {cos.min():.7f} · media {cos.mean():.7f}")
    print(f"diferencia máxima por componente  {dif.max():.2e} (media de máximos {dif.mean():.2e})")
    # ¿cambia el orden de los resultados? se compara el vecino más cercano entre frases
    vecino_ref = np.argsort(-(ref @ ref.T), axis=1)[:, 1:11]
    vecino_v = np.argsort(-(v @ v.T), axis=1)[:, 1:11]
    iguales = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(vecino_ref, vecino_v)])
    print(f"top-10 entre frases igual al de los experimentos  {iguales * 100:.2f} %")
    ok = cos.min() > 0.9999
    print("VERIFICACIÓN:", "correcta" if ok else "DIFERENTE: revisar versiones o revisión del modelo")
    return ok


def cmd_medir(cod: Codificador, n: int = 300):
    """Una frase a la vez, como llegan en la demo (lote de 1)."""
    textos = leer_frases()[:n]
    tiempos = []
    for t in textos:
        _, s = cod.frase(t)
        tiempos.append(s * 1000)
    largos = [len(t.split()) for t in textos]
    print(f"{n} frases de {min(largos)}–{max(largos)} palabras (media {np.mean(largos):.0f}), una a la vez:")
    print(f"  p50 {np.percentile(tiempos, 50):.1f} ms · p95 {np.percentile(tiempos, 95):.1f} ms · "
          f"máx {max(tiempos):.1f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("accion", help='"verificar", "medir" o un texto entre comillas')
    ap.add_argument("--hilos", type=int, help="hilos de torch (def. los que elija torch)")
    args = ap.parse_args()

    t = time.perf_counter()
    cod = Codificador(args.hilos)
    import torch
    print(f"e5-small cargado en {time.perf_counter() - t:.1f} s (torch {torch.__version__}, "
          f"{torch.get_num_threads()} hilos)")

    if args.accion == "verificar":
        sys.exit(0 if cmd_verificar(cod) else 1)
    elif args.accion == "medir":
        cmd_medir(cod)
    else:
        v, s = cod.frase(args.accion)
        print(f"vector {v.shape} · norma {np.linalg.norm(v):.6f} · {s * 1000:.1f} ms")
        print("primeras componentes:", np.round(v[0, :6], 4))


if __name__ == "__main__":
    main()
