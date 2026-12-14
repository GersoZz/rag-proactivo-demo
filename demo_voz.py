"""Demo del módulo de voz local para la demo de la tesis.

Flujo: micrófono (o un archivo reproducido a velocidad real)
       -> faster-whisper (en CPU, local, sin red)
       -> palabras con tiempos
       -> segmentación por silencios (tau, L_min, L_max; mismo código que los experimentos)
       -> frases (aquí terminaría el módulo: cada frase iría a e5-small + FAISS).

Cómo se transcribe en vivo: Whisper no es un modelo de streaming. Cada `paso` segundos
se vuelve a transcribir el audio acumulado (buffer) y se confirman solo las palabras que
coinciden en dos pasadas seguidas (LocalAgreement-2, como en whisper_streaming). Las
palabras confirmadas pasan al segmentador; las pendientes se muestran en gris.

Lo que mide (y guarda en registros/*.jsonl):
  - retraso de palabra: instante en que se confirma - fin de la palabra en el audio;
  - retraso de frase: instante en que la demo emite la frase - instante ideal
    (fin de la última palabra + tau, o fin de la palabra L_max), es decir, lo que
    la voz agrega por encima del segmentador ideal de los experimentos;
  - tiempo de cada pasada de Whisper y factor de tiempo real (RTF).

Uso:
  python demo_voz.py                         # micrófono, modelo small
  python demo_voz.py --archivo prueba.wav    # archivo reproducido a velocidad real
  python demo_voz.py --modelo base           # ~3 s más rápido en CPU, pero con más errores
  python demo_voz.py --base documentos       # busca en documentos-demo/ (indexar_carpeta.py)
  python demo_voz.py --listar-dispositivos
"""

import argparse
import json
import os
import queue
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # Windows sin modo desarrollador
# El runtime de Intel Fortran (MKL, que traen numpy/torch de Anaconda) instala su propio
# manejador de Ctrl+C en Windows y puede impedir que Python reciba la interrupción.
os.environ.setdefault("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1")
# Si los modelos ya están descargados, no tocar la red (RNF2: funciona desconectado)
if (Path(__file__).resolve().parent / "modelos" / "models--intfloat--multilingual-e5-small").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
from faster_whisper import WhisperModel, decode_audio

from segmentacion import Frase, Segmentador

SR = 16000          # Whisper trabaja a 16 kHz
BLOQUE = 0.1        # segundos por bloque de audio que entrega la fuente
AQUI = Path(__file__).resolve().parent

# Colores ANSI (os.system("") los activa en la consola de Windows)
GRIS, NEGRITA, VERDE, AMARILLO, CIAN, FIN = "\033[90m", "\033[1m", "\033[32m", "\033[33m", "\033[36m", "\033[0m"


# --------------------------------------------------------------------------- fuentes

class FuenteMicrofono:
    def __init__(self, dispositivo=None):
        import sounddevice as sd
        self.q: queue.Queue = queue.Queue()
        self.terminado = threading.Event()   # el micrófono no termina solo (Ctrl+C)
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                     blocksize=int(SR * BLOQUE), device=dispositivo,
                                     callback=self._cb)

    def _cb(self, data, frames, t, status):
        self.q.put(data[:, 0].copy())

    def iniciar(self):
        self.stream.start()

    def detener(self):
        self.stream.stop()
        self.stream.close()


class FuenteArchivo:
    """Entrega un archivo de audio en bloques de 100 ms al ritmo real, como el micrófono."""

    def __init__(self, ruta: str, silencio_final: float = 3.0):
        audio = self._leer_wav(ruta)
        if audio is None:            # otros formatos: faster-whisper (PyAV)
            audio = decode_audio(ruta, sampling_rate=SR)
        self.audio = np.concatenate([audio, np.zeros(int(SR * silencio_final), np.float32)])
        self.q: queue.Queue = queue.Queue()
        self.terminado = threading.Event()
        self.hilo = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _leer_wav(ruta: str) -> np.ndarray | None:
        """WAV de 16 kHz, mono, 16 bits (el de generar_audio_prueba.ps1) sin pasar por PyAV,
        cuya API cambia entre versiones (av 19 ya no acepta metadata_errors)."""
        import wave
        if not ruta.lower().endswith(".wav"):
            return None
        with wave.open(ruta, "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
                return None
            datos = w.readframes(w.getnframes())
        return np.frombuffer(datos, dtype=np.int16).astype(np.float32) / 32768.0

    def _run(self):
        b, t0 = int(SR * BLOQUE), time.perf_counter()
        for i, ini in enumerate(range(0, len(self.audio), b)):
            espera = t0 + (i + 1) * BLOQUE - time.perf_counter()
            if espera > 0:
                time.sleep(espera)
            self.q.put(self.audio[ini:ini + b])
        self.terminado.set()

    def iniciar(self):
        self.hilo.start()

    def detener(self):
        pass


# --------------------------------------------------------------------------- transcripción en vivo

@dataclass
class Palabra:
    texto: str
    ini: float   # segundos desde el inicio del flujo
    fin: float


def normalizar(p: str) -> str:
    return re.sub(r"[^\w]", "", p.lower())


class TranscriptorEnVivo:
    def __init__(self, modelo: WhisperModel, idioma: str, beam: int, max_buffer: float,
                 agresivo: bool = False, contexto: float = 0.0):
        self.modelo, self.idioma, self.beam, self.max_buffer = modelo, idioma, beam, max_buffer
        self.agresivo = agresivo   # cortar tras cada palabra confirmada (rápido) o solo en silencios
        self.contexto = contexto   # segundos de audio ya confirmado que se dejan al inicio del buffer
        self.usar_prompt = False   # pasar lo ya confirmado como initial_prompt (puede filtrarse en silencios)
        self.buffer = np.zeros(0, np.float32)
        self.offset = 0.0                  # instante del flujo donde empieza el buffer
        self.confirmadas: list[Palabra] = []
        self.fin_confirmado = 0.0
        self.pendiente: list[Palabra] = []  # hipótesis anterior aún sin confirmar
        self.alucinaciones = 0              # pasadas descartadas por exceso de palabras

    def agregar(self, audio: np.ndarray):
        self.buffer = np.concatenate([self.buffer, audio])

    @property
    def fin_audio(self) -> float:
        return self.offset + len(self.buffer) / SR

    def _transcribir(self) -> list[Palabra]:
        # Contexto: lo confirmado que ya salió del buffer (ayuda a la ortografía y a nombres propios)
        previo = [w.texto for w in self.confirmadas if w.fin <= self.offset][-40:] if self.usar_prompt else []
        segs, _ = self.modelo.transcribe(
            self.buffer, language=self.idioma, beam_size=self.beam, word_timestamps=True,
            vad_filter=True, vad_parameters={"min_silence_duration_ms": 500},
            # temperatura fija: sin los reintentos (hasta 5 decodificaciones) que disparan el tiempo
            temperature=0.0, condition_on_previous_text=False,
            initial_prompt=" ".join(previo) or None)
        hip = []
        for s in segs:
            for w in s.words or []:
                t = w.word.strip()
                if t and normalizar(t):
                    hip.append(Palabra(t, self.offset + w.start, self.offset + w.end))
        # Alucinación (p. ej. una frase repetida): más palabras de las que caben en el audio
        if len(hip) > 6 * len(self.buffer) / SR + 3:
            self.alucinaciones += 1
            return []
        # Quitar lo ya confirmado que sigue dentro del buffer: por tiempo y por solapamiento
        hip = [w for w in hip if w.ini > self.fin_confirmado - 0.1]
        if hip and self.confirmadas:
            for n in range(min(5, len(hip), len(self.confirmadas)), 0, -1):
                cola = [normalizar(w.texto) for w in self.confirmadas[-n:]]
                if cola == [normalizar(w.texto) for w in hip[:n]]:
                    hip = hip[n:]
                    break
        return hip

    def pasada(self, forzar: bool = False) -> tuple[list[Palabra], list[Palabra], float]:
        """Transcribe el buffer. Devuelve (palabras nuevas confirmadas, pendientes, segundos de cómputo).
        Con forzar=True (fin del flujo) se confirma la hipótesis pendiente de la pasada anterior,
        sin volver a transcribir: una pasada nueva sobre el final recortado duplicaba palabras."""
        if forzar:
            nuevas, self.pendiente = self.pendiente, []
            if nuevas:
                self.confirmadas += nuevas
                self.fin_confirmado = nuevas[-1].fin
            return nuevas, [], 0.0

        t0 = time.perf_counter()
        hip = self._transcribir()
        dt = time.perf_counter() - t0

        # LocalAgreement-2: se confirma el prefijo común con la pasada anterior
        nuevas = []
        for a, b in zip(self.pendiente, hip):
            if normalizar(a.texto) != normalizar(b.texto):
                break
            nuevas.append(b)
        self.pendiente = hip[len(nuevas):]
        if nuevas:
            self.confirmadas += nuevas
            self.fin_confirmado = nuevas[-1].fin

        self._recortar(hip)
        return nuevas, self.pendiente, dt

    def _recortar(self, hip: list[Palabra]):
        # Un buffer corto mantiene cada pasada rápida: se corta apenas todo lo escuchado está confirmado.
        dur = len(self.buffer) / SR
        if not hip and self.fin_confirmado <= self.offset and dur > 2.0:
            corte = self.fin_audio - 1.0          # solo silencio: guardar el último segundo
        elif self.fin_confirmado - self.offset > self.contexto and (not self.pendiente or self.agresivo):
            corte = self.fin_confirmado - self.contexto   # cortar tras lo confirmado, con un margen
        elif dur > self.max_buffer and self.fin_confirmado > self.offset:
            corte = self.fin_confirmado           # buffer largo: cortar tras lo confirmado
        else:
            return
        n = int((corte - self.offset) * SR)
        if n > 0:
            self.buffer = self.buffer[n:]
            self.offset += n / SR


# --------------------------------------------------------------------------- pantalla y registro

def tecla_salir() -> bool:
    """«q» en la consola termina la sesión como Ctrl+C (en Windows; sin bloquear)."""
    try:
        import msvcrt
    except ImportError:
        return False
    salir = False
    while msvcrt.kbhit():
        salir |= msvcrt.getwch().lower() == "q"
    return salir


def memoria_pico() -> tuple[float, float] | None:
    """(GiB de memoria física pico, GiB de memoria privada pico) del proceso, en Windows.
    Se lee al final, desde el mismo proceso: medir desde fuera durante la sesión le quita CPU."""
    try:
        import psutil
        m = psutil.Process().memory_info()
        return round(m.peak_wset / 2**30, 2), round(m.peak_pagefile / 2**30, 2)
    except (ImportError, AttributeError):        # psutil ausente o fuera de Windows
        return None


def percentil(xs, p):
    return float(np.percentile(xs, p)) if xs else float("nan")


class Demo:
    def __init__(self, args):
        self.args = args
        self.seg = Segmentador(args.tau, args.l_min, args.l_max)
        self.t0 = None                       # reloj de pared del inicio del flujo
        self.n_frases = 0
        self.texto_frase: list[str] = []     # palabras confirmadas de la frase en curso
        self.retrasos_palabra, self.retrasos_frase, self.pasadas = [], [], []
        self.motivos: dict[str, int] = {}
        self.codificador = None              # embedding.Codificador (None con --sin-embedding)
        self.tiempos_embedding: list[float] = []
        self.buscador = None                 # busqueda.Buscador (None con --sin-busqueda)
        self.tiempos_busqueda: list[float] = []
        self.tiempos_texto: list[float] = []
        self.tiempos_total: list[float] = []
        Path(AQUI / "registros").mkdir(exist_ok=True)
        self.log = open(AQUI / "registros" / f"sesion_{datetime.now():%Y%m%d_%H%M%S}.jsonl",
                        "w", encoding="utf-8", buffering=1)   # por líneas: nada se pierde si se cierra a la fuerza

    def reloj(self) -> float:
        return time.perf_counter() - self.t0

    def registrar(self, **d):
        self.log.write(json.dumps(d, ensure_ascii=False) + "\n")

    def linea_viva(self, pendiente: list[Palabra]):
        ancho = shutil.get_terminal_size((100, 20)).columns - 4
        conf = " ".join(self.texto_frase)
        pend = " ".join(w.texto for w in pendiente)
        quitar = len(conf) + 1 + len(pend) - ancho
        if quitar > 0:                  # línea muy larga: mostrar solo el final
            if quitar < len(conf):
                conf = "…" + conf[quitar + 1:]
            else:
                pend, conf = "…" + pend[quitar - len(conf):], ""
        sys.stdout.write(f"\r\033[K  {conf} {GRIS}{pend}{FIN}")
        sys.stdout.flush()

    def palabra(self, w: Palabra):
        r = self.reloj() - w.fin
        self.retrasos_palabra.append(r)
        self.registrar(tipo="palabra", texto=w.texto, ini=round(w.ini, 3), fin=round(w.fin, 3),
                       confirmada=round(self.reloj(), 3), retraso=round(r, 3))
        for f in self.seg.palabra(w.texto, w.ini, w.fin):
            self.emitir(f)
        self.texto_frase.append(w.texto)
        # si la palabra cerró la frase por l_max, la frase en curso queda vacía
        if self.seg.actual == []:
            self.texto_frase = []

    def emitir(self, f: Frase):
        ahora = self.reloj()
        retraso = ahora - f.emision
        self.n_frases += 1
        self.retrasos_frase.append(retraso)
        self.motivos[f.motivo] = self.motivos.get(f.motivo, 0) + 1
        texto = " ".join(f.palabras)

        # Embedding y búsqueda (síncronos: corren entre dos pasadas de Whisper, sin competir
        # por la CPU). Es el tiempo T que mide la tesis: embedding + búsqueda.
        t_emb = t_busq = t_txt = None
        resultados = []
        if self.codificador is not None:
            vector, s = self.codificador.frase(texto)
            t_emb = s * 1000
            self.tiempos_embedding.append(t_emb)
            if self.buscador is not None:
                resultados, s_b, s_t = self.buscador.buscar(vector, self.args.resultados)
                t_busq, t_txt = s_b * 1000, s_t * 1000
                self.tiempos_busqueda.append(t_busq)
                self.tiempos_texto.append(t_txt)
                self.tiempos_total.append(t_emb + t_busq + t_txt)

        self.registrar(tipo="frase", n=self.n_frases, palabras=f.n, motivo=f.motivo,
                       pausas_unidas=f.pausas_unidas, emision_ideal=round(f.emision, 3),
                       emision_real=round(ahora, 3), retraso=round(retraso, 3),
                       embedding_ms=None if t_emb is None else round(t_emb, 2),
                       busqueda_ms=None if t_busq is None else round(t_busq, 3),
                       texto_ms=None if t_txt is None else round(t_txt, 3), texto=texto,
                       resultados=[{"pos": r.pos, "docid": r.docid, "titulo": r.titulo,
                                    "coseno": round(r.puntaje, 4)} for r in resultados])
        unidas = f" · {f.pausas_unidas} pausa(s) unida(s)" if f.pausas_unidas else ""
        salida = [
            f"\r\033[K{VERDE}{NEGRITA}▶ Frase {self.n_frases}{FIN} "
            f"{CIAN}[{f.motivo} · {f.n} palabras{unidas} · ideal {f.emision:.2f} s · "
            f"emitida {ahora:.2f} s · retraso de la voz {retraso:+.2f} s]{FIN}\n",
            f"  {texto}\n"]
        if t_emb is None:
            salida.append(f"  {GRIS}→ embedding y búsqueda desactivados (--sin-embedding){FIN}\n")
        elif t_busq is None:
            salida.append(f"  {GRIS}→ embedding en {t_emb:.1f} ms; búsqueda desactivada{FIN}\n")
        else:
            salida.append(f"  {GRIS}→ embedding {t_emb:.1f} ms + búsqueda HNSW {t_busq:.2f} ms "
                          f"+ texto {t_txt:.2f} ms = {t_emb + t_busq + t_txt:.1f} ms{FIN}\n")
            ancho = shutil.get_terminal_size((100, 20)).columns - 8
            for j, r in enumerate(resultados, 1):
                frag = r.texto if len(r.texto) <= ancho else r.texto[:ancho - 1] + "…"
                salida.append(f"    {AMARILLO}{j}. {NEGRITA}{r.titulo}{FIN} "
                              f"{GRIS}(coseno {r.puntaje:.3f}){FIN}\n       {frag}\n")
        sys.stdout.write("".join(salida) + "\n")
        self.texto_frase = []   # la palabra que llega (si la hay) se agrega después en palabra()

    def resumen(self, audio_total: float):
        rtf = sum(p["dt"] for p in self.pasadas) / audio_total if audio_total else float("nan")
        dts = [p["dt"] for p in self.pasadas]
        bufs = [p["buffer"] for p in self.pasadas]
        print(f"\n{NEGRITA}Resumen{FIN}")
        print(f"  audio procesado        {audio_total:.1f} s en {len(self.pasadas)} pasadas")
        print(f"  frases emitidas        {self.n_frases}  {self.motivos}")
        print(f"  retraso de palabra     p50 {percentil(self.retrasos_palabra, 50):.2f} s · "
              f"p95 {percentil(self.retrasos_palabra, 95):.2f} s")
        print(f"  retraso de frase       p50 {percentil(self.retrasos_frase, 50):+.2f} s · "
              f"p95 {percentil(self.retrasos_frase, 95):+.2f} s   (sobre el ideal fin + tau)")
        print(f"  pasada de Whisper      p50 {percentil(dts, 50):.2f} s · p95 {percentil(dts, 95):.2f} s · "
              f"buffer medio {np.mean(bufs) if bufs else 0:.1f} s")
        print(f"  factor de tiempo real  {rtf:.2f}  (cómputo / audio; < 1 aguanta el ritmo)")
        print(f"  pasadas descartadas    {self.tr.alucinaciones}  (alucinación: demasiadas palabras)")
        if self.tiempos_embedding:
            print(f"  embedding por frase    p50 {percentil(self.tiempos_embedding, 50):.1f} ms · "
                  f"p95 {percentil(self.tiempos_embedding, 95):.1f} ms")
        if self.tiempos_busqueda:
            print(f"  búsqueda HNSW          p50 {percentil(self.tiempos_busqueda, 50):.2f} ms · "
                  f"p95 {percentil(self.tiempos_busqueda, 95):.2f} ms")
            print(f"  embedding + búsqueda   p50 {percentil(self.tiempos_total, 50):.1f} ms · "
                  f"p95 {percentil(self.tiempos_total, 95):.1f} ms   (límite de la tesis: 100 ms)")
        memoria = memoria_pico()
        if memoria:
            print(f"  memoria (pico)         {memoria[0]:.2f} GiB física (working set) · "
                  f"{memoria[1]:.2f} GiB privada reservada")
        print(f"  registro               {self.log.name}")
        self.registrar(tipo="resumen", audio=round(audio_total, 2), frases=self.n_frases,
                       memoria_pico_gib=memoria[0] if memoria else None,
                       memoria_privada_pico_gib=memoria[1] if memoria else None,
                       motivos=self.motivos, rtf=round(rtf, 3),
                       retraso_palabra_p50=percentil(self.retrasos_palabra, 50),
                       retraso_palabra_p95=percentil(self.retrasos_palabra, 95),
                       retraso_frase_p50=percentil(self.retrasos_frase, 50),
                       retraso_frase_p95=percentil(self.retrasos_frase, 95),
                       pasada_p50=percentil(dts, 50), pasada_p95=percentil(dts, 95),
                       embedding_p50=percentil(self.tiempos_embedding, 50),
                       embedding_p95=percentil(self.tiempos_embedding, 95),
                       busqueda_p50=percentil(self.tiempos_busqueda, 50),
                       busqueda_p95=percentil(self.tiempos_busqueda, 95),
                       total_p50=percentil(self.tiempos_total, 50),
                       total_p95=percentil(self.tiempos_total, 95),
                       indice=self.buscador.descripcion if self.buscador else None,
                       modelo=self.args.modelo, paso=self.args.paso, beam=self.args.beam,
                       recorte="agresivo" if self.args.recorte_agresivo else "silencios",
                       alucinaciones=self.tr.alucinaciones, prompt=self.args.prompt,
                       contexto=self.args.contexto,
                       tau=self.args.tau, l_min=self.args.l_min, l_max=self.args.l_max)
        self.log.close()


# --------------------------------------------------------------------------- bucle principal

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archivo", help="audio a reproducir a velocidad real en lugar del micrófono")
    ap.add_argument("--dispositivo", type=int, help="índice del micrófono (ver --listar-dispositivos)")
    ap.add_argument("--listar-dispositivos", action="store_true")
    ap.add_argument("--modelo", default="small",
                    help="tiny, base, small, medium… (def. small; base es ~3 s más rápido pero con más errores)")
    ap.add_argument("--idioma", default="es")
    ap.add_argument("--beam", type=int, default=1, help="1 = greedy, más rápido (def. 1)")
    ap.add_argument("--hilos", type=int, default=max(1, (os.cpu_count() or 8) // 2),
                    help="hilos de CPU; por defecto los núcleos físicos (la mitad de los lógicos)")
    ap.add_argument("--paso", type=float, default=1.0, help="segundos entre pasadas de Whisper (def. 1.0)")
    ap.add_argument("--max-buffer", type=float, default=15.0, help="segundos máximos de audio por pasada")
    ap.add_argument("--recorte-agresivo", action="store_true",
                    help="recortar el buffer tras cada palabra confirmada (pasadas más cortas, "
                         "pero más errores en los bordes); por defecto se recorta solo en silencios")
    ap.add_argument("--contexto", type=float, default=0.0,
                    help="segundos de audio ya confirmado que quedan al inicio del buffer (def. 0)")
    ap.add_argument("--prompt", action="store_true",
                    help="pasar el texto ya confirmado como contexto (initial_prompt); mejora nombres "
                         "propios, pero puede repetirse en los silencios")
    ap.add_argument("--sin-embedding", action="store_true",
                    help="solo voz y segmentación, sin e5-small ni búsqueda")
    ap.add_argument("--sin-busqueda", action="store_true", help="embedding sin búsqueda")
    ap.add_argument("--resultados", type=int, default=3, help="pasajes por frase (def. 3)")
    ap.add_argument("--base", choices=["miracl", "documentos"], default="miracl",
                    help="miracl: 10^6 pasajes de MIRACL-es; documentos: documentos-demo/ (def. miracl)")
    ap.add_argument("--ef-search", type=int,
                    help="efSearch de HNSW (def. el recomendado para la base: 256 en miracl, 128 en documentos)")
    ap.add_argument("--tau", type=float, default=1.5)
    ap.add_argument("--l-min", type=int, default=8)
    ap.add_argument("--l-max", type=int, default=64)
    args = ap.parse_args()

    os.system("")   # activa los colores ANSI en la consola de Windows
    if args.listar_dispositivos:
        import sounddevice as sd
        print(sd.query_devices())
        return

    print(f"Cargando faster-whisper '{args.modelo}' (CPU, int8, {args.hilos} hilos)…")
    t = time.perf_counter()
    modelo = WhisperModel(args.modelo, device="cpu", compute_type="int8", cpu_threads=args.hilos,
                          download_root=str(AQUI / "modelos"))
    modelo.transcribe(np.zeros(SR, np.float32), language=args.idioma)   # calentamiento
    print(f"Modelo listo en {time.perf_counter() - t:.1f} s. "
          f"Segmentación: tau = {args.tau} s, L_min = {args.l_min}, L_max = {args.l_max}.")

    fuente = FuenteArchivo(args.archivo) if args.archivo else FuenteMicrofono(args.dispositivo)
    tr = TranscriptorEnVivo(modelo, args.idioma, args.beam, args.max_buffer,
                            agresivo=args.recorte_agresivo, contexto=args.contexto)
    tr.usar_prompt = args.prompt
    demo = Demo(args)
    demo.tr = tr
    if not args.sin_embedding:
        from embedding import Codificador
        t = time.perf_counter()
        demo.codificador = Codificador()
        print(f"e5-small listo en {time.perf_counter() - t:.1f} s (prefijo \"query: \", 384 dimensiones).")
        if not args.sin_busqueda:
            from busqueda import Buscador
            t = time.perf_counter()
            demo.buscador = Buscador(args.base, ef=args.ef_search)
            print(f"Índice listo en {time.perf_counter() - t:.1f} s: {demo.buscador.descripcion}.")
    print(f"{AMARILLO}{'Reproduciendo ' + args.archivo if args.archivo else 'Habla al micrófono'}"
          f" (q o Ctrl+C para terminar). Gris = hipótesis aún sin confirmar.{FIN}\n")

    fuente.iniciar()
    demo.t0 = time.perf_counter()
    audio_total = 0.0
    try:
        while True:
            # juntar al menos `paso` segundos nuevos (y todo lo que haya llegado mientras tanto)
            nuevo = []
            while len(nuevo) * BLOQUE < args.paso - 1e-9:
                try:
                    nuevo.append(fuente.q.get(timeout=0.5))
                except queue.Empty:
                    if fuente.terminado.is_set():
                        break
            while not fuente.q.empty():
                nuevo.append(fuente.q.get_nowait())
            if not nuevo and fuente.terminado.is_set():
                break
            if tecla_salir():
                break
            chunk = np.concatenate(nuevo) if nuevo else np.zeros(0, np.float32)
            tr.agregar(chunk)
            audio_total += len(chunk) / SR

            buffer_s = len(tr.buffer) / SR
            nuevas, pendiente, dt = tr.pasada()
            demo.pasadas.append({"buffer": buffer_s, "dt": dt})
            demo.registrar(tipo="pasada", reloj=round(demo.reloj(), 3), buffer=round(buffer_s, 2),
                           dt=round(dt, 3), confirmadas=len(nuevas), pendientes=len(pendiente))
            for w in nuevas:
                demo.palabra(w)
            # el silencio solo se puede afirmar hasta donde Whisper ya escuchó sin palabras pendientes
            limite = pendiente[0].ini if pendiente else tr.fin_audio
            f = demo.seg.silencio(limite)
            if f:
                demo.emitir(f)
            demo.linea_viva(pendiente)
    except KeyboardInterrupt:
        pass
    finally:
        fuente.detener()

    # fin del flujo: confirmar lo pendiente y cerrar la última frase
    nuevas, _, dt = tr.pasada(forzar=True)
    demo.pasadas.append({"buffer": len(tr.buffer) / SR, "dt": dt})
    for w in nuevas:
        demo.palabra(w)
    f = demo.seg.cerrar(tr.fin_audio)
    if f:
        demo.emitir(f)
    sys.stdout.write("\r\033[K")
    demo.resumen(audio_total)


if __name__ == "__main__":
    main()
