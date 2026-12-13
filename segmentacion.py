"""Segmentación por silencios (Algoritmo alg:proactivo del Capítulo 2, RF5).

Corta un flujo de palabras con tiempos en frases. Una frase se emite cuando:
  - hay un silencio de al menos tau y la frase tiene al menos l_min palabras
    (se emite en el instante fin de la última palabra + tau, cuando el silencio
    alcanza tau); o
  - la frase llega a l_max palabras (se emite al terminar esa palabra).
Un silencio con menos de l_min palabras no cierra nada: esas palabras se unen a
la frase siguiente. Al cerrar el flujo, lo que quede se emite aunque sea corto.

El mismo código sirve para las sesiones generadas (segmentar) y para un flujo en
vivo (Segmentador: palabra() al llegar cada palabra y silencio() con el reloj).
"""

from dataclasses import dataclass, field


@dataclass
class Frase:
    primera: int          # índice de la primera palabra en el flujo
    ultima: int           # índice de la última palabra (incluida)
    emision: float        # instante de emisión, en segundos
    motivo: str           # "silencio", "l_max" o "final"
    pausas_unidas: int    # silencios >= tau dentro de la frase que no la cerraron (< l_min palabras)
    palabras: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return self.ultima - self.primera + 1


class Segmentador:
    def __init__(self, tau: float, l_min: int, l_max: int):
        assert 0 < l_min <= l_max and tau > 0
        self.tau, self.l_min, self.l_max = tau, l_min, l_max
        self.actual: list[str] = []
        self.primera = 0          # índice de la primera palabra de la frase actual
        self.siguiente = 0        # índice de la próxima palabra del flujo
        self.fin_ultima = None    # fin de la última palabra recibida
        self.pausas = 0
        self.pausa_vista = False  # ya se contó el silencio que sigue a la última palabra

    def _emitir(self, emision: float, motivo: str) -> Frase:
        f = Frase(self.primera, self.siguiente - 1, emision, motivo, self.pausas, self.actual)
        self.actual, self.primera, self.pausas = [], self.siguiente, 0
        return f

    def silencio(self, ahora: float) -> Frase | None:
        """Llamar con el reloj (o con el inicio de la palabra que llega). Emite si el
        silencio desde la última palabra ya alcanzó tau y hay al menos l_min palabras."""
        if not self.actual or self.fin_ultima is None or self.pausa_vista:
            return None
        if ahora - self.fin_ultima >= self.tau - 1e-9:
            self.pausa_vista = True
            if len(self.actual) >= self.l_min:
                return self._emitir(self.fin_ultima + self.tau, "silencio")
            self.pausas += 1
        return None

    def palabra(self, texto: str, inicio: float, fin: float) -> list[Frase]:
        """Agrega una palabra. Devuelve las frases que se cierran (cero, una o dos:
        la que cerró el silencio previo y, si se llega a l_max, la actual)."""
        salida = []
        f = self.silencio(inicio)
        if f:
            salida.append(f)
        self.actual.append(texto)
        self.siguiente += 1
        self.fin_ultima, self.pausa_vista = fin, False
        if len(self.actual) == self.l_max:
            salida.append(self._emitir(fin, "l_max"))
        return salida

    def cerrar(self, fin_flujo: float | None = None) -> Frase | None:
        """Fin del flujo: emite lo que quede. Si hubo un silencio final >= tau, se emite
        como un silencio normal; si no, en fin_flujo (o al terminar la última palabra)."""
        if fin_flujo is not None:
            f = self.silencio(fin_flujo)
            if f:
                return f
        if not self.actual:
            return None
        if fin_flujo is not None and fin_flujo - self.fin_ultima >= self.tau - 1e-9:
            return self._emitir(self.fin_ultima + self.tau, "final")
        return self._emitir(fin_flujo if fin_flujo is not None else self.fin_ultima, "final")


def segmentar(palabras: list[str], inicio: list[float], fin: list[float],
              tau: float, l_min: int, l_max: int, fin_flujo: float | None = None) -> list[Frase]:
    """Segmenta una sesión completa. fin_flujo es el final de la sesión (incluye el
    silencio tras la última palabra)."""
    s = Segmentador(tau, l_min, l_max)
    frases = []
    for p, a, b in zip(palabras, inicio, fin):
        frases += s.palabra(p, a, b)
    f = s.cerrar(fin_flujo)
    if f:
        frases.append(f)
    return frases
