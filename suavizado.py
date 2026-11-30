# Suavizado de los 33 puntos del cuerpo ANTES de medir y dibujar.
#
# Resuelve tres problemas del detector:
#   1) Temblor: cada punto pasa por un filtro "One Euro". Cuando el brazo esta quieto
#      filtra fuerte (no tiembla) y cuando se mueve rapido filtra poco (no se atrasa).
#   2) Saltos: si un punto salta de golpe a otro lado de la imagen durante 1-2 fotogramas,
#      se ignora ese salto y se mantiene la posicion anterior.
#   3) Perdidas cortas: si un punto (o la persona entera) deja de verse por menos de
#      RETENER_S segundos, se mantiene su ultima posicion buena en vez de "desaparecer".
#
# Uso:   suavizador = SuavizadorCuerpo()
#        cuerpo = suavizador.aplicar(detectar_cuerpo(...), time.perf_counter(), ancho_imagen)

import math

VISIBILIDAD_MIN = 0.5     # igual que en el programa principal
MIN_CUTOFF = 1.0          # Hz: menor = mas suave en reposo (pero mas lento)
BETA = 0.02               # mayor = sigue mejor los movimientos rapidos
D_CUTOFF = 1.0            # Hz: suavizado de la velocidad
RETENER_S = 0.5           # segundos que se mantiene un punto perdido
SALTO_MAX = 0.25          # salto en un fotograma, como fraccion del ancho de la imagen
SALTOS_CONFIRMAR = 3      # si el "salto" se repite este numero de fotogramas, era real


def _alfa(cutoff, dt):
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class FiltroOneEuro:
    def __init__(self):
        self.x = None
        self.dx = 0.0

    def __call__(self, valor, dt):
        if self.x is None or dt <= 0:
            self.x = valor
            return valor
        dx = (valor - self.x) / dt
        self.dx += _alfa(D_CUTOFF, dt) * (dx - self.dx)
        cutoff = MIN_CUTOFF + BETA * abs(self.dx)
        self.x += _alfa(cutoff, dt) * (valor - self.x)
        return self.x


class SuavizadorCuerpo:
    def __init__(self, n_puntos=33):
        self.n = n_puntos
        self.reiniciar()

    def reiniciar(self):
        self.filtros = [(FiltroOneEuro(), FiltroOneEuro()) for _ in range(self.n)]
        self.previo = [None] * self.n          # ultima salida (x, y, vis) de cada punto
        self.t_bueno = [None] * self.n         # cuando se vio bien por ultima vez
        self.saltos = [0] * self.n
        self.t_prev = None
        self.t_cuerpo = None
        self.ultimo_cuerpo = None

    def aplicar(self, cuerpo, t, ancho):
        dt = 0.0 if self.t_prev is None else t - self.t_prev
        self.t_prev = t

        if cuerpo is None:                     # nadie detectado en este fotograma
            if self.ultimo_cuerpo is not None and t - self.t_cuerpo <= RETENER_S:
                return self.ultimo_cuerpo
            self.reiniciar()
            return None

        salida = []
        for i, (x, y, vis) in enumerate(cuerpo):
            previo = self.previo[i]
            reciente = self.t_bueno[i] is not None and t - self.t_bueno[i] <= RETENER_S

            if vis >= VISIBILIDAD_MIN:
                salto = previo is not None and math.hypot(x - previo[0], y - previo[1]) > SALTO_MAX * ancho
                if salto and reciente and self.saltos[i] < SALTOS_CONFIRMAR:
                    self.saltos[i] += 1                     # posible error: se ignora
                    punto = previo
                else:
                    if salto:                               # el salto se confirmo: empezar de cero
                        self.filtros[i] = (FiltroOneEuro(), FiltroOneEuro())
                    self.saltos[i] = 0
                    fx, fy = self.filtros[i]
                    punto = (fx(x, dt), fy(y, dt), vis)
                    self.t_bueno[i] = t
            elif previo is not None and reciente:
                punto = previo                              # perdida corta: se mantiene
            else:
                punto = (x, y, vis)                         # perdido de verdad
                self.filtros[i] = (FiltroOneEuro(), FiltroOneEuro())

            self.previo[i] = punto
            salida.append(punto)

        self.t_cuerpo, self.ultimo_cuerpo = t, salida
        return salida
