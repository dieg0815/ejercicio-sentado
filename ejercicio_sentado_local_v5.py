# Proyecto 2 - Ejercicio sentado (PoseLandmarker) - VERSION LOCAL v5
# Estructura de Datos TSI503 - Tercer parcial
#
# Camara + ventana de OpenCV (sin Gradio). Sigue AMBOS brazos a la vez.
# Basta mostrar de la cintura para arriba (hombros y codos; en flexion de codo (curl), tambien munecas).
#
# Teclas (tambien aparecen en pantalla):
#   c = calibrar        m = sumar repeticion manual      r = descanso de 2 min / omitirlo
#   e = cambiar ejercicio                                b = brazos: ambos / izquierdo / derecho
#   h = mostrar/ocultar ayuda                            q = terminar y guardar el JSON
#
# Para ejecutar:  python ejercicio_sentado_local_v5.py

import os, json, time, math, urllib.request
import unicodedata
from collections import deque                # estructura 1: ventana deslizante (una por brazo)
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

# ===============================================================
# 1) CONSTANTES (todos los umbrales viven aqui)
# ===============================================================
URL_MODELO = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task")

# Todas las rutas parten de la carpeta del script (no de donde se ejecute la terminal)
CARPETA_PROYECTO = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_MODELO = os.path.join(CARPETA_PROYECTO, "modelos", "pose_landmarker_full.task")
CARPETA_SESIONES = os.path.join(CARPETA_PROYECTO, "sesiones")   # sesiones/AAAA-MM-DD/sesion_HH-MM-SS.json

CONF_DETECCION = 0.5
CONF_PRESENCIA = 0.5
CONF_SEGUIMIENTO = 0.5

# Indices de PoseLandmarker (33 puntos) para cada lado del cuerpo de la persona
LADOS = {
    "izquierdo": {"cadera": 23, "hombro": 11, "codo": 13, "muneca": 15},
    "derecho":   {"cadera": 24, "hombro": 12, "codo": 14, "muneca": 16},
}
MODOS_BRAZO = ["ambos", "izquierdo", "derecho"]    # tambien sirve como accesibilidad

# Estructura 2: diccionario ejercicio -> datos (acceso directo por nombre)
EJERCICIOS = {
    "Elevación lateral": {
        "medida": "vertical",                      # angulo del brazo (hombro->codo) con la vertical
        "puntos": ("hombro", "codo"),              # solo se necesita hasta el codo
        "objetivo": 90,                            # brazo horizontal
        "articulacion": "hombro",
        "vista": "De frente, de la cintura para arriba",
        "reposo_figura": 0,                        # angulo del dibujo cuando no hay dato
        "codo_recto": True,                        # el codo debe ir estirado (si se ve la muneca)
    },
    "Curl de biceps": {
        "medida": "tres_puntos",                   # angulo hombro-codo-muneca
        "puntos": ("hombro", "codo", "muneca"),
        "objetivo": 45,
        "articulacion": "codo",
        "vista": "De frente, de la cintura para arriba",
        "reposo_figura": 180,
        "codo_recto": False,
    },
}

# --- Deteccion y encuadre ---
VISIBILIDAD_MIN = 0.5        # un punto con menos visibilidad se considera "no visto"
VISIBILIDAD_DIBUJO = 0.3     # para dibujar el esqueleto de fondo
MARGEN_BORDE = 0.02          # un punto a menos del 2 % del borde se considera cortado
ANCHO_HOMBROS_MIN = 0.12     # ancho de hombros / ancho de imagen: menos = muy lejos
ANCHO_HOMBROS_MAX = 0.70     # mas = muy cerca
FRAMES_SUAVIZADO = 5         # tamano de cada deque que promedia el angulo
FRAMES_CALIBRACION = 20      # fotogramas que se promedian para medir el reposo

# --- Conteo de repeticiones ---
UMBRAL_ARRIBA = 0.90         # progreso (0 a 1) que AMBOS brazos deben alcanzar
UMBRAL_ABAJO = 0.20          # progreso para considerar que volvio a reposo
PROGRESO_MIN_AVISO = 0.30    # desde aqui se revisan las correcciones
PROGRESO_MAX = 1.30          # si se pasa mucho del objetivo, se avisa
DIFERENCIA_BRAZOS_MAX = 0.30 # diferencia maxima de progreso entre los dos brazos
CODO_RECTO_MIN = 150         # angulo minimo hombro-codo-muneca para "codo estirado"
TRONCO_MAX_GRADOS = 20       # inclinacion maxima del tronco (solo si se ve la cadera)
HOMBROS_MAX_GRADOS = 15      # inclinacion maxima de la linea de hombros

# --- Reglas para ACEPTAR una repeticion (una repeticion con fallos NO se cuenta) ---
SUBIDA_MIN_S = 0.8           # segundos minimos para subir
PAUSA_ARRIBA_S = 0.7         # segundos minimos arriba (cuenta desde que ambos brazos llegan al 90 % de la marca)
BAJADA_MIN_S = 0.8           # segundos minimos para bajar
FALLO_MIN_S = 0.5            # un fallo (codos, asimetria...) que dure mas de esto invalida la repeticion
INTENTO_MAX_S = 20           # un intento que dura mas se descarta
FALLOS_REP = ("espalda", "hombros", "codos", "asimetria", "exceso")

# Diccionario motivo -> texto para la persona
MOTIVOS = {
    "subida_rapida": "Subió muy rápido: suba con calma (unos 2 segundos)",
    "sin_pausa": "No hizo pausa arriba: mantenga un instante",
    "bajada_rapida": "Bajó muy rápido: baje con calma",
    "espalda": "Espalda inclinada",
    "hombros": "Hombros desnivelados",
    "codos": "Codos doblados",
    "asimetria": "Brazos a distinta altura",
    "exceso": "Subió más de la cuenta",
}

# --- Series y descanso ---
REPETICIONES_META = 10       # repeticiones por serie
DESCANSO_S = 120             # 2 minutos

# Esqueleto de fondo (pares de puntos). Los brazos del ejercicio se resaltan aparte.
CONEXIONES_CUERPO = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
                    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28)]

# Tamano de la ventana (mas grande = textos mas legibles)
ANCHO_VIDEO, ALTO_VIDEO = 800, 600
K = ALTO_VIDEO / 480.0                   # factor de escala del panel
ANCHO_PANEL = int(320 * K)

COLUMNAS = ["serie", "repeticion", "ejercicio", "brazos", "valida", "motivo", "t_seg",
            "angulo_pico", "angulo_pico_izq", "angulo_pico_der", "asimetria_max",
            "inclinacion_tronco_max", "duracion_s", "subida_s", "pausa_s", "bajada_s", "manual"]


# ===============================================================
# 2) GEOMETRIA
# ===============================================================
def calcular_angulo(a, b, c):
    # Angulo en grados en el punto b, formado por a-b-c (usa solo x e y, en pixeles).
    a, b, c = np.array(a[:2], float), np.array(b[:2], float), np.array(c[:2], float)
    ba, bc = a - b, c - b
    coseno = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(coseno, -1.0, 1.0))))


def calcular_angulo_vertical(hombro, codo):
    # Angulo entre el brazo (hombro->codo) y la vertical hacia abajo:
    # 0 = brazo colgando, 90 = horizontal. No necesita la cadera.
    v = np.array(codo[:2], float) - np.array(hombro[:2], float)
    coseno = v[1] / (np.linalg.norm(v) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(coseno, -1.0, 1.0))))


def angulo_del_ejercicio(cuerpo, lado, ejercicio):
    datos = EJERCICIOS[ejercicio]
    puntos = [cuerpo[LADOS[lado][n]] for n in datos["puntos"]]
    if datos["medida"] == "vertical":
        return calcular_angulo_vertical(*puntos)
    return calcular_angulo(*puntos)


def calcular_inclinacion_tronco(cuerpo, lado):
    # Cuanto se aleja de la vertical la linea cadera-hombro. None si no se ve la cadera.
    cadera = cuerpo[LADOS[lado]["cadera"]]
    hombro = cuerpo[LADOS[lado]["hombro"]]
    if cadera[2] < VISIBILIDAD_MIN or hombro[2] < VISIBILIDAD_MIN:
        return None
    dx = hombro[0] - cadera[0]
    dy = cadera[1] - hombro[1]          # positivo cuando el hombro esta arriba de la cadera
    return float(np.degrees(np.arctan2(abs(dx), max(dy, 1e-6))))


def calcular_inclinacion_hombros(cuerpo):
    # Inclinacion de la linea que une los dos hombros respecto a la horizontal.
    hi, hd = cuerpo[LADOS["izquierdo"]["hombro"]], cuerpo[LADOS["derecho"]["hombro"]]
    if hi[2] < VISIBILIDAD_MIN or hd[2] < VISIBILIDAD_MIN:
        return None
    return float(np.degrees(np.arctan2(abs(hi[1] - hd[1]), max(abs(hi[0] - hd[0]), 1e-6))))


# ===============================================================
# 3) DETECTOR (puente con MediaPipe)
# ===============================================================
def crear_detector():
    if not os.path.exists(ARCHIVO_MODELO):
        print("Descargando el modelo (solo la primera vez)...")
        os.makedirs(os.path.dirname(ARCHIVO_MODELO), exist_ok=True)
        urllib.request.urlretrieve(URL_MODELO, ARCHIVO_MODELO)
    opciones = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=ARCHIVO_MODELO),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,   # sigue a la persona entre fotogramas
        num_poses=1,
        min_pose_detection_confidence=CONF_DETECCION,
        min_pose_presence_confidence=CONF_PRESENCIA,
        min_tracking_confidence=CONF_SEGUIMIENTO,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(opciones)


def detectar_cuerpo(detector, frame_rgb, t_ms):
    # Devuelve los 33 puntos como (x_px, y_px, visibilidad), ya reflejados en x
    # para coincidir con la imagen en espejo que se muestra. None si no hay persona.
    alto, ancho = frame_rgb.shape[:2]
    imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
    resultado = detector.detect_for_video(imagen, int(t_ms))
    if not resultado.pose_landmarks:
        return None
    return [(ancho - m.x * ancho, m.y * alto, m.visibility) for m in resultado.pose_landmarks[0]]


# ===============================================================
# 4) ENCUADRE Y MEDICION
# ===============================================================
def revisar_encuadre(cuerpo, sesion, ancho, alto):
    # Devuelve None si todo se ve bien, o (clave, mensaje largo, mensaje corto).
    hi = cuerpo[LADOS["izquierdo"]["hombro"]]
    hd = cuerpo[LADOS["derecho"]["hombro"]]
    if hi[2] >= VISIBILIDAD_MIN and hd[2] >= VISIBILIDAD_MIN:
        fraccion = abs(hi[0] - hd[0]) / ancho
        if fraccion > ANCHO_HOMBROS_MAX:
            return ("encuadre", "Está muy cerca: aléjese un poco de la cámara", "Aleje la camara")
        if fraccion < ANCHO_HOMBROS_MIN:
            return ("encuadre", "Está muy lejos: acérquese un poco a la cámara", "Acerquese")

    # Solo se exigen los puntos que el ejercicio realmente usa (hombro y codo en elevacion lateral)
    for lado in sesion.lados_activos():
        for nombre in EJERCICIOS[sesion.ejercicio]["puntos"]:
            x, y, vis = cuerpo[LADOS[lado][nombre]]
            dentro = (MARGEN_BORDE * ancho <= x <= (1 - MARGEN_BORDE) * ancho and
                      MARGEN_BORDE * alto <= y <= (1 - MARGEN_BORDE) * alto)
            if vis < VISIBILIDAD_MIN or not dentro:
                return ("encuadre", "No veo bien los brazos: muestre hombros y codos dentro de la imagen",
                        "Muestre los brazos")
    return None


def medir(cuerpo, sesion):
    # Angulo de cada brazo activo + datos opcionales (codo, tronco, hombros).
    brazos = {}
    for lado in sesion.lados_activos():
        p = LADOS[lado]
        muneca_visible = cuerpo[p["muneca"]][2] >= VISIBILIDAD_MIN
        brazos[lado] = {
            "angulo": angulo_del_ejercicio(cuerpo, lado, sesion.ejercicio),
            # el codo solo se revisa si la muneca se ve; si no, se omite en silencio
            "codo": (calcular_angulo(cuerpo[p["hombro"]], cuerpo[p["codo"]], cuerpo[p["muneca"]])
                    if muneca_visible else None),
        }
    inclinaciones = [calcular_inclinacion_tronco(cuerpo, lado) for lado in LADOS]
    inclinaciones = [v for v in inclinaciones if v is not None]
    return {"brazos": brazos,
            "inclinacion": float(np.mean(inclinaciones)) if inclinaciones else None,
            "hombros": calcular_inclinacion_hombros(cuerpo)}


# ===============================================================
# 5) SESION: calibracion, correcciones, conteo estricto, series y descanso
# ===============================================================
def formato_tiempo(segundos):
    s = int(math.ceil(segundos))
    return f"{s // 60}:{s % 60:02d}"


class Sesion:
    # Estructuras: deque (una por brazo), diccionarios (reposo, picos, avisos, MOTIVOS, EJERCICIOS)
    # y listas (repeticiones, rechazadas, descansos) que se convierten en el DataFrame.
    def __init__(self, ejercicio="Elevación lateral", modo="ambos"):
        self.ejercicio = ejercicio
        self.modo = modo
        self.t_sesion = time.time()
        # Estos datos viven toda la sesion: NO se borran al cambiar de ejercicio
        self.repeticiones = []           # repeticiones validas y manuales
        self.rechazadas = []             # intentos que no cumplieron las reglas
        self.descansos = []
        self.calibraciones = []
        self.avisos = {}                 # clave -> cuantas veces se dio ese aviso
        self.serie = 1
        self.reps_serie = 0              # repeticiones validas de la serie actual
        self.descanso_inicio = None
        self.descanso_fin = None
        self._reiniciar_medicion()

    def _reiniciar_medicion(self):
        # Lo que depende de la calibracion actual (se pierde al cambiar de ejercicio o brazos)
        self.ventanas = {lado: deque(maxlen=FRAMES_SUAVIZADO) for lado in LADOS}   # estructura 1
        self.muestras = {lado: [] for lado in LADOS}
        self.reposo = {}                 # lado -> angulo de reposo de ESTA persona
        self.ultimo = {}                 # lado -> ultimo angulo suavizado
        self.correccion = ""             # mensaje largo vigente
        self.correccion_corta = ""       # version corta para la etiqueta
        self._clave_aviso = ""
        self.calibrando = False
        self.estado = "abajo"
        self._t_prev = None
        self._reiniciar_intento()

    def _reiniciar_intento(self):
        self.t_inicio_rep = None
        self.t_tope = None               # cuando ambos brazos llegaron arriba
        self.t_baja = None               # cuando empezo a bajar
        self.picos = {}                  # lado -> mejor angulo alcanzado en este intento
        self.asimetria_max = 0.0
        self.tronco_max = None
        self.fallos_seg = {}             # clave -> segundos acumulados con ese fallo

    def cambiar_config(self, ejercicio=None, modo=None):
        # Cambiar de ejercicio guarda lo hecho y empieza una serie nueva (si habia repeticiones).
        if ejercicio is not None and ejercicio != self.ejercicio:
            if self.reps_serie > 0:
                self.serie += 1
            self.reps_serie = 0
            self.ejercicio = ejercicio
        if modo is not None:
            self.modo = modo
        self._reiniciar_medicion()

    def lados_activos(self):
        return list(LADOS) if self.modo == "ambos" else [self.modo]

    def iniciar_calibracion(self):
        self._reiniciar_medicion()
        self.calibrando = True

    def calibrada(self):
        return all(lado in self.reposo for lado in self.lados_activos())

    # ---------- descanso entre series ----------
    def descansando(self):
        return self.descanso_fin is not None

    def segundos_descanso(self):
        return max(0.0, self.descanso_fin - time.time())

    def alternar_descanso(self):
        # Tecla R: si no hay descanso lo inicia; si ya hay uno, lo omite (contador a 0).
        if self.descansando():
            self.terminar_descanso(omitido=True)
        else:
            self.descanso_inicio = time.time()
            self.descanso_fin = self.descanso_inicio + DESCANSO_S
            self._reiniciar_intento()
            self.estado = "abajo"

    def terminar_descanso(self, omitido):
        self.descansos.append({"despues_de_serie": self.serie,
                            "duracion_s": round(time.time() - self.descanso_inicio, 1),
                            "omitido": int(omitido)})
        self.descanso_fin = None
        self.serie += 1                  # empieza la siguiente serie con el contador en 0
        self.reps_serie = 0
        self._reiniciar_intento()
        self.estado = "abajo"
        self._t_prev = None

    def revisar_descanso(self):
        # Se llama en cada fotograma. Devuelve True cuando el descanso acaba de terminar solo.
        if self.descansando() and self.segundos_descanso() <= 0:
            self.terminar_descanso(omitido=False)
            return True
        return False

    # ---------- registro ----------
    def rechazadas_serie(self):
        return sum(1 for r in self.rechazadas
                if r["serie"] == self.serie and r["ejercicio"] == self.ejercicio)

    def sumar_manual(self):
        # Segunda forma de control: sumar una repeticion con una tecla
        if self.reps_serie >= REPETICIONES_META or self.descansando():
            return
        self.reps_serie += 1
        fila = {c: None for c in COLUMNAS}
        fila.update(serie=self.serie, repeticion=self.reps_serie, ejercicio=self.ejercicio,
                    brazos=self.modo, valida=1, t_seg=round(time.time() - self.t_sesion, 2), manual=1)
        self.repeticiones.append(fila)

    def marcar_aviso(self, clave, largo, corto):
        # Cuenta un aviso solo cuando CAMBIA (no una vez por fotograma).
        if clave != self._clave_aviso and clave:
            self.avisos[clave] = self.avisos.get(clave, 0) + 1
        self._clave_aviso = clave
        self.correccion, self.correccion_corta = largo, corto

    def _evaluar_correccion(self, prog, brazos, medidas, p_max, asimetria):
        # Devuelve la primera correccion que aplique, en orden de importancia.
        inclinacion, hombros = medidas["inclinacion"], medidas["hombros"]
        if inclinacion is not None and inclinacion > TRONCO_MAX_GRADOS:
            return ("espalda", "Enderece la espalda", "Enderece la espalda")
        if hombros is not None and hombros > HOMBROS_MAX_GRADOS:
            return ("hombros", "Mantenga los hombros a la misma altura", "Hombros a la par")
        if p_max > PROGRESO_MIN_AVISO:
            if EJERCICIOS[self.ejercicio]["codo_recto"]:
                codos = [brazos[l]["codo"] for l in prog if brazos[l]["codo"] is not None]
                if codos and min(codos) < CODO_RECTO_MIN:
                    return ("codos", "Estire los codos", "Estire los codos")
            if len(prog) > 1 and asimetria > DIFERENCIA_BRAZOS_MAX:
                return ("asimetria", "Suba los dos brazos a la misma altura", "Brazos a la par")
        if p_max > PROGRESO_MAX:
            return ("exceso", "Un poco menos: basta con llegar a la marca", "Suba un poco menos")
        return ("", "", "")

    def _seguir_intento(self, prog, medidas, asimetria, clave, dt):
        # Mientras dura el intento se acumulan picos, asimetria, inclinacion y segundos con fallos.
        objetivo = EJERCICIOS[self.ejercicio]["objetivo"]
        for lado in prog:
            previo = self.picos.get(lado)
            if previo is None or abs(self.ultimo[lado] - objetivo) < abs(previo - objetivo):
                self.picos[lado] = self.ultimo[lado]
        self.asimetria_max = max(self.asimetria_max, asimetria)
        if medidas["inclinacion"] is not None:
            self.tronco_max = max(self.tronco_max or 0.0, medidas["inclinacion"])
        if clave in FALLOS_REP:
            self.fallos_seg[clave] = self.fallos_seg.get(clave, 0.0) + dt

    def _cerrar_intento(self, ahora):
        # Se llama cuando el intento termino (ambos brazos de vuelta en reposo): se valida.
        inicio_baja = self.t_baja if self.t_baja is not None else ahora
        subida = self.t_tope - self.t_inicio_rep
        pausa = inicio_baja - self.t_tope
        bajada = ahora - inicio_baja

        motivos = []
        if subida < SUBIDA_MIN_S:
            motivos.append("subida_rapida")
        if pausa < PAUSA_ARRIBA_S:
            motivos.append("sin_pausa")
        if bajada < BAJADA_MIN_S:
            motivos.append("bajada_rapida")
        for clave in FALLOS_REP:
            if self.fallos_seg.get(clave, 0.0) >= FALLO_MIN_S:
                motivos.append(clave)

        valida = not motivos
        fila = {c: None for c in COLUMNAS}
        fila.update(
            serie=self.serie, ejercicio=self.ejercicio, brazos=self.modo,
            valida=int(valida), motivo=None if valida else ";".join(motivos),
            t_seg=round(ahora - self.t_sesion, 2),
            angulo_pico=round(float(np.mean(list(self.picos.values()))), 1),
            angulo_pico_izq=round(self.picos["izquierdo"], 1) if "izquierdo" in self.picos else None,
            angulo_pico_der=round(self.picos["derecho"], 1) if "derecho" in self.picos else None,
            asimetria_max=round(self.asimetria_max, 2),
            inclinacion_tronco_max=None if self.tronco_max is None else round(self.tronco_max, 1),
            duracion_s=round(ahora - self.t_inicio_rep, 2),
            subida_s=round(subida, 2), pausa_s=round(pausa, 2), bajada_s=round(bajada, 2), manual=0)
        self.estado = "abajo"
        self._reiniciar_intento()

        if valida:
            self.reps_serie += 1
            fila["repeticion"] = self.reps_serie
            self.repeticiones.append(fila)
            if self.reps_serie >= REPETICIONES_META:
                return "¡Serie completa! Pulse R para descansar."
            return f"Repetición {self.reps_serie} de {REPETICIONES_META}"

        fila["repeticion"] = len(self.rechazadas) + 1
        self.rechazadas.append(fila)
        extra = f" (y {len(motivos) - 1} más)" if len(motivos) > 1 else ""
        return "Repetición NO contada: " + MOTIVOS[motivos[0]] + extra

    def actualizar(self, medidas):
        brazos = medidas["brazos"]
        objetivo = EJERCICIOS[self.ejercicio]["objetivo"]
        ahora = time.time()
        dt = 0.0 if self._t_prev is None else min(ahora - self._t_prev, 0.2)
        self._t_prev = ahora

        for lado, m in brazos.items():                   # suavizado con la deque de cada brazo
            self.ventanas[lado].append(m["angulo"])
            self.ultimo[lado] = float(np.mean(self.ventanas[lado]))

        # --- calibracion ---
        if self.calibrando:
            for lado in brazos:
                self.muestras[lado].append(self.ultimo[lado])
            if all(len(self.muestras[l]) >= FRAMES_CALIBRACION for l in self.lados_activos()):
                for l in self.lados_activos():
                    self.reposo[l] = float(np.median(self.muestras[l]))
                self.calibrando = False
                self.calibraciones.append({"ejercicio": self.ejercicio, "brazos": self.modo,
                                        "reposo": {k: round(v, 1) for k, v in self.reposo.items()}})
                self.marcar_aviso("", "", "")
                return "Calibración lista. ¡Empecemos!"
            return "Calibrando… quédese quieto con los brazos en reposo."
        if not self.calibrada():
            return "Pulse C para calibrar con los brazos en reposo."
        if self.reps_serie >= REPETICIONES_META:
            return "¡Serie completa! Pulse R para descansar."

        # --- progreso 0 (reposo) -> 1 (objetivo) de cada brazo ---
        prog = {}
        for lado in self.lados_activos():
            rango = objetivo - self.reposo[lado]
            if abs(rango) > 1e-6:
                prog[lado] = float(np.clip((self.ultimo[lado] - self.reposo[lado]) / rango, 0, 1.6))
        if not prog:
            return "Calibración inválida, pulse C otra vez."
        p_min, p_max = min(prog.values()), max(prog.values())
        asimetria = p_max - p_min

        clave, largo, corto = self._evaluar_correccion(prog, brazos, medidas, p_max, asimetria)
        self.marcar_aviso(clave, largo, corto)

        # --- conteo estricto: ambos brazos arriba, con pausa, subiendo y bajando con calma ---
        if self.estado == "abajo":
            if p_max > UMBRAL_ABAJO and self.t_inicio_rep is None:
                self.t_inicio_rep = ahora                         # empezo un intento
            if self.t_inicio_rep is None:
                return "Listo. Mueva los brazos cuando quiera."
            if ahora - self.t_inicio_rep > INTENTO_MAX_S:
                self._reiniciar_intento()
                return "Intento demasiado largo: empiece de nuevo."
            self._seguir_intento(prog, medidas, asimetria, clave, dt)
            if p_min >= UMBRAL_ARRIBA:
                self.estado = "arriba"
                self.t_tope, self.t_baja = ahora, None
                return "¡Llegó! Mantenga un instante arriba."
            if p_max <= UMBRAL_ABAJO:
                duracion = ahora - self.t_inicio_rep
                self._reiniciar_intento()                         # no llego arriba: no cuenta
                if duracion < SUBIDA_MIN_S + BAJADA_MIN_S:
                    return "Muy rápido y sin llegar arriba: muévase con calma."
                return "Casi. Intente subir un poco más, sin prisa."
            return largo or "Siga subiendo, con calma…"

        # estado == "arriba"
        self._seguir_intento(prog, medidas, asimetria, clave, dt)
        if p_min >= UMBRAL_ARRIBA:
            self.t_baja = None                                    # sigue arriba
        elif self.t_baja is None:
            self.t_baja = ahora                                   # empezo a bajar
        if p_max <= UMBRAL_ABAJO:
            return self._cerrar_intento(ahora)
        if self.t_baja is None:
            return largo or ("Mantenga un instante…" if ahora - self.t_tope < PAUSA_ARRIBA_S
                            else "Ahora baje despacio.")
        return largo or "Baje los brazos con calma."


def analizar_cuerpo(cuerpo, sesion, ancho, alto):
    # Un fotograma ya detectado: descanso -> encuadre -> medicion -> sesion.
    if sesion.descansando():
        return f"Descanso: {formato_tiempo(sesion.segundos_descanso())}. Pulse R para omitirlo."
    if cuerpo is None:
        sesion.marcar_aviso("encuadre", "No la veo: siéntese frente a la cámara", "No la veo")
        return sesion.correccion
    problema = revisar_encuadre(cuerpo, sesion, ancho, alto)
    if problema:
        sesion.marcar_aviso(*problema)
        return problema[1]
    return sesion.actualizar(medir(cuerpo, sesion))


# ===============================================================
# 6) METRICAS: UN SOLO DataFrame + UN SOLO JSON con todos los ejercicios
#    (solo numeros, nunca video ni fotos)
# ===============================================================
def construir_tabla(sesion):
    filas = sesion.repeticiones + sesion.rechazadas
    if not filas:
        return pd.DataFrame(columns=COLUMNAS)
    df = pd.DataFrame(filas).reindex(columns=COLUMNAS)
    return df.sort_values("t_seg").reset_index(drop=True)


def construir_resumen(sesion):
    df = construir_tabla(sesion)
    resumen = {
        "repeticiones_validas": int(df["valida"].sum()) if len(df) else 0,
        "intentos_rechazados": int((df["valida"] == 0).sum()) if len(df) else 0,
        "series_realizadas": int(df["serie"].nunique()) if len(df) else 0,
        "por_ejercicio": {},
    }
    for ejercicio, g in df.groupby("ejercicio"):
        validas = g[(g["valida"] == 1) & (g["manual"] == 0)]
        rechazos = g[g["valida"] == 0]["motivo"].dropna().str.split(";").explode().value_counts()
        info = {
            "objetivo_grados": EJERCICIOS[ejercicio]["objetivo"],
            "series": int(g["serie"].nunique()),
            "repeticiones_validas": int(g["valida"].sum()),
            "intentos_rechazados": int((g["valida"] == 0).sum()),
            "tasa_aceptacion": round(float(g["valida"].mean()), 2),
            "motivos_rechazo": {k: int(v) for k, v in rechazos.items()},
        }
        if len(validas) >= 2:
            info["angulo_pico_promedio"] = round(float(validas["angulo_pico"].mean()), 1)
            info["asimetria_promedio"] = round(float(validas["asimetria_max"].mean()), 2)
            info["duracion_rep_promedio_s"] = round(float(validas["duracion_s"].mean()), 2)
            # Pendiente < 0 con objetivo mayor al reposo = pierde rango (posible fatiga)
            info["tendencia_angulo_pico"] = round(float(np.polyfit(
                np.arange(len(validas)), validas["angulo_pico"].astype(float), 1)[0]), 2)
        resumen["por_ejercicio"][ejercicio] = info
    return df, resumen


def _limpiar_intento(fila):
    # Quita los campos repetidos (ya estan en la serie) y los que quedaron vacios.
    repetidos = ("serie", "ejercicio", "brazos")
    limpio = {k: v for k, v in fila.items() if k not in repetidos and v is not None}
    if limpio.get("valida") == 0:                 # los rechazados llevan su propio contador
        limpio = {("rechazo_n" if k == "repeticion" else k): v for k, v in limpio.items()}
    return limpio


def construir_series(df):
    # Agrupa los intentos por serie: cada serie trae sus propios intentos, en orden.
    series = []
    for (serie, ejercicio), g in df.groupby(["serie", "ejercicio"], sort=False):
        intentos = json.loads(g.to_json(orient="records"))
        series.append({
            "serie": int(serie),
            "ejercicio": ejercicio,
            "brazos": sorted(g["brazos"].dropna().unique().tolist()),
            "repeticiones_validas": int(g["valida"].sum()),
            "intentos_rechazados": int((g["valida"] == 0).sum()),
            "intentos": [_limpiar_intento(f) for f in intentos],
        })
    return series


def construir_documento(sesion):
    # Estructura final del JSON, de lo general a lo particular.
    df, resumen = construir_resumen(sesion)
    inicio = datetime.fromtimestamp(sesion.t_sesion)
    documento = {
        "sesion": {
            "fecha": inicio.strftime("%Y-%m-%d"),
            "hora_inicio": inicio.strftime("%H:%M:%S"),
            "hora_fin": datetime.now().strftime("%H:%M:%S"),
            "duracion_total_s": round(time.time() - sesion.t_sesion, 1),
            "configuracion": {
                "meta_repeticiones_por_serie": REPETICIONES_META,
                "descanso_programado_s": DESCANSO_S,
            },
        },
        "resumen": resumen,
        "series": construir_series(df),
        "calibraciones": sesion.calibraciones,
        "descansos": sesion.descansos,
        "avisos": dict(sesion.avisos),
    }
    return df, documento


def guardar_sesion(sesion):
    # Un JSON por sesion dentro de sesiones/AAAA-MM-DD/, asi la carpeta del proyecto queda limpia.
    df, documento = construir_documento(sesion)
    inicio = datetime.fromtimestamp(sesion.t_sesion)
    carpeta_dia = os.path.join(CARPETA_SESIONES, inicio.strftime("%Y-%m-%d"))
    os.makedirs(carpeta_dia, exist_ok=True)
    ruta_json = os.path.join(carpeta_dia, f"sesion_{inicio.strftime('%H-%M-%S')}.json")
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(documento, f, ensure_ascii=False, indent=2)
    return df, documento, ruta_json


# ===============================================================
# 7) DIBUJO: video con esqueleto + ayuda de teclas + panel como el mockup (colores en BGR)
# ===============================================================
FUENTE = cv2.FONT_HERSHEY_SIMPLEX
TEAL, NARANJA, AMBAR, GRIS = (191, 212, 45), (11, 158, 245), (6, 119, 217), (170, 170, 170)
AMARILLO, BLANCO, AZUL, VERDE = (0, 215, 255), (255, 255, 255), (200, 120, 40), (107, 157, 31)


def sonar():
    # Aviso sonoro corto al terminar el descanso (solo Windows; en otros sistemas, campana de terminal)
    try:
        import winsound
        winsound.Beep(880, 350)
    except Exception:
        print("\a", end="", flush=True)


def esc(valor):
    # Convierte una medida pensada para 480 px de alto a la altura real de la ventana
    return int(round(valor * K))


def sin_tildes(texto):
    # cv2.putText no dibuja tildes ni ñ
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()


def texto_centrado(img, texto, y, escala, color, grosor=1):
    (ancho, _), _ = cv2.getTextSize(texto, FUENTE, escala, grosor)
    cv2.putText(img, texto, ((img.shape[1] - ancho) // 2, y), FUENTE, escala, color, grosor, cv2.LINE_AA)


def ajustar_texto(texto, ancho_max, escala, grosor):
    # Parte un texto largo en varias lineas que quepan en ancho_max pixeles.
    lineas, actual = [], ""
    for palabra in texto.split():
        prueba = (actual + " " + palabra).strip()
        if cv2.getTextSize(prueba, FUENTE, escala, grosor)[0][0] <= ancho_max or not actual:
            actual = prueba
        else:
            lineas.append(actual)
            actual = palabra
    if actual:
        lineas.append(actual)
    return lineas


def poner_teclas(video, items, x, y, escala=0.62):
    # Dibuja pares [TECLA] descripcion, uno despues de otro.
    for tecla, texto in items:
        etiqueta = f"[{tecla}]"
        cv2.putText(video, etiqueta, (x, y), FUENTE, escala, AMARILLO, 2, cv2.LINE_AA)
        x += cv2.getTextSize(etiqueta, FUENTE, escala, 2)[0][0] + 6
        texto = sin_tildes(texto)
        cv2.putText(video, texto, (x, y), FUENTE, escala, BLANCO, 1, cv2.LINE_AA)
        x += cv2.getTextSize(texto, FUENTE, escala, 1)[0][0] + 24


def dibujar_ayuda(video, sesion, mostrar):
    # Franja superior semitransparente con las teclas disponibles y su valor actual.
    capa = video.copy()
    cv2.rectangle(capa, (0, 0), (video.shape[1], 108 if mostrar else 36), (0, 0, 0), -1)
    cv2.addWeighted(capa, 0.65, video, 0.35, 0, video)
    if not mostrar:
        poner_teclas(video, [("H", "Mostrar ayuda")], 12, 26)
        return
    descanso = "Omitir descanso" if sesion.descansando() else f"Descanso {DESCANSO_S // 60} min"
    poner_teclas(video, [("C", "Calibrar"), ("M", "Sumar repeticion"), ("R", descanso)], 12, 28)
    poner_teclas(video, [("E", f"Ejercicio: {sesion.ejercicio}"), ("B", f"Brazos: {sesion.modo}")], 12, 60)
    poner_teclas(video, [("H", "Ocultar ayuda"), ("Q", "Salir y guardar")], 12, 92)


def dibujar_mensaje(video, mensaje, hay_correccion):
    # Barra inferior grande, de hasta dos lineas; ambar cuando hay una correccion.
    alto_barra = 90
    y0 = video.shape[0] - alto_barra
    cv2.rectangle(video, (0, y0), (video.shape[1], video.shape[0]), AMBAR if hay_correccion else (0, 0, 0), -1)
    lineas = ajustar_texto(sin_tildes(mensaje), video.shape[1] - 28, 0.95, 2)
    for i, linea in enumerate(lineas[:2]):
        cv2.putText(video, linea, (14, y0 + 36 + i * 40), FUENTE, 0.95, BLANCO, 2, cv2.LINE_AA)


def dibujar_descanso(video, sesion):
    # Cubre el video con la cuenta regresiva grande.
    alto, ancho = video.shape[:2]
    capa = video.copy()
    cv2.rectangle(capa, (0, 0), (ancho, alto), (40, 20, 10), -1)
    cv2.addWeighted(capa, 0.7, video, 0.3, 0, video)
    texto_centrado(video, f"DESCANSO - fin de la serie {sesion.serie}", alto // 2 - 90, 1.2, BLANCO, 3)
    texto_centrado(video, formato_tiempo(sesion.segundos_descanso()), alto // 2 + 50, 4.5, AMARILLO, 9)
    texto_centrado(video, "Pulse R para omitir el descanso", alto // 2 + 120, 0.95, BLANCO, 2)


def dibujar_cuerpo(video, cuerpo, sesion):
    # Esqueleto del cuerpo en gris fino y los brazos del ejercicio resaltados.
    def pt(i):
        return (int(cuerpo[i][0]), int(cuerpo[i][1]))

    def visible(i):
        return cuerpo[i][2] >= VISIBILIDAD_DIBUJO

    for a, b in CONEXIONES_CUERPO:
        if visible(a) and visible(b):
            cv2.line(video, pt(a), pt(b), GRIS, 2, cv2.LINE_AA)
    if visible(0):
        cv2.circle(video, pt(0), 14, GRIS, 2, cv2.LINE_AA)           # cabeza (nariz)

    color = AMBAR if sesion.correccion else TEAL
    nombres = EJERCICIOS[sesion.ejercicio]["puntos"]
    for lado in sesion.lados_activos():
        indices = [LADOS[lado][n] for n in nombres]
        if all(visible(i) for i in indices):
            for a, b in zip(indices[:-1], indices[1:]):
                cv2.line(video, pt(a), pt(b), color, 7, cv2.LINE_AA)
            for i in indices:
                cv2.circle(video, pt(i), 10, NARANJA, -1, cv2.LINE_AA)
        # antebrazo (opcional) mas fino, solo si se ve
        codo, muneca = LADOS[lado]["codo"], LADOS[lado]["muneca"]
        if "muneca" not in nombres and visible(codo) and visible(muneca):
            cv2.line(video, pt(codo), pt(muneca), GRIS, 3, cv2.LINE_AA)


def dibujar_figura_cv(panel, ejercicio, angulos, activos, ox, oy):
    # Munieco sentado con LOS DOS brazos siguiendo los angulos medidos.
    def P(x, y):
        return (int(ox + x * K), int(oy + y * K))

    mueble, g, r = (107, 74, 59), esc(5), esc(7)
    cv2.circle(panel, P(100, 40), esc(16), TEAL, g - 1, cv2.LINE_AA)
    cv2.line(panel, P(100, 56), P(100, 170), TEAL, g, cv2.LINE_AA)
    cv2.line(panel, P(62, 78), P(138, 78), TEAL, g, cv2.LINE_AA)
    cv2.rectangle(panel, P(55, 170), P(145, 180), mueble, -1)
    cv2.line(panel, P(70, 180), P(70, 226), mueble, esc(6))
    cv2.line(panel, P(130, 180), P(130, 226), mueble, esc(6))

    for lado, hx, signo in (("izquierdo", 62, -1), ("derecho", 138, 1)):
        a = angulos.get(lado) if lado in activos else None
        if a is None:
            a = EJERCICIOS[ejercicio]["reposo_figura"]
        a = float(np.clip(a, 0, 180))
        if ejercicio == "Elevación lateral":
            ex = hx + signo * 58 * np.sin(np.radians(a))
            ey = 78 + 58 * np.cos(np.radians(a))
            cv2.line(panel, P(hx, 78), P(ex, ey), TEAL, g, cv2.LINE_AA)
            cv2.circle(panel, P(ex, ey), r, NARANJA, -1, cv2.LINE_AA)
        else:
            f = 180 - a
            fx = hx + signo * 44 * np.sin(np.radians(f))
            fy = 122 + 44 * np.cos(np.radians(f))
            cv2.line(panel, P(hx, 78), P(hx, 122), TEAL, g, cv2.LINE_AA)
            cv2.line(panel, P(hx, 122), P(fx, fy), TEAL, g, cv2.LINE_AA)
            cv2.circle(panel, P(hx, 122), r - 1, NARANJA, -1, cv2.LINE_AA)
            cv2.circle(panel, P(fx, fy), r, NARANJA, -1, cv2.LINE_AA)
        cv2.circle(panel, P(hx, 78), r - 1, NARANJA, -1, cv2.LINE_AA)


def dibujar_panel_cv(sesion):
    panel = np.full((ALTO_VIDEO, ANCHO_PANEL, 3), (32, 18, 11), np.uint8)
    datos = EJERCICIOS[sesion.ejercicio]
    gris = (189, 167, 154)
    activos = sesion.lados_activos()

    texto_centrado(panel, sin_tildes(sesion.ejercicio), esc(36), 0.8 * K, BLANCO, 2)
    texto_centrado(panel, sin_tildes(f"Angulo del {datos['articulacion']}"), esc(62), 0.5 * K, gris)
    valores = [sesion.ultimo[l] for l in activos if l in sesion.ultimo]
    texto_centrado(panel, f"{np.mean(valores):.0f} deg" if valores else "-- deg", esc(118), 1.8 * K, NARANJA, esc(4))
    if len(valores) == 2:
        texto_centrado(panel, f"Izq {sesion.ultimo['izquierdo']:.0f}   Der {sesion.ultimo['derecho']:.0f}",
                       esc(142), 0.55 * K, gris, 1)
    elif len(activos) == 1:
        texto_centrado(panel, sin_tildes(f"Solo brazo {sesion.modo}"), esc(142), 0.55 * K, gris, 1)

    dibujar_figura_cv(panel, sesion.ejercicio, sesion.ultimo, activos, int((ANCHO_PANEL - 200 * K) // 2), esc(152))
    texto_centrado(panel, sin_tildes(datos["vista"]), esc(398), 0.45 * K, gris)

    # Serie y repeticiones (a la derecha, los intentos rechazados de esta serie)
    cv2.putText(panel, f"Serie {sesion.serie} - {sesion.reps_serie} de {REPETICIONES_META}", (esc(15), esc(421)),
                FUENTE, 0.58 * K, (225, 213, 203), 1, cv2.LINE_AA)
    rech = f"Rechazadas: {sesion.rechazadas_serie()}"
    ancho_r = cv2.getTextSize(rech, FUENTE, 0.45 * K, 1)[0][0]
    cv2.putText(panel, rech, (ANCHO_PANEL - esc(15) - ancho_r, esc(421)), FUENTE, 0.45 * K,
                AMBAR if sesion.rechazadas_serie() else gris, 1, cv2.LINE_AA)
    cv2.rectangle(panel, (esc(15), esc(430)), (ANCHO_PANEL - esc(15), esc(438)), (59, 41, 30), -1)
    llenado = int((ANCHO_PANEL - 2 * esc(15)) * min(1.0, sesion.reps_serie / REPETICIONES_META))
    cv2.rectangle(panel, (esc(15), esc(430)), (esc(15) + llenado, esc(438)), TEAL, -1)

    if sesion.descansando():
        etiqueta, fondo = f"Descanso {formato_tiempo(sesion.segundos_descanso())}", AZUL
    elif sesion.calibrando:
        etiqueta, fondo = "Calibrando...", (105, 85, 71)
    elif not sesion.calibrada():
        etiqueta, fondo = "Calibre primero (C)", (105, 85, 71)
    elif sesion.reps_serie >= REPETICIONES_META:
        etiqueta, fondo = "Serie completa (R)", VERDE
    elif sesion.correccion_corta:
        etiqueta, fondo = sesion.correccion_corta, AMBAR
    else:
        etiqueta, fondo = "Postura correcta", VERDE
    cv2.rectangle(panel, (esc(15), esc(446)), (ANCHO_PANEL - esc(15), esc(474)), fondo, -1)
    texto_centrado(panel, sin_tildes(etiqueta), esc(466), 0.58 * K, BLANCO, 1)
    return panel


# ===============================================================
# 8) PROGRAMA PRINCIPAL
# ===============================================================
def main():
    detector = crear_detector()
    nombres_ejercicios = list(EJERCICIOS)
    sesion = Sesion(nombres_ejercicios[0], "ambos")
    mostrar_ayuda = True

    camara = cv2.VideoCapture(0)         # si no abre, pruebe con 1
    if not camara.isOpened():
        print("No se pudo abrir la camara.")
        return
    print("Teclas: c calibrar | m manual | r descanso | e ejercicio | b brazos | h ayuda | q terminar")
    ultimo_ts = 0

    try:
        while True:
            ok, bgr = camara.read()
            if not ok:
                print("No se pudo leer la camara.")
                break
            bgr = cv2.resize(bgr, (ANCHO_VIDEO, ALTO_VIDEO))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            if sesion.revisar_descanso():                         # el descanso acabo solo
                sonar()

            ultimo_ts = max(int(time.perf_counter() * 1000), ultimo_ts + 1)   # marca de tiempo creciente
            cuerpo = detectar_cuerpo(detector, rgb, ultimo_ts)
            mensaje = analizar_cuerpo(cuerpo, sesion, ANCHO_VIDEO, ALTO_VIDEO)

            video = cv2.flip(bgr, 1)                              # vista de espejo
            if cuerpo is not None:
                dibujar_cuerpo(video, cuerpo, sesion)
            if sesion.descansando():
                dibujar_descanso(video, sesion)
            dibujar_mensaje(video, mensaje, bool(sesion.correccion) and not sesion.descansando())
            dibujar_ayuda(video, sesion, mostrar_ayuda)

            cv2.imshow("Ejercicio sentado (q = salir)", np.hstack([video, dibujar_panel_cv(sesion)]))

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("c"):
                sesion.iniciar_calibracion()
            elif tecla == ord("m"):
                sesion.sumar_manual()
            elif tecla == ord("r"):
                sesion.alternar_descanso()                        # inicia o, si ya hay uno, lo omite
            elif tecla == ord("h"):
                mostrar_ayuda = not mostrar_ayuda
            elif tecla == ord("e"):
                siguiente = nombres_ejercicios[(nombres_ejercicios.index(sesion.ejercicio) + 1) % len(nombres_ejercicios)]
                sesion.cambiar_config(ejercicio=siguiente)        # guarda lo hecho y pide recalibrar
            elif tecla == ord("b"):
                nuevo = MODOS_BRAZO[(MODOS_BRAZO.index(sesion.modo) + 1) % len(MODOS_BRAZO)]
                sesion.cambiar_config(modo=nuevo)
            elif tecla == ord("q"):
                break
    finally:
        camara.release()
        cv2.destroyAllWindows()
        if sesion.repeticiones or sesion.rechazadas:              # se guarda aunque algo falle
            df, documento, ruta = guardar_sesion(sesion)
            print(df)
            print(json.dumps(documento["resumen"], ensure_ascii=False, indent=2))
            print("JSON guardado en:", os.path.relpath(ruta, CARPETA_PROYECTO))
        else:
            print("No hubo repeticiones: no se guardo nada.")


if __name__ == "__main__":
    main()
