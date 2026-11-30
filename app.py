# Proyecto 2 - Ejercicio sentado - VERSION WEB (Streamlit)
# Estructura de Datos TSI503 - Tercer parcial
#
# Esta app NO repite la logica: importa todo (Sesion, medicion, dibujo, metricas) desde
# ejercicio_sentado_local_v5.py, que debe estar en la MISMA carpeta. Solo cambia:
#   - la camara: la da el navegador de quien entra (streamlit-webrtc), no cv2.VideoCapture
#   - las teclas: ahora son botones
#   - el JSON: se descarga con un boton (en el servidor los archivos se borran al reiniciar)
#
# Probar en tu PC:   streamlit run app.py

import json
import threading
import time
import urllib.request
import base64
import traceback

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode

import ejercicio_sentado_local_v5 as ej
from suavizado import SuavizadorCuerpo

# "lite" = rapido pero tiembla mucho; "full" = mas estable (recomendado); "heavy" = el mas preciso y lento.
MODELO = "full"
if MODELO != "full":
    ej.URL_MODELO = ej.URL_MODELO.replace("pose_landmarker_full", f"pose_landmarker_{MODELO}")
    ej.ARCHIVO_MODELO = ej.ARCHIVO_MODELO.replace("pose_landmarker_full", f"pose_landmarker_{MODELO}")


# Teclas: Streamlit reserva C (borrar cache) y R (recargar), asi que en la web
# calibrar es K y descanso es D. Los textos del video se ajustan solos a estas teclas.
TECLA_CALIBRAR, TECLA_DESCANSO = "K", "D"
_REEMPLAZOS = [("Pulse C", f"Pulse {TECLA_CALIBRAR}"), ("(C)", f"({TECLA_CALIBRAR})"),
            ("Pulse R", f"Pulse {TECLA_DESCANSO}"), ("(R)", f"({TECLA_DESCANSO})")]


def _cambiar_teclas(texto):
    for viejo, nuevo in _REEMPLAZOS:
        texto = texto.replace(viejo, nuevo)
    return texto


_sin_tildes_original, _texto_centrado_original = ej.sin_tildes, ej.texto_centrado
ej.sin_tildes = lambda texto: _sin_tildes_original(_cambiar_teclas(texto))
ej.texto_centrado = lambda img, texto, *args, **kw: _texto_centrado_original(img, _cambiar_teclas(texto), *args, **kw)


# ===============================================================
# Estado de cada visitante: su Sesion, su detector y un candado
# (el video corre en otro hilo, los botones en el hilo de Streamlit)
# ===============================================================
class EstadoApp:
    def __init__(self):
        self.lock = threading.Lock()
        self.sesion = ej.Sesion(list(ej.EJERCICIOS)[0], "ambos")
        self.detector = None
        self.suavizador = SuavizadorCuerpo()   # quita temblores, saltos y perdidas cortas
        self.ultimo_ts = 0
        self.fps = 0.0                         # fotogramas por segundo que procesa el servidor
        self._t_fps = None
        self.mostrar_fps = False
        self.mensaje = ""

    def procesar(self, bgr):
        # Lo mismo que hacia el while de main() en la version local, para UN fotograma.
        with self.lock:
            if self.detector is None:
                self.detector = ej.crear_detector()
            sesion = self.sesion
            bgr = cv2.resize(bgr, (ej.ANCHO_VIDEO, ej.ALTO_VIDEO))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            sesion.revisar_descanso()
            self.ultimo_ts = max(int(time.perf_counter() * 1000), self.ultimo_ts + 1)
            cuerpo = ej.detectar_cuerpo(self.detector, rgb, self.ultimo_ts)
            cuerpo = self.suavizador.aplicar(cuerpo, time.perf_counter(), ej.ANCHO_VIDEO)
            self.mensaje = ej.analizar_cuerpo(cuerpo, sesion, ej.ANCHO_VIDEO, ej.ALTO_VIDEO)

            video = cv2.flip(bgr, 1)                              # vista de espejo
            if cuerpo is not None:
                ej.dibujar_cuerpo(video, cuerpo, sesion)
            if sesion.descansando():
                ej.dibujar_descanso(video, sesion)
            ej.dibujar_mensaje(video, self.mensaje, bool(sesion.correccion) and not sesion.descansando())

            ahora = time.perf_counter()                           # FPS reales (promedio movil)
            if self._t_fps is not None:
                self.fps = 0.9 * self.fps + 0.1 / max(ahora - self._t_fps, 1e-3)
            self._t_fps = ahora
            if self.mostrar_fps:                                  # solo con la tecla secreta F
                cv2.putText(video, f"{self.fps:.0f} FPS", (video.shape[1] - 110, video.shape[0] - 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if self.fps >= 12 else (0, 0, 255), 2)
            return np.hstack([video, ej.dibujar_panel_cv(sesion)])


if "estado" not in st.session_state:
    st.session_state.estado = EstadoApp()
estado = st.session_state.estado


def imagen_error(bgr, texto):
    # Si algo falla en el servidor, se muestra en el propio video en vez de fallar en silencio.
    img = cv2.resize(bgr, (ej.ANCHO_VIDEO, ej.ALTO_VIDEO)) // 3
    cv2.putText(img, "ERROR EN EL SERVIDOR", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
    for i, linea in enumerate(ej.ajustar_texto(ej.sin_tildes(texto), ej.ANCHO_VIDEO - 40, 0.6, 1)[:12]):
        cv2.putText(img, linea, (20, 100 + i * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return img


def procesar_frame(frame: av.VideoFrame) -> av.VideoFrame:
    bgr = frame.to_ndarray(format="bgr24")
    try:
        salida = estado.procesar(bgr)
        estado.error = None
    except Exception as e:
        if getattr(estado, "error", None) is None:          # se imprime una vez en los logs
            traceback.print_exc()
        estado.error = f"{type(e).__name__}: {e}"
        salida = imagen_error(bgr, estado.error)
    return av.VideoFrame.from_ndarray(salida, format="bgr24")


# ===============================================================
# Conexion WebRTC. STUN de Google por defecto; si en Settings > Secrets
# pones TWILIO_ACCOUNT_SID y TWILIO_AUTH_TOKEN, usa TURN de Twilio
# (necesario cuando el video no conecta desde algunas redes).
# ===============================================================
@st.cache_data(ttl=3600, show_spinner=False)
def servidores_ice():
    try:
        sid = st.secrets["TWILIO_ACCOUNT_SID"]
        token = st.secrets["TWILIO_AUTH_TOKEN"]
    except Exception:
        return [{"urls": ["stun:stun.l.google.com:19302"]}]
    try:
        peticion = urllib.request.Request(
            f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Tokens.json", data=b"", method="POST",
            headers={"Authorization": "Basic " + base64.b64encode(f"{sid}:{token}".encode()).decode()})
        with urllib.request.urlopen(peticion, timeout=10) as r:
            return json.load(r)["ice_servers"]
    except Exception:
        return [{"urls": ["stun:stun.l.google.com:19302"]}]


# ===============================================================
# Interfaz
# ===============================================================
st.set_page_config(page_title="Ejercicio sentado", page_icon="💪", layout="wide")
st.title("Ejercicio sentado")
st.caption("Siéntese frente a la cámara y muestre de la cintura para arriba. "
        "Pulse START, permita la cámara y luego Calibrar con los brazos en reposo."
        "(Si el modelo tiembla o falla calibre otra vez.)")

col_video, col_controles = st.columns([3, 1])

with col_video:
    webrtc_streamer(
        key="ejercicio",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": servidores_ice()},
        media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
        video_frame_callback=procesar_frame,
        async_processing=True,
        video_html_attrs={"style": {"width": "100%"}, "controls": False, "autoPlay": True},
    )

    if getattr(estado, "error", None):
        st.error("Error al procesar el video: " + estado.error)

with col_controles:
    sesion = estado.sesion
    st.subheader("Controles")

    st.caption("Atajos de teclado: haga clic en un espacio vacío de la página para que funcionen.")

    if st.button("Calibrar", use_container_width=True, type="primary", shortcut=TECLA_CALIBRAR):
        with estado.lock:
            sesion.iniciar_calibracion()
    if st.button("Sumar repetición", use_container_width=True, shortcut="M"):
        with estado.lock:
            sesion.sumar_manual()
    texto_r = "Omitir descanso" if sesion.descansando() else f"Descanso {ej.DESCANSO_S // 60} min"
    if st.button(texto_r, use_container_width=True, shortcut=TECLA_DESCANSO):
        with estado.lock:
            sesion.alternar_descanso()
        st.rerun()                                       # para que cambie el texto del boton

    # Igual que en la version local: cada pulsacion pasa al siguiente ejercicio / modo de brazos
    if st.button(f"Ejercicio: {sesion.ejercicio}", use_container_width=True, shortcut="E"):
        nombres = list(ej.EJERCICIOS)
        with estado.lock:
            sesion.cambiar_config(ejercicio=nombres[(nombres.index(sesion.ejercicio) + 1) % len(nombres)])
        st.rerun()
    if st.button(f"Brazos: {sesion.modo}", use_container_width=True, shortcut="B"):
        with estado.lock:
            sesion.cambiar_config(modo=ej.MODOS_BRAZO[(ej.MODOS_BRAZO.index(sesion.modo) + 1) % len(ej.MODOS_BRAZO)])
        st.rerun()

    st.divider()
    st.subheader("Resultados")
    if st.button("Terminar y preparar JSON", use_container_width=True, shortcut="Q"):
        st.session_state.preparado = True

    if st.session_state.get("preparado"):
        with estado.lock:
            hay_datos = bool(sesion.repeticiones or sesion.rechazadas)
            if hay_datos:
                df, documento = ej.construir_documento(sesion)
        if hay_datos:
            nombre = f"sesion_{documento['sesion']['fecha']}_{documento['sesion']['hora_inicio'].replace(':', '-')}.json"
            st.download_button("Descargar JSON", json.dumps(documento, ensure_ascii=False, indent=2),
                            file_name=nombre, mime="application/json", use_container_width=True)
            r = documento["resumen"]
            st.metric("Repeticiones válidas", r["repeticiones_validas"])
            st.metric("Intentos rechazados", r["intentos_rechazados"])
        else:
            st.info("Todavía no hay repeticiones: no hay nada que guardar.")

    # Boton secreto: invisible en la pagina, solo responde a la tecla F (muestra/oculta los FPS)
    st.markdown("<style>.st-key-fps_secreto{position:absolute;width:1px;height:1px;overflow:hidden;"
                "opacity:0;pointer-events:none;}</style>", unsafe_allow_html=True)
    if st.button("FPS", key="fps_secreto", shortcut="F"):
        estado.mostrar_fps = not estado.mostrar_fps

    if st.button("Nueva sesión", use_container_width=True):
        with estado.lock:
            estado.sesion = ej.Sesion(list(ej.EJERCICIOS)[0], "ambos")
        st.session_state.preparado = False
        st.rerun()

if st.session_state.get("preparado") and estado.sesion.repeticiones + estado.sesion.rechazadas:
    with st.expander("Ver tabla de intentos"):
        with estado.lock:
            st.dataframe(ej.construir_tabla(estado.sesion), use_container_width=True)
