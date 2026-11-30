# Ejercicio sentado: versión web (Streamlit)

## Archivos del repositorio
```
├── app.py                          # interfaz web (cámara del navegador + botones)
├── ejercicio_sentado_local_v5.py   # TU archivo: toda la lógica vive aquí
├── requirements.txt                # librerías de Python
├── packages.txt                    # librerías del sistema que necesita OpenCV/MediaPipe
└── .gitignore
```

## Probar en tu PC
```
pip install -r requirements.txt
streamlit run app.py
```
Se abre en el navegador (http://localhost:8501).

## Publicar en Streamlit Community Cloud (gratis)
1. Sube estos archivos a un repositorio **público** de GitHub.
2. Entra a https://share.streamlit.io con tu cuenta de GitHub → **Create app**.
3. Elige el repositorio, la rama `main` y el archivo `app.py`.
4. En **Advanced settings**, elige **Python 3.12** (MediaPipe puede no tener versión para la más nueva).
5. **Deploy**. La primera vez tarda unos minutos en instalar todo.

## Si el video se queda cargando y no conecta
Pasa en algunas redes (universidad, datos móviles). Se arregla con un servidor TURN:
1. Crea una cuenta gratuita en Twilio y copia el *Account SID* y el *Auth Token*.
2. En tu app de Streamlit: **Settings → Secrets** y pega:
   ```
   TWILIO_ACCOUNT_SID = "ACxxxxxxxx"
   TWILIO_AUTH_TOKEN = "xxxxxxxx"
   ```
3. Guarda y reinicia la app. `app.py` lo detecta solo.

## Notas
- Cada visitante tiene su propia sesión. El JSON se baja con **Terminar y preparar JSON → Descargar JSON**.
- `MODELO = "lite"` en `app.py` va más fluido en la nube; cámbialo a `"full"` si quieres más precisión.
- La app gratuita se duerme si nadie la usa; al entrar de nuevo tarda un poco en despertar.
