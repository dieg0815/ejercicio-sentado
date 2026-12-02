# Ejercicio sentado: versión web (Streamlit)

## Archivos del repositorio
```
├── app.py                          # interfaz web (cámara del navegador + botones)
├── ejercicio_sentado_local_v5.py   # TU archivo: toda la lógica vive aquí
├── requirements.txt                # librerías de Python
├── packages.txt                    # librerías del sistema que necesita OpenCV/MediaPipe
└── .gitignore
```

## Probar en local
```
pip install -r requirements.txt
streamlit run app.py
```

(Si ya tienes los requerimientos basta con la linea
streamlit run app.py)

Se abre en el navegador (http://localhost:8501).

## Notas
- Cada visitante tiene su propia sesión. El JSON se baja con **Terminar y preparar JSON → Descargar JSON**.
- `MODELO = "lite"` en `app.py` va más fluido en la nube; cámbialo a `"full"` si quieres más precisión.
- La app gratuita se duerme si nadie la usa; al entrar de nuevo tarda un poco en despertar.
