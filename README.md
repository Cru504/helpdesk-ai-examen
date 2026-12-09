# HelpDesk AI
**Examen práctico de Computación en la Nube · Opción B**  
Carlos David Cruz Romero · Universidad Tecnológica de Honduras · Ing. Asalia Zavala

**Aplicación pública en Streamlit Community Cloud:** [https://appdesk-ai-examen-nqytpwxufblqvgccno25uw.streamlit.app/](https://appdesk-ai-examen-nqytpwxufblqvgccno25uw.streamlit.app/)

## Servicio
El agente pega un ticket bancario en inglés. La app predice su departamento, sugiere una prioridad y ofrece un borrador en inglés para copiar y revisar. Las consultas de seguridad reciben prioridad alta. Si la puntuación máxima es inferior al 65 %, la interfaz solicita revisión humana. Ese umbral es una regla operativa. Las consultas fuera de alcance también pueden obtener puntuaciones altas.

## Modelo y evaluación
Conjunto de datos [BANKING77 de PolyAI](https://huggingface.co/datasets/PolyAI/banking77), distribuido bajo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Se seleccionaron doce intenciones y se agruparon en cuatro departamentos. Se filtraron nulos y duplicados antes de dividir los datos por clase en entrenamiento (80 %) y prueba (20 %). El notebook detalla las etiquetas originales y su correspondencia.

El modelo combina TextVectorization, Embedding, GlobalAveragePooling1D y dos capas densas. El vocabulario está incorporado en modelo.keras. En la ejecución de Work con CPU y diez épocas obtuvo **97,09 % de exactitud** y **0,969 de F1 macro** sobre 344 tickets reservados. El notebook incluye la matriz de confusión, métricas por clase y tres pruebas manuales. Por ejemplo, “Why was I charged twice for a single purchase?” se enrutó a Cargos y comisiones.

## Reproducir o desplegar
1. Abrir notebook_examen.ipynb en Google Colab. En el menú Entorno de ejecución seleccionar un entorno con GPU y ejecutar todas las celdas. Guardar el notebook con sus resultados y descargar el modelo.keras generado. Mantener juntos el notebook y el modelo de la misma ejecución.
2. Para probar la app localmente con Python 3.12, ejecutar `python -m pip install -r requirements.txt` y luego `python -m streamlit run app.py`.
3. En [Streamlit Community Cloud](https://share.streamlit.io/) seleccionar el repositorio público, la rama correspondiente y app.py. Elegir Python 3.12 en la configuración avanzada y desplegar.
4. Verificar la URL pública con un ticket de prueba. Agregar el enlace de la app al inicio de este README y a la descripción del repositorio. Entregar en e-Campus el enlace del repositorio público.
