"""Mesa de ayuda bancaria con clasificación neuronal de tickets en inglés."""
from pathlib import Path

import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="HelpDesk AI · Mesa bancaria", page_icon="📨")
# El orden corresponde a los índices de salida documentados en el notebook.
ROUTES = [
    ("Cargos y comisiones", "Normal",
     "Thank you for flagging this charge. Could you confirm the date and amount shown on your statement so our billing team can review it?"),
    ("Entrega de tarjetas", "Normal",
     "Thank you for contacting us about your card delivery. Could you confirm when you requested the card so our delivery team can check its status?"),
    ("Seguridad", "Alta",
     "Thank you for reporting this. Please use the bank’s official app or support number to secure your card and report any unfamiliar payments. Please never share your PIN or security codes."),
    ("Transferencias", "Normal",
     "Thank you for contacting us about your transfer. Could you provide its date and transaction reference through the bank’s secure support channel so our transfers team can investigate?"),
]


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(Path(__file__).with_name("modelo.keras"), compile=False)


st.title("HelpDesk AI")
st.write("Mesa de ayuda bancaria · Clasificá un ticket en inglés y prepará una respuesta para el cliente.")
with st.form("ticket"):
    text = st.text_area("Ticket del cliente en inglés", max_chars=3000, height=130,
                        placeholder="My new card has not arrived in the mail yet.")
    submitted = st.form_submit_button("Clasificar ticket", type="primary")

if submitted:
    if not text.strip():
        st.warning("Escribí el ticket antes de clasificarlo.")
    else:
        model = load_model()
        sample = tf.constant([text.strip()])
        ids = model.get_layer("vocabulario")(sample).numpy()[0]
        if not (ids > 1).any():
            st.warning("Revisión manual. El ticket no contiene palabras reconocidas del vocabulario en inglés.")
        else:
            scores = model(sample, training=False).numpy()[0]
            index = int(scores.argmax())
            department, priority, reply = ROUTES[index]
            if scores[index] < 0.65:
                st.warning("Revisión manual antes de derivar el caso. El resultado es orientativo.")
            st.subheader(department)
            left, right = st.columns(2)
            left.metric("Prioridad sugerida", priority)
            right.metric("Puntuación del modelo", f"{scores[index]:.1%}")
            st.subheader("Respuesta sugerida en inglés")
            st.code(reply, language=None, wrap_lines=True)
            st.caption("Revisá el borrador antes de enviarlo. La aplicación no envía mensajes.")

with st.expander("Alcance del servicio"):
    st.write("Cubre cargos y comisiones, entrega de tarjetas, seguridad y transferencias. "
             "El modelo se entrenó en inglés. Las consultas en otros idiomas o fuera de estas "
             "cuatro áreas requieren revisión humana. La prioridad se asigna por departamento.")
