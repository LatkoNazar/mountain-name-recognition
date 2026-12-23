"""Local text explorer with character offsets."""

import streamlit as st
from html import escape
import json
from inference import recognize

st.set_page_config(page_title="Mountain name recognition")
st.caption("NAMED ENTITY RECOGNITION    /    ENGLISH    /    CRF")
st.title("Find mountain names")
st.write(
    "Try an English sentence. Include cities or rivers to see where the model draws the boundary."
)
text = st.text_area(
    "Input text", "We climbed Mount Everest and Mont Blanc.", max_chars=6000
)
entities = recognize(text)
parts = []
last = 0
for ent in entities:
    parts.extend(
        [
            escape(text[last : ent["start"]]),
            '<mark style="background:#ffbe78;color:#13202d;padding:2px 4px;border-radius:3px">'
            + escape(ent["text"])
            + "</mark>",
        ]
    )
    last = ent["end"]
parts.append(escape(text[last:]))
st.markdown(
    '<div style="white-space:pre-wrap;line-height:2;font-size:1.3em">'
    + "".join(parts)
    + "</div>",
    unsafe_allow_html=True,
)
if entities:
    st.caption("Python character offsets · start included, end excluded")
    st.dataframe(entities, hide_index=True)
    st.download_button(
        "Download spans",
        json.dumps(entities, ensure_ascii=False),
        "entities.json",
        "application/json",
    )
else:
    st.info("No mountain names detected.")
st.caption(
    "Trained on generated and annotated sentences. A missed name is possible, especially outside familiar patterns."
)
