import streamlit as st
from agente import criar_agente

st.set_page_config(page_title="Analista de Futebol", page_icon="⚽")
st.title("⚽ Analista de Futebol")
st.caption("Regras do jogo, times e desempenho de jogadores")


# carrega uma vez
@st.cache_resource
def carregar():
    return criar_agente()


agente = carregar()

# memória
if "msgs" not in st.session_state:
    st.session_state.msgs = []

# histórico
for m in st.session_state.msgs:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# entrada
pergunta = st.chat_input("Pergunte sobre regras, times ou jogadores")

if pergunta:
    st.session_state.msgs.append({"role": "user", "content": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)

    with st.chat_message("assistant"):
        with st.spinner("Analisando..."):
            entrada = [(m["role"], m["content"]) for m in st.session_state.msgs]
            r = agente.invoke({"messages": entrada})
            resposta = r["messages"][-1].content
        st.markdown(resposta)

    st.session_state.msgs.append({"role": "assistant", "content": resposta})
