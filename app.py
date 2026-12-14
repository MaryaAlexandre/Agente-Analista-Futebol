import streamlit as st
from agente import criar_agente

st.set_page_config(page_title="Analista de Futebol", page_icon="⚽")
st.title("⚽ Analista de Futebol")
st.caption(
    "Tire dúvidas sobre as regras do futebol e consulte estatísticas de times e jogadores "
    "da temporada 2023-24 das cinco grandes ligas europeias."
)
with st.expander("O que eu sei responder"):
    st.markdown(
        """
- **Regras do jogo:** "O que é impedimento?"
- **Rankings:** "Quem foi o artilheiro da temporada?", "Top 5 em assistências por 90 minutos na La Liga"
- **Jogadores:** "Me mostra o perfil do Haaland", "Compare Haaland e Mbappé"
- **Times:** "Como foi o Barcelona na temporada?", "Qual time fez mais gols na Serie A?"

**Limites:** só a temporada 2023-24. O dataset não tem defesas nem gols sofridos
(goleiros só têm tempo de jogo e cartões) nem estatísticas defensivas, como desarmes.
"""
    )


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
            resposta = r["messages"][-1].text
        st.markdown(resposta)

    st.session_state.msgs.append({"role": "assistant", "content": resposta})
