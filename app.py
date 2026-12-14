from pathlib import Path

import streamlit as st

from agente import MODELO_GEMINI, criar_agente, escolher_provedor

RAIZ = Path(__file__).resolve().parent
LINK_REPO = "https://github.com/MaryaAlexandre/Agente-Analista-Futebol"
LINK_DATASET = "https://www.kaggle.com/datasets/mamounkabbaj/2023-2024-big-5-european-soccer-player-statistics"

# cartões da tela inicial: chave, ícone, título, descrição, pergunta enviada ao clicar
CARTOES = [
    ("regras", ":material/gavel:", "Regras do jogo", "Impedimento, pênalti e outras dúvidas", "O que é impedimento?"),
    ("rankings", ":material/leaderboard:", "Rankings", "Artilheiros, assistências e xG da temporada",
     "Quem foram os 5 maiores artilheiros da temporada?"),
    ("jogadores", ":material/person_search:", "Jogadores", "Perfil e comparação entre jogadores",
     "Compare Haaland e Kylian Mbappé."),
    ("times", ":material/groups:", "Times", "Resumo e ranking de times por liga", "Como foi o Barcelona na temporada?"),
]

LOGO = (
    '<svg viewBox="0 0 32 32" width="{t}" height="{t}" fill="none" stroke="#111114" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="16" cy="16" r="13"/>'
    '<path d="M16 11.5l4.3 3.1-1.6 5h-5.4l-1.6-5z" fill="#111114"/>'
    '<path d="M16 11.5V3.2M20.3 14.6l7.6-2.5M18.7 19.6l4.7 6.4M13.3 19.6l-4.7 6.4M11.7 14.6l-7.6-2.5"/></svg>'
)

st.set_page_config(page_title="Analista de Futebol", page_icon="⚽", layout="wide")
st.markdown(f"<style>{(RAIZ / 'assets' / 'estilo.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# carrega uma vez
@st.cache_resource
def carregar():
    return criar_agente()


def descrever_modelo() -> tuple[str, str]:
    try:
        provedor = escolher_provedor()
    except ValueError:
        return "Modelo", "não configurado"
    return ("Gemini", MODELO_GEMINI) if provedor == "gemini" else ("OpenAI", "gpt-4o-mini")


# ---------- estado: várias conversas na sessão ----------
if "conversas" not in st.session_state:
    st.session_state.conversas = []  # [{"id", "titulo", "msgs"}]
    st.session_state.atual = None  # id da conversa aberta; None = tela inicial
    st.session_state.proximo_id = 1


def nova_conversa():
    st.session_state.atual = None


def abrir(conversa_id: int):
    st.session_state.atual = conversa_id


def limpar_sessao():
    st.session_state.conversas = []
    st.session_state.atual = None
    st.session_state.proximo_id = 1


def enviar_sugestao(pergunta: str):
    st.session_state.pendente = pergunta


def conversa_atual():
    return next((c for c in st.session_state.conversas if c["id"] == st.session_state.atual), None)


# ---------- entrada ----------
pergunta = st.chat_input("Pergunte sobre regras, times ou jogadores") or st.session_state.pop("pendente", None)
if pergunta:
    conversa = conversa_atual()
    if conversa is None:
        conversa = {"id": st.session_state.proximo_id, "titulo": pergunta[:30] + ("…" if len(pergunta) > 30 else ""), "msgs": []}
        st.session_state.proximo_id += 1
        st.session_state.conversas.append(conversa)
        st.session_state.atual = conversa["id"]
    conversa["msgs"].append({"role": "user", "content": pergunta})

conversa = conversa_atual()

# ---------- barra lateral ----------
nome_modelo, id_modelo = descrever_modelo()
with st.sidebar:
    st.markdown(
        f'<div class="marca">{LOGO.format(t=28)}<b>Analista de Futebol</b><span class="selo">2023-24</span></div>'
        f'<div class="modelo"><div class="ponto">✦</div><div><small>Modelo</small><span>{nome_modelo}</span><em>{id_modelo}</em></div></div>',
        unsafe_allow_html=True,
    )
    st.button("Início", icon=":material/home:", key="nav_inicio", on_click=nova_conversa,
              type="secondary" if st.session_state.atual is None else "tertiary", use_container_width=True)
    if st.session_state.conversas:
        st.markdown('<div class="rotulo">Conversas desta sessão</div>', unsafe_allow_html=True)
        for c in reversed(st.session_state.conversas):
            st.button(c["titulo"], icon=":material/chat_bubble:", key=f"hist_{c['id']}", on_click=abrir,
                      args=(c["id"],), type="secondary" if c["id"] == st.session_state.atual else "tertiary",
                      use_container_width=True)
    if st.session_state.conversas:
        with st.popover("Limpar conversas", icon=":material/delete_sweep:", use_container_width=True):
            st.markdown("Apagar **todas** as conversas desta sessão?")
            st.button("Sim, limpar tudo", key="confirmar_limpar", on_click=limpar_sessao, type="primary",
                      icon=":material/delete:", use_container_width=True)
    st.markdown('<div class="rotulo">Sobre</div>', unsafe_allow_html=True)
    with st.popover("Limites dos dados", icon=":material/info:", use_container_width=True):
        st.markdown(
            "- Só a temporada **2023-24**, nas cinco grandes ligas europeias.\n"
            "- Sem defesas, gols sofridos nem estatísticas defensivas (desarmes etc.).\n"
            "- Goleiros: só tempo de jogo e cartões.\n"
            "- Jogador transferido aparece em duas linhas, uma por time."
        )
    with st.popover("Projeto e dados", icon=":material/link:", use_container_width=True):
        st.markdown(f"[Código no GitHub]({LINK_REPO})  \n[Dataset no Kaggle]({LINK_DATASET})")

# ---------- tela inicial ----------
if conversa is None:
    st.markdown(
        f'<div class="boas-vindas">{LOGO.format(t=44)}<h1>Bem-vindo ao Analista de Futebol</h1>'
        "<p>Seu assistente para regras do jogo e estatísticas de times e jogadores.</p></div>",
        unsafe_allow_html=True,
    )
    colunas = st.columns(len(CARTOES), gap="medium")
    for coluna, (chave, icone, titulo, descricao, exemplo) in zip(colunas, CARTOES):
        with coluna:
            st.button(f"**{titulo}**\n{descricao}", icon=icone, key=f"card_{chave}", on_click=enviar_sugestao,
                      args=(exemplo,), use_container_width=True)
    st.markdown(
        '<div class="aviso-dados">Dados: <b>temporada 2023-24</b> das 5 grandes ligas · sem estatísticas defensivas</div>',
        unsafe_allow_html=True,
    )

# ---------- conversa ----------
else:
    agente = carregar()
    for m in conversa["msgs"]:
        with st.chat_message(m["role"], avatar=None if m["role"] == "user" else "⚽"):
            st.markdown(m["content"])

    if conversa["msgs"][-1]["role"] == "user":
        with st.chat_message("assistant", avatar="⚽"):
            with st.spinner("Analisando..."):
                try:
                    entrada = [(m["role"], m["content"]) for m in conversa["msgs"]]
                    resposta = agente.invoke({"messages": entrada})["messages"][-1].text
                except Exception as erro:  # modelo sobrecarregado, limite do plano, chave inválida...
                    resposta = None
                    st.error("Não consegui responder agora. O modelo pode estar sobrecarregado, o limite do "
                             "plano foi atingido ou a chave está incorreta. Tente de novo em instantes.")
                    with st.expander("Detalhes técnicos"):
                        st.code(f"{type(erro).__name__}: {str(erro)[:300]}")
            if resposta is not None:
                st.markdown(resposta)
        if resposta is not None:
            conversa["msgs"].append({"role": "assistant", "content": resposta})
