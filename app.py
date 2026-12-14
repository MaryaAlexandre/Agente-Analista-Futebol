import json
import re
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as componentes

from agente import criar_agente, modelo_padrao, modelos_disponiveis, normalizar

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

NOMES_PROVEDOR = {"gemini": "Gemini", "openai": "OpenAI"}

LOGO = (
    '<svg viewBox="0 0 32 32" width="{t}" height="{t}" fill="none" stroke="#111114" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="16" cy="16" r="13"/>'
    '<path d="M16 11.5l4.3 3.1-1.6 5h-5.4l-1.6-5z" fill="#111114"/>'
    '<path d="M16 11.5V3.2M20.3 14.6l7.6-2.5M18.7 19.6l4.7 6.4M13.3 19.6l-4.7 6.4M11.7 14.6l-7.6-2.5"/></svg>'
)

st.set_page_config(page_title="Analista de Futebol", page_icon="⚽", layout="wide")
st.markdown(f"<style>{(RAIZ / 'assets' / 'estilo.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# um agente por (provedor, modelo); trocar de modelo reaproveita o índice das regras
@st.cache_resource
def carregar(provedor: str, modelo: str):
    return criar_agente(provedor, modelo)


def escolher_modelos() -> tuple[list, tuple | None]:
    """Opções do seletor e a opção padrão. Sem chave configurada, a lista vem vazia."""
    try:
        padrao = modelo_padrao()
        return (modelos_disponiveis() or [padrao]), padrao
    except ValueError:  # LLM_PROVIDER inválido
        return [], None


def exportar_markdown(conversa: dict) -> str:
    linhas = [f"# {conversa['titulo']}", ""]
    for m in conversa["msgs"]:
        linhas += [f"**{'Você' if m['role'] == 'user' else 'Analista'}:**", "", m["content"], ""]
    return "\n".join(linhas)


# ---------- estado: várias conversas na sessão ----------
if "conversas" not in st.session_state:
    st.session_state.conversas = []  # [{"id", "titulo", "msgs"}]
    st.session_state.atual = None  # id da conversa aberta; None = tela inicial
    st.session_state.proximo_id = 1


def nova_conversa():
    st.session_state.atual = None


def abrir(conversa_id: int):
    st.session_state.atual = conversa_id


def buscar(conversa_id: int):
    return next((c for c in st.session_state.conversas if c["id"] == conversa_id), None)


def pedir_exclusao(alvo):
    """alvo: id da conversa ou "todas". Só marca; a confirmação é uma janela modal."""
    st.session_state.excluir = alvo


def renomear(conversa_id: int, chave: str):
    conversa = buscar(conversa_id)
    novo = st.session_state.get(chave, "").strip()
    if conversa and novo:
        conversa["titulo"] = novo[:60]


def excluir(alvo):
    if alvo == "todas":
        st.session_state.conversas = []
        st.session_state.proximo_id = 1
        st.session_state.atual = None
    else:
        st.session_state.conversas = [c for c in st.session_state.conversas if c["id"] != alvo]
        if st.session_state.atual == alvo:
            st.session_state.atual = None


@st.dialog("Excluir conversa")
def dialogo_exclusao(alvo):
    if alvo == "todas":
        st.write("Apagar **todas** as conversas desta sessão? Essa ação não pode ser desfeita.")
    else:
        conversa = buscar(alvo)
        st.write(f"Excluir **{conversa['titulo'] if conversa else 'esta conversa'}**? Essa ação não pode ser desfeita.")
    cancelar, confirmar = st.columns(2)
    if cancelar.button("Cancelar", key="cancelar_exclusao", use_container_width=True):
        st.rerun()
    if confirmar.button("Excluir", key="confirmar_exclusao", type="primary", use_container_width=True):
        excluir(alvo)
        st.rerun()


def menu_conversa(conversa: dict, local: str):
    """Menu "⋯" da conversa (Renomear e Excluir), igual ao dos assistentes de chat."""
    with st.popover("⋯", help="Opções da conversa", key=f"menu_{local}_{conversa['id']}"):
        chave = f"nome_{local}_{conversa['id']}"
        st.text_input("Nome da conversa", value=conversa["titulo"], key=chave, label_visibility="collapsed")
        st.button("Renomear", key=f"renomear_{local}_{conversa['id']}", icon=":material/edit:",
                  on_click=renomear, args=(conversa["id"], chave), use_container_width=True)
        st.button("Excluir", key=f"excluir_{local}_{conversa['id']}", icon=":material/delete:",
                  on_click=pedir_exclusao, args=(conversa["id"],), use_container_width=True)


def barra_topo(conversa, opcoes, padrao):
    """Barra superior: modelo à esquerda; menu da conversa, exportar e limpar à direita."""
    with st.container(key="barra_topo"):
        c_modelo, c_titulo, c_menu, c_exportar, c_limpar = st.columns([3.2, 3.4, 0.7, 2.3, 2.1], vertical_alignment="center")
        with c_modelo:
            if opcoes:
                st.selectbox("Modelo", opcoes, index=opcoes.index(padrao) if padrao in opcoes else 0, key="modelo_sel",
                             format_func=lambda o: f"{NOMES_PROVEDOR[o[0]]} · {o[1]}", label_visibility="collapsed")
            else:
                st.markdown("*Modelo não configurado*")
        if conversa:
            c_titulo.markdown(f"**{conversa['titulo']}**")
            with c_menu:
                menu_conversa(conversa, "topo")
        espaco = re.sub(r"[^a-z0-9]+", "-", normalizar(conversa["titulo"] if conversa else "conversa")).strip("-")
        c_exportar.download_button("Exportar conversa", data=exportar_markdown(conversa) if conversa else "",
                                   file_name=f"conversa-{espaco or 'analista'}.md", mime="text/markdown",
                                   icon=":material/download:", key="exportar", on_click="ignore", help="Exportar conversa (.md)",
                                   disabled=conversa is None, use_container_width=True)
        c_limpar.button("Limpar sessão", icon=":material/delete_sweep:", key="limpar_topo", on_click=pedir_exclusao,
                        help="Apagar todas as conversas desta sessão",
                        args=("todas",), disabled=not st.session_state.conversas, use_container_width=True)


def regenerar():
    """Apaga a última resposta; a conversa termina numa pergunta e o agente responde de novo."""
    conversa = conversa_atual()
    if conversa and conversa["msgs"] and conversa["msgs"][-1]["role"] == "assistant":
        conversa["msgs"].pop()


def botao_copiar(texto: str):
    """Botão "Copiar" (a área de transferência só é acessível por JavaScript, então vai num mini iframe)."""
    dados = json.dumps(texto).replace("</", "<\\/")
    componentes.html(
        """<style>html,body{margin:0}button{display:inline-flex;align-items:center;gap:6px;font:500 12px Inter,system-ui,sans-serif;
        color:#555;background:#fff;border:1px solid #e3e3e9;border-radius:10px;padding:5px 10px;cursor:pointer}
        button:hover{background:#f4f4f6}</style>
        <button id="b" title="Copiar resposta"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor"
        stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/>
        <path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg><span id="t">Copiar</span></button>
        <script>const texto = """ + dados + """;
        document.getElementById('b').onclick = async () => {
          try { await navigator.clipboard.writeText(texto); }
          catch (e) { const a = document.createElement('textarea'); a.value = texto; document.body.appendChild(a); a.select(); document.execCommand('copy'); a.remove(); }
          const t = document.getElementById('t'); t.textContent = 'Copiado'; setTimeout(() => t.textContent = 'Copiar', 1500);
        };</script>""",
        height=34,
    )


def acoes_resposta(conversa: dict, indice: int):
    """Linha de ações da resposta: avaliação (guardada só nesta sessão) e copiar."""
    with st.container(key=f"acoes_{conversa['id']}_{indice}"):
        avaliacao, copiar, _ = st.columns([1.1, 1.6, 8], vertical_alignment="center", gap="small")
        with avaliacao:
            st.feedback("thumbs", key=f"avaliacao_{conversa['id']}_{indice}")
        with copiar:
            botao_copiar(conversa["msgs"][indice]["content"])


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
with st.sidebar:
    st.markdown(
        f'<div class="marca">{LOGO.format(t=28)}<b>Analista de Futebol</b><span class="selo">2023-24</span></div>',
        unsafe_allow_html=True,
    )
    st.button("Nova conversa", icon=":material/edit_square:", key="nav_inicio", on_click=nova_conversa,
              type="secondary" if st.session_state.atual is None else "tertiary", use_container_width=True)
    if st.session_state.conversas:
        st.markdown('<div class="rotulo">Conversas desta sessão</div>', unsafe_allow_html=True)
        for c in reversed(st.session_state.conversas):
            with st.container(key=f"item_{c['id']}"):
                titulo, menu = st.columns([6, 1], gap="small", vertical_alignment="center")
                titulo.button(c["titulo"], icon=":material/chat_bubble:", key=f"hist_{c['id']}", on_click=abrir,
                              args=(c["id"],), type="secondary" if c["id"] == st.session_state.atual else "tertiary",
                              use_container_width=True)
                with menu:
                    menu_conversa(c, "lista")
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

alvo_exclusao = st.session_state.pop("excluir", None)
if alvo_exclusao is not None:
    dialogo_exclusao(alvo_exclusao)
    conversa = conversa_atual()

opcoes_modelo, modelo_inicial = escolher_modelos()
barra_topo(conversa, opcoes_modelo, modelo_inicial)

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
    for i, m in enumerate(conversa["msgs"]):
        with st.chat_message(m["role"], avatar=None if m["role"] == "user" else "⚽"):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                acoes_resposta(conversa, i)

    if conversa["msgs"][-1]["role"] == "user":
        with st.chat_message("assistant", avatar="⚽"):
            with st.spinner("Analisando..."):
                try:
                    provedor, modelo = st.session_state.get("modelo_sel") or modelo_inicial or (None, None)
                    agente = carregar(provedor, modelo)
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
            st.rerun()  # redesenha com a linha de ações e o botão de regenerar
    elif conversa["msgs"][-1]["role"] == "assistant":
        st.button("Regenerar resposta", icon=":material/refresh:", key="regenerar", on_click=regenerar)

    # botões flutuantes, como no chat de referência
    with st.container(key="flutuantes"):
        st.button("Limpar conversa", icon=":material/delete:", key="limpar_conversa", on_click=pedir_exclusao,
                  args=(conversa["id"],))
        st.button("", icon=":material/add:", key="flutua_nova", on_click=nova_conversa, help="Nova conversa")
