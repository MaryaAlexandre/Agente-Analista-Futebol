"""Testes da interface (Streamlit AppTest) com um agente falso: sem rede e sem API de IA."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import agente

RAIZ = Path(__file__).resolve().parent.parent


class Mensagem:
    def __init__(self, texto):
        self.text = texto


class AgenteFalso:
    def __init__(self, provedor=None, modelo=None, falha=None):
        self.provedor, self.modelo, self.falha, self.chamadas = provedor, modelo, falha, []

    def invoke(self, entrada):
        self.chamadas.append(entrada["messages"])
        if self.falha:
            raise self.falha
        return {"messages": [Mensagem(f"resposta de {self.modelo}")]}


@pytest.fixture
def abrir(monkeypatch):
    """Devolve uma função que abre o app e entrega (AppTest já executado, agentes criados por modelo)."""
    # isola dos segredos reais do .env: só o Gemini configurado
    monkeypatch.setenv("GOOGLE_API_KEY", "chave-de-teste")
    for var in ("OPENAI_API_KEY", "LLM_PROVIDER", "GEMINI_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(agente, "MODELO_GEMINI", "gemini-3.5-flash-lite")

    def _abrir(falha=None):
        st.cache_resource.clear()
        criados = {}

        def fabrica(provedor=None, modelo=None):
            criados[(provedor, modelo)] = AgenteFalso(provedor, modelo, falha)
            return criados[(provedor, modelo)]

        monkeypatch.setattr(agente, "criar_agente", fabrica)
        return AppTest.from_file(str(RAIZ / "app.py"), default_timeout=30).run(), criados
    return _abrir


def textos(at):
    return [m.value for m in at.markdown]


def todos_os_botoes(at):
    return {b.key for b in at.button if b.key}


def ultimo_agente(criados):
    return list(criados.values())[-1]


def test_tela_inicial_tem_os_quatro_cartoes_e_a_barra_superior(abrir):
    at, criados = abrir()
    assert not at.exception
    for chave in ("regras", "rankings", "jogadores", "times"):
        assert at.button(key=f"card_{chave}")
    assert any("Bem-vindo" in t for t in textos(at))
    assert at.selectbox(key="modelo_sel")  # seletor de modelo
    assert at.button(key="limpar_topo").disabled  # sem conversas, não há o que limpar
    assert criados == {}  # nada é criado nem enviado ao modelo antes da primeira pergunta


def test_clicar_no_cartao_envia_a_pergunta_e_mostra_a_resposta(abrir):
    at, criados = abrir()
    at.button(key="card_regras").click().run()
    assert not at.exception
    assert ultimo_agente(criados).chamadas[0] == [("user", "O que é impedimento?")]
    assert "resposta de gemini-3.5-flash-lite" in textos(at)
    assert at.button(key="hist_1")  # a conversa entra no histórico da barra lateral
    assert at.button(key="regenerar")  # e a resposta traz o botão de regenerar


def test_pergunta_digitada_cria_conversa_e_mantem_o_contexto(abrir):
    at, criados = abrir()
    at.chat_input[0].set_value("Quem foi o artilheiro?").run()
    at.chat_input[0].set_value("E o segundo?").run()
    agente_usado = ultimo_agente(criados)
    assert agente_usado.chamadas[1] == [("user", "Quem foi o artilheiro?"),
                                        ("assistant", "resposta de gemini-3.5-flash-lite"), ("user", "E o segundo?")]
    assert len(at.chat_message) == 4


def test_trocar_de_modelo_usa_um_novo_agente_sem_perder_a_conversa(abrir):
    at, criados = abrir()
    at.chat_input[0].set_value("primeira").run()
    at.selectbox(key="modelo_sel").select(("gemini", "gemini-3.1-flash-lite")).run()
    at.chat_input[0].set_value("segunda").run()
    assert set(criados) == {("gemini", "gemini-3.5-flash-lite"), ("gemini", "gemini-3.1-flash-lite")}
    novo = criados[("gemini", "gemini-3.1-flash-lite")]
    assert novo.chamadas[0][0] == ("user", "primeira")  # o histórico acompanha a troca
    assert novo.chamadas[0][-1] == ("user", "segunda")
    assert "resposta de gemini-3.1-flash-lite" in textos(at)


def test_regenerar_apaga_a_resposta_e_pede_outra(abrir):
    at, criados = abrir()
    at.chat_input[0].set_value("pergunta").run()
    assert len(ultimo_agente(criados).chamadas) == 1
    at.button(key="regenerar").click().run()
    chamadas = ultimo_agente(criados).chamadas
    assert len(chamadas) == 2 and chamadas[1] == [("user", "pergunta")]  # sem a resposta anterior
    assert len(at.chat_message) == 2


def test_inicio_volta_a_tela_inicial_e_o_historico_reabre_a_conversa(abrir):
    at, criados = abrir()
    at.chat_input[0].set_value("primeira pergunta").run()
    at.button(key="nav_inicio").click().run()
    assert at.button(key="card_regras") and len(at.chat_message) == 0
    at.chat_input[0].set_value("segunda pergunta").run()
    assert at.button(key="hist_1") and at.button(key="hist_2")
    at.button(key="hist_1").click().run()
    assert "primeira pergunta" in textos(at) and "segunda pergunta" not in textos(at)
    assert [c[-1] for c in ultimo_agente(criados).chamadas] == [("user", "primeira pergunta"), ("user", "segunda pergunta")]


def test_limpar_sessao_pelo_topo_pede_confirmacao_e_apaga_tudo(abrir):
    at, _ = abrir()
    at.chat_input[0].set_value("primeira").run()
    at.button(key="nav_inicio").click().run()
    at.chat_input[0].set_value("segunda").run()
    assert not at.button(key="limpar_topo").disabled
    at.button(key="limpar_topo").click().run()
    assert at.button(key="hist_1") and at.button(key="hist_2")  # ainda não apagou: falta confirmar
    at.button(key="confirmar_exclusao").click().run()
    assert not at.exception
    assert at.button(key="card_regras")  # voltou para a tela inicial
    assert not any(k.startswith("hist_") for k in todos_os_botoes(at))
    at.chat_input[0].set_value("nova").run()  # recomeça do zero
    assert at.button(key="hist_1") and len(at.chat_message) == 2


def test_excluir_uma_conversa_pelo_menu_e_renomear(abrir):
    at, _ = abrir()
    at.chat_input[0].set_value("primeira").run()
    at.button(key="nav_inicio").click().run()
    at.chat_input[0].set_value("segunda").run()
    at.text_input(key="nome_lista_1").set_value("Meu nome novo").run()
    at.button(key="renomear_lista_1").click().run()
    assert at.button(key="hist_1").label == "Meu nome novo"
    at.button(key="excluir_lista_2").click().run()  # abre a confirmação para a conversa 2 (aberta)
    at.button(key="confirmar_exclusao").click().run()
    assert not at.exception
    assert at.button(key="hist_1") and "hist_2" not in todos_os_botoes(at)
    assert at.button(key="card_regras")  # a conversa aberta foi excluída: volta ao início


def test_cancelar_a_exclusao_mantem_a_conversa(abrir):
    at, _ = abrir()
    at.chat_input[0].set_value("primeira").run()
    at.button(key="limpar_topo").click().run()
    at.button(key="cancelar_exclusao").click().run()
    assert at.button(key="hist_1") and len(at.chat_message) == 2


def test_exportar_so_fica_ativo_com_uma_conversa_aberta(abrir):
    at, _ = abrir()
    exportar = [e for e in at.get("download_button")]
    assert exportar and exportar[0].proto.disabled
    at.chat_input[0].set_value("Quem foi o artilheiro?").run()
    assert not [e for e in at.get("download_button")][0].proto.disabled


def test_erro_do_modelo_mostra_mensagem_amigavel_e_nao_quebra(abrir):
    at, _ = abrir(falha=RuntimeError("503 UNAVAILABLE"))
    at.chat_input[0].set_value("oi").run()
    assert not at.exception
    assert "Não consegui responder agora" in at.error[0].value
    assert all("503" not in e.value for e in at.error)  # o detalhe técnico fica no expander
    assert [m.avatar for m in at.chat_message].count("⚽") == 1  # só o balão desta rodada, sem resposta gravada
    assert "regenerar" not in todos_os_botoes(at)
