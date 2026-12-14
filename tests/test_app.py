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
    def __init__(self, falha=None):
        self.falha, self.chamadas = falha, []

    def invoke(self, entrada):
        self.chamadas.append(entrada["messages"])
        if self.falha:
            raise self.falha
        return {"messages": [Mensagem("resposta de teste")]}


@pytest.fixture
def abrir(monkeypatch):
    """Devolve (AppTest já executado, agente falso)."""
    def _abrir(falha=None):
        st.cache_resource.clear()
        falso = AgenteFalso(falha)
        monkeypatch.setattr(agente, "criar_agente", lambda: falso)
        return AppTest.from_file(str(RAIZ / "app.py"), default_timeout=30).run(), falso
    return _abrir


def textos(at):
    return [m.value for m in at.markdown]


def test_tela_inicial_tem_os_quatro_cartoes(abrir):
    at, falso = abrir()
    assert not at.exception
    for chave in ("regras", "rankings", "jogadores", "times"):
        assert at.button(key=f"card_{chave}")
    assert any("Bem-vindo" in t for t in textos(at))
    assert falso.chamadas == []  # nada é enviado ao modelo antes da primeira pergunta


def test_clicar_no_cartao_envia_a_pergunta_e_mostra_a_resposta(abrir):
    at, falso = abrir()
    at.button(key="card_regras").click().run()
    assert not at.exception
    assert falso.chamadas[0] == [("user", "O que é impedimento?")]
    assert "resposta de teste" in textos(at)
    assert at.button(key="hist_1")  # a conversa entra no histórico da barra lateral


def test_pergunta_digitada_cria_conversa_e_mantem_o_contexto(abrir):
    at, falso = abrir()
    at.chat_input[0].set_value("Quem foi o artilheiro?").run()
    at.chat_input[0].set_value("E o segundo?").run()
    assert falso.chamadas[1] == [("user", "Quem foi o artilheiro?"), ("assistant", "resposta de teste"), ("user", "E o segundo?")]
    assert len(at.chat_message) == 4


def test_inicio_volta_a_tela_inicial_e_o_historico_reabre_a_conversa(abrir):
    at, falso = abrir()
    at.chat_input[0].set_value("primeira pergunta").run()
    at.button(key="nav_inicio").click().run()
    assert at.button(key="card_regras") and len(at.chat_message) == 0
    at.chat_input[0].set_value("segunda pergunta").run()
    assert at.button(key="hist_1") and at.button(key="hist_2")
    at.button(key="hist_1").click().run()
    assert "primeira pergunta" in textos(at) and "segunda pergunta" not in textos(at)
    assert [c[-1] for c in falso.chamadas] == [("user", "primeira pergunta"), ("user", "segunda pergunta")]


def test_erro_do_modelo_mostra_mensagem_amigavel_e_nao_quebra(abrir):
    at, _ = abrir(falha=RuntimeError("503 UNAVAILABLE"))
    at.chat_input[0].set_value("oi").run()
    assert not at.exception
    assert "Não consegui responder agora" in at.error[0].value
    assert all("503" not in e.value for e in at.error)  # o detalhe técnico fica no expander
    assert [m.avatar for m in at.chat_message].count("⚽") == 1  # não grava resposta de erro no histórico


def test_limpar_conversas_apaga_o_historico_e_volta_ao_inicio(abrir):
    at, _ = abrir()
    assert not any(b.key == "confirmar_limpar" for b in at.button)  # sem conversas, não há o que limpar
    at.chat_input[0].set_value("primeira").run()
    at.button(key="nav_inicio").click().run()
    at.chat_input[0].set_value("segunda").run()
    assert at.button(key="hist_1") and at.button(key="hist_2") and at.button(key="confirmar_limpar")
    at.button(key="confirmar_limpar").click().run()
    assert not at.exception
    assert at.button(key="card_regras")  # voltou para a tela inicial
    assert not any(b.key and b.key.startswith("hist_") for b in at.button)
    assert not any(b.key == "confirmar_limpar" for b in at.button)
    # depois de limpar, uma nova conversa recomeça do zero
    at.chat_input[0].set_value("nova").run()
    assert at.button(key="hist_1") and len(at.chat_message) == 2
