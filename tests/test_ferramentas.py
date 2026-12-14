"""Testes das ferramentas de dados. Não chamam a OpenAI.

Os que dependem de data/jogadores.csv são pulados quando o arquivo não existe.
"""
from pathlib import Path

import pytest

import agente

RAIZ = Path(__file__).resolve().parent.parent
precisa_csv = pytest.mark.skipif(
    not (RAIZ / agente.CSV_JOGADORES).exists(), reason="data/jogadores.csv não existe"
)


@pytest.fixture(autouse=True)
def _rodar_na_raiz(monkeypatch):
    # o caminho do CSV é relativo à raiz do projeto
    monkeypatch.chdir(RAIZ)


def chamar(ferramenta, **args):
    return ferramenta.invoke(args)


@pytest.fixture
def df():
    return agente.carregar_jogadores()


# ---------- busca e carga ----------

def test_normalizar_tira_acento_e_maiuscula():
    assert agente.normalizar("  Atlético ") == "atletico"
    assert agente.normalizar("Škriniar") == "skriniar"
    assert agente.normalizar("Ødegaard") == "odegaard"


@precisa_csv
def test_carga_trata_o_csv(df):
    assert agente.carregar_jogadores() is df  # cache
    assert (df["jogador"] != "Player").all()  # sem cabeçalho repetido
    assert not df.isna().any().any()
    assert df["gols"].dtype.kind == "i"
    assert sorted(df["liga"].unique()) == ["Bundesliga", "La Liga", "Ligue 1", "Premier League", "Serie A"]
    assert not df["pais"].str.contains(" ").any()
    assert "MF,FW" not in set(df["posicao"]) and "FW,MF" in set(df["posicao"])


# ---------- top_jogadores ----------

@precisa_csv
def test_top_gols(df):
    saida = chamar(agente.top_jogadores, metrica="gols")
    artilheiro = df.sort_values(["gols", "jogador"], ascending=[False, True]).iloc[0]
    assert artilheiro["jogador"] in saida.splitlines()[2]
    assert len(saida.splitlines()) == 1 + 1 + 5  # título + cabeçalho + 5 linhas


@precisa_csv
def test_por_90_respeita_minimo_de_90s_padrao(df):
    amostra_pequena = df[df["noventas"] < agente.MINIMO_90S_PADRAO].sort_values("gols_90").iloc[-1]
    assert amostra_pequena["gols_90"] > df[df["noventas"] >= 5]["gols_90"].max()  # a armadilha existe
    padrao = chamar(agente.top_jogadores, metrica="gols_90", n=3)
    sem_minimo = chamar(agente.top_jogadores, metrica="gols_90", n=3, minimo_90s=0)
    assert "mínimo de 5 jogos" in padrao and amostra_pequena["jogador"] not in padrao
    assert amostra_pequena["jogador"] in sem_minimo


@precisa_csv
def test_time_sem_acento_e_em_maiuscula():
    saida = chamar(agente.top_jogadores, metrica="assist", time="ATLETICO", n=3)
    assert "Atlético Madrid" in saida and "Griezmann" in saida


@precisa_csv
def test_filtro_de_liga():
    saida = chamar(agente.top_jogadores, metrica="xg", liga="serie a", n=3)
    assert "Serie A" in saida and "La Liga" not in saida and "Premier" not in saida


@precisa_csv
def test_time_ambiguo_devolve_opcoes():
    saida = chamar(agente.top_jogadores, metrica="gols", time="manchester")
    assert "Manchester City" in saida and "Manchester Utd" in saida and "Top" not in saida


@precisa_csv
def test_time_inexistente():
    assert "não encontrado" in chamar(agente.top_jogadores, metrica="gols", time="zzz")


@precisa_csv
def test_metrica_invalida_lista_as_aceitas():
    saida = chamar(agente.top_jogadores, metrica="desarmes")
    assert "Métrica inválida" in saida and "gols_90" in saida and "xg" in saida


@precisa_csv
def test_ranking_com_goleiro_avisa():
    saida = chamar(agente.top_jogadores, metrica="amarelos", time="Paris S-G", n=25)
    assert agente.AVISO_GOLEIRO in saida


@precisa_csv
def test_n_tem_teto():
    saida = chamar(agente.top_jogadores, metrica="gols", n=1000)
    assert len(saida.splitlines()) == 2 + agente.LIMITE_RANKING


# ---------- perfil_jogador ----------

@precisa_csv
def test_perfil_ignora_acento():
    saida = chamar(agente.perfil_jogador, nome="odegaard")
    assert "Martin Ødegaard (Arsenal" in saida and "/90" in saida


@precisa_csv
def test_perfil_de_goleiro_avisa():
    saida = chamar(agente.perfil_jogador, nome="Donnarumma")
    assert "GK" in saida and agente.AVISO_GOLEIRO in saida


@precisa_csv
def test_nome_ambiguo_devolve_opcoes_sem_escolher():
    saida = chamar(agente.perfil_jogador, nome="silva")
    assert "Mais de um jogador" in saida
    assert "Bernardo Silva | Manchester City | Premier League" in saida
    assert "Minutos:" not in saida


@precisa_csv
def test_nome_mais_time_resolve():
    saida = chamar(agente.perfil_jogador, nome="silva", time="Chelsea")
    assert saida.startswith("Thiago Silva (Chelsea")


@precisa_csv
def test_jogador_nao_encontrado():
    assert chamar(agente.perfil_jogador, nome="xyzxyz") == "Jogador não encontrado."


@precisa_csv
def test_nome_exato_vence_quando_ha_uma_so_linha_igual():
    # "Pedri" também está contido em outros nomes, mas só uma linha é igual
    saida = chamar(agente.perfil_jogador, nome="Pedri")
    assert saida.startswith("Pedri (Barcelona")


@precisa_csv
def test_nome_igual_em_duas_linhas_devolve_opcoes():
    # transferido: uma linha por time
    saida = chamar(agente.perfil_jogador, nome="Silvan Hefti")
    assert "Genoa" in saida and "Montpellier" in saida and "Minutos:" not in saida
    assert chamar(agente.perfil_jogador, nome="Silvan Hefti", time="Genoa").startswith("Silvan Hefti (Genoa")


@precisa_csv
def test_sem_igual_e_varios_que_contem_devolve_opcoes():
    saida = chamar(agente.perfil_jogador, nome="Mbappe")  # Kylian e Ethan
    assert "Ethan Mbappé" in saida and "Kylian Mbappé" in saida


@precisa_csv
def test_amostra_pequena_avisa():
    assert "menos de 5 jogos" in chamar(agente.perfil_jogador, nome="Silvan Hefti", time="Genoa")


# ---------- comparar_jogadores, resumo_time, ranking_times ----------

@precisa_csv
def test_comparar_dois_jogadores():
    saida = chamar(agente.comparar_jogadores, nome_a="Haaland", nome_b="Kylian Mbappé")
    assert "Erling Haaland (Manchester City)" in saida and "Kylian Mbappé (Paris S-G)" in saida
    assert "gols/90" in saida


@precisa_csv
def test_comparar_nome_ambiguo_ou_repetido():
    assert "Mais de um jogador" in chamar(agente.comparar_jogadores, nome_a="Haaland", nome_b="Silva")
    assert "mesmo jogador" in chamar(agente.comparar_jogadores, nome_a="Haaland", nome_b="haaland")


@precisa_csv
def test_comparar_com_goleiro_avisa():
    saida = chamar(agente.comparar_jogadores, nome_a="Donnarumma", nome_b="Haaland")
    assert agente.AVISO_GOLEIRO in saida


@precisa_csv
def test_resumo_time_soma_dos_jogadores(df):
    barca = df[df["time"] == "Barcelona"]
    saida = chamar(agente.resumo_time, time="barcelona")
    assert f"Gols: {barca['gols'].sum()} |" in saida
    assert f"{len(barca)} jogadores" in saida and "Lewandowski" in saida


@precisa_csv
def test_resumo_time_ambiguo():
    assert "Mais de um time" in chamar(agente.resumo_time, time="Manchester")


@precisa_csv
def test_ranking_de_times(df):
    esperado = df[df["liga"] == "La Liga"].groupby("time")["gols"].sum().idxmax()
    saida = chamar(agente.ranking_times, metrica="gols", liga="la liga", n=3)
    assert saida.splitlines()[2].split()[0:2] == esperado.split()[0:2]
    assert "La Liga" in saida and "Premier" not in saida


@precisa_csv
def test_ranking_de_times_rejeita_metrica_por_90():
    saida = chamar(agente.ranking_times, metrica="gols_90")
    assert "Métrica inválida" in saida and "gols, assist" in saida


# ---------- registro no agente ----------

def _capturar_agente(monkeypatch):
    capturado = {}
    monkeypatch.setattr(agente, "criar_retriever", lambda provedor: type("R", (), {"invoke": lambda s, p: []})())
    monkeypatch.setattr(agente, "criar_llm", lambda provedor, modelo=None: object())
    monkeypatch.setattr(agente, "create_react_agent", lambda llm, tools, prompt: capturado.update(tools=tools, prompt=prompt))
    agente.criar_agente()
    return capturado


@precisa_csv
def test_agente_registra_ferramentas_de_dados(monkeypatch):
    nomes = {t.name for t in _capturar_agente(monkeypatch)["tools"]}
    assert nomes == {"consultar_regras", "top_jogadores", "perfil_jogador",
                     "comparar_jogadores", "resumo_time", "ranking_times"}


def test_agente_sem_csv_so_tem_regras(monkeypatch):
    monkeypatch.setattr(agente, "CSV_JOGADORES", "data/nao_existe.csv")
    assert [t.name for t in _capturar_agente(monkeypatch)["tools"]] == ["consultar_regras"]


def test_prompt_orienta_opcoes_e_goleiro():
    prompt = agente.PROMPT_AGENTE
    assert "NUNCA escolha sozinho" in prompt and "time ou a liga" in prompt
    assert "defesas" in prompt and "GK" in prompt
    assert "NESTA resposta" in prompt  # números só vêm de ferramenta
    assert "2023-24" in prompt and "banco de dados" in prompt  # a expressão aparece só como proibida


@precisa_csv
def test_agente_usa_o_prompt(monkeypatch):
    assert _capturar_agente(monkeypatch)["prompt"] == agente.PROMPT_AGENTE


# ---------- escolha do provedor ----------

def test_provedor_padrao_segue_a_chave_disponivel(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert agente.escolher_provedor() == "openai"
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    assert agente.escolher_provedor() == "gemini"


def test_llm_provider_tem_prioridade(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setenv("LLM_PROVIDER", "OpenAI")
    assert agente.escolher_provedor() == "openai"


def test_provedor_invalido(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "outro")
    with pytest.raises(ValueError, match="LLM_PROVIDER inválido"):
        agente.escolher_provedor()


def test_indexacao_repete_so_no_limite_de_requisicoes(monkeypatch):
    monkeypatch.setattr(agente.time, "sleep", lambda s: None)
    respostas = iter([Exception("429 RESOURCE_EXHAUSTED"), "ok"])

    def acao():
        r = next(respostas)
        if isinstance(r, Exception):
            raise r
        return r

    assert agente._com_tentativas(acao) == "ok"
    with pytest.raises(Exception, match="chave inválida"):  # outros erros não são repetidos
        agente._com_tentativas(lambda: (_ for _ in ()).throw(Exception("chave inválida")))


# ---------- escolha de modelo ----------

def test_modelos_disponiveis_dependem_das_chaves(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert agente.modelos_disponiveis() == []
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    assert {p for p, _ in agente.modelos_disponiveis()} == {"gemini"}
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert {p for p, _ in agente.modelos_disponiveis()} == {"gemini", "openai"}


def test_modelo_do_env_entra_na_lista_e_e_o_padrao(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(agente, "MODELO_GEMINI", "gemini-personalizado")
    assert agente.modelo_padrao() == ("gemini", "gemini-personalizado")
    assert agente.modelos_disponiveis()[0] == ("gemini", "gemini-personalizado")


def test_agente_usa_o_modelo_escolhido(monkeypatch):
    usado = {}
    monkeypatch.setattr(agente, "criar_retriever", lambda provedor: usado.setdefault("retriever", provedor))
    monkeypatch.setattr(agente, "criar_llm", lambda provedor, modelo=None: usado.update(provedor=provedor, modelo=modelo) or object())
    monkeypatch.setattr(agente, "create_react_agent", lambda llm, tools, prompt: None)
    agente.criar_agente("gemini", "gemini-3.1-flash-lite")
    assert usado["provedor"] == "gemini" and usado["modelo"] == "gemini-3.1-flash-lite"
