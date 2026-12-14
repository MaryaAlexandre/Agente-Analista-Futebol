import os
import shutil
import time
import unicodedata
from functools import lru_cache

import pandas as pd
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langgraph.prebuilt import create_react_agent

# chave
load_dotenv()

PASTA_VETOR = "chroma_regras"  # um subdiretório por provedor (os embeddings não são compatíveis)
MODELO_GEMINI = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MODELO_EMBEDDING_GEMINI = "gemini-embedding-001"
MODELO_OPENAI = "gpt-4o-mini"
# modelos de chat oferecidos na interface: provedor -> [(modelo, descrição)]
MODELOS = {
    "gemini": [
        ("gemini-3.5-flash-lite", "rápido (padrão)"),
        ("gemini-3.1-flash-lite", "rápido"),
    ],
    "openai": [(MODELO_OPENAI, "econômico")],
}
TAMANHO_LOTE_INDEXACAO = 50
PDF_REGRAS = "data/Regras_do_Jogo_2023_24.pdf"
CSV_JOGADORES = "data/jogadores.csv"

# Dataset: "2023-2024 Big 5 European Soccer Player Statistics" (mamounkabbaj, Kaggle).
# nome interno -> coluna do CSV. Colunas ausentes no CSV são ignoradas na carga.
MAPA_COLUNAS = {
    # texto
    "jogador": "Player",
    "time": "Squad",
    "liga": "Competition",
    "posicao": "Position",
    "pais": "Nation",
    # totais
    "idade": "Age",
    "jogos": "Playing Time_MP",
    "titular": "Playing Time_Starts",
    "minutos": "Playing Time_Min",
    "noventas": "Playing Time_90s",
    "gols": "Performance_Gls",
    "assist": "Performance_Ast",
    "gols_assist": "Performance_G+A",
    "gols_sem_penalti": "Performance_G-PK",
    "penaltis": "Performance_PK",
    "penaltis_tentados": "Performance_PKatt",
    "amarelos": "Performance_CrdY",
    "vermelhos": "Performance_CrdR",
    "xg": "Expected_xG",
    "npxg": "Expected_npxG",
    "xag": "Expected_xAG",
    "npxg_xag": "Expected_npxG+xAG",
    "conducoes_progressivas": "Progression_PrgC",
    "passes_progressivos": "Progression_PrgP",
    "recepcoes_progressivas": "Progression_PrgR",
    # por 90 minutos
    "gols_90": "Per 90 Minutes_Gls",
    "assist_90": "Per 90 Minutes_Ast",
    "gols_assist_90": "Per 90 Minutes_G+A",
    "gols_sem_penalti_90": "Per 90 Minutes_G-PK",
    "gols_assist_sem_penalti_90": "Per 90 Minutes_G+A-PK",
    "xg_90": "Per 90 Minutes_xG",
    "xag_90": "Per 90 Minutes_xAG",
    "xg_xag_90": "Per 90 Minutes_xG+xAG",
    "npxg_90": "Per 90 Minutes_npxG",
    "npxg_xag_90": "Per 90 Minutes_npxG+xAG",
}
COLUNAS_TEXTO = ("jogador", "time", "liga", "posicao", "pais")
COLUNAS_OBRIGATORIAS = ("jogador", "time", "liga", "posicao", "minutos", "noventas")

PROMPT_AGENTE = """Você é o Analista de Futebol. Responde dúvidas sobre as regras do jogo e analisa times e jogadores com estatísticas.

Como responder:
- Português do Brasil, tom natural e direto. Comece pela resposta e seja breve.
- Rankings e comparações: mostre em lista ou tabela com os números que a ferramenta devolveu e diga o critério usado (por exemplo, "por gols").
- Não termine com frases de enchimento ("é só avisar", "espero ter ajudado"). Só pergunte algo quando for preciso para responder.
- Fale em "dados da temporada 2023-24". Nunca diga "banco de dados" nem cite ferramentas, funções ou nomes de colunas.
- Pergunta sobre estatísticas que o dataset não tem (defesa, desarmes, gols sofridos): não consulte as regras; explique o que falta e o que dá para ver no lugar.
- Regras do jogo: baseie-se só no que consultar_regras devolver. Se o trecho não responder, diga isso.

Números:
- Todo número ou nome de ranking que aparecer na resposta tem de vir de uma ferramenta de dados chamada NESTA resposta. Nunca cite estatísticas de memória, nem "aproximadas", nem complete listas por conta própria. Sem chamar a ferramenta, não mostre números.
- Se a ferramenta não trouxer o dado, diga que não encontrou.
- Ao chamar uma ferramenta, passe o nome do jogador ou do time completo, exatamente como o usuário escreveu (por exemplo, "Kylian Mbappé", nunca só "Mbappé"). Nunca encurte o nome.
- "Melhor jogador" não tem critério único nos dados. Se pedirem "os melhores" sem dizer a métrica, mostre o ranking por gols e o de assistências, deixe claro que é um recorte estatístico e não uma opinião, e diga que dá para ver por outra métrica (xG, por 90 minutos etc.).

Nomes ambíguos: quando a ferramenta devolver opções (mais de um jogador ou time com o nome pedido), NUNCA escolha sozinho. Mostre as opções, peça que o usuário escolha o time ou a liga e só então chame a ferramenta de novo com o time informado. Se o usuário já tiver dito o time (por exemplo, "o Silva do Chelsea"), chame de novo com o time antes de perguntar qualquer coisa.

Limites do dataset (cinco grandes ligas europeias, só a temporada 2023-24):
- Se pedirem outro ano ou temporada, avise que só existe 2023-24 e pergunte se o usuário quer ver essa temporada. Não mostre números sem chamar a ferramenta.
- Goleiros (GK): não há defesas nem gols sofridos, só tempo de jogo e cartões. Avise isso em vez de responder com palpite.
- Não há estatísticas defensivas (desarmes, interceptações etc.) nem de passes.
- Jogador transferido na temporada aparece em linhas separadas, uma por time.
- Rankings por 90 minutos ignoram quem jogou menos de 5 jogos de 90 min; avise quando a amostra for pequena."""

# Ranking por 90 min só considera quem jogou ao menos isto (em jogos de 90 min)
MINIMO_90S_PADRAO = 5.0

# letras que o NFKD não decompõe
_TRADUCAO_BUSCA = str.maketrans({"ø": "o", "ł": "l", "đ": "d", "æ": "ae", "œ": "oe", "ı": "i", "þ": "th"})


def normalizar(texto) -> str:
    """Minúsculas e sem acento. Só para busca, nunca para exibir."""
    sem_acento = "".join(
        c for c in unicodedata.normalize("NFKD", str(texto)) if not unicodedata.combining(c)
    )
    return sem_acento.casefold().translate(_TRADUCAO_BUSCA).strip()


@lru_cache(maxsize=1)
def carregar_jogadores(caminho: str = CSV_JOGADORES) -> pd.DataFrame:
    """Lê e trata o CSV de jogadores (o arquivo original não é alterado).

    O DataFrame retornado é compartilhado (cache): as ferramentas não devem alterá-lo.
    """
    bruto = pd.read_csv(caminho, dtype=str)

    # 1) o CSV repete a linha de cabeçalho a cada bloco
    bruto = bruto[bruto["Player"] != "Player"]

    mapa = {k: v for k, v in MAPA_COLUNAS.items() if v in bruto.columns}
    faltando = [k for k in COLUNAS_OBRIGATORIAS if k not in mapa]
    if faltando:
        raise ValueError(f"CSV sem as colunas obrigatórias: {[MAPA_COLUNAS[k] for k in faltando]}")

    df = bruto[list(mapa.values())].rename(columns={v: k for k, v in mapa.items()}).reset_index(drop=True)

    # 2) números
    for col in df.columns:
        if col not in COLUNAS_TEXTO:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3) tira o prefixo de país: "it Serie A" -> "Serie A", "es ESP" -> "ESP"
    for col in ("liga", "pais"):
        if col in df.columns:
            df[col] = df[col].str.strip().str.replace(r"^[a-z]{2,3}\s+", "", regex=True)

    # 4) posição com tokens ordenados: "MF,FW" e "FW,MF" viram "FW,MF"
    df["posicao"] = df["posicao"].map(lambda p: ",".join(sorted(t.strip() for t in p.split(","))))

    # 5) colunas auxiliares só para busca
    for col in ("jogador", "time", "liga"):
        df[f"{col}_busca"] = df[col].map(normalizar)

    return df


AVISO_GOLEIRO = (
    "Obs.: o dataset não tem defesas nem gols sofridos; para goleiros (GK) "
    "só vale olhar tempo de jogo e cartões."
)
LIMITE_RANKING = 25
# métricas que podem ser somadas por time (por 90 min, idade, jogos e minutos não podem)
METRICAS_TIME = (
    "gols", "assist", "gols_assist", "gols_sem_penalti", "penaltis", "penaltis_tentados",
    "amarelos", "vermelhos", "xg", "npxg", "xag", "npxg_xag",
    "conducoes_progressivas", "passes_progressivos", "recepcoes_progressivas",
)
MAX_OPCOES = 15


def metricas_disponiveis(df: pd.DataFrame) -> list[str]:
    return [c for c in MAPA_COLUNAS if c in df.columns and c not in COLUNAS_TEXTO]


def _listar_opcoes(linhas: pd.DataFrame, colunas: list[str]) -> str:
    """Opções numeradas para o usuário escolher (jogador, time, liga)."""
    linhas = linhas.sort_values(colunas).head(MAX_OPCOES)
    return "\n".join("- " + " | ".join(str(v) for v in r) for r in linhas[colunas].itertuples(index=False))


def _resolver_time(df: pd.DataFrame, texto: str):
    """Devolve (nome do time, None) ou (None, mensagem). Nome exato vence; ambíguo lista as opções."""
    alvo = normalizar(texto)
    if not alvo:
        return None, "Informe o time."
    exato = df.loc[df["time_busca"] == alvo, "time"].unique()
    if len(exato) == 1:
        return exato[0], None
    achados = df[df["time_busca"].str.contains(alvo, regex=False)]
    times = achados["time"].unique()
    if len(times) == 0:
        return None, f"Time '{texto}' não encontrado."
    if len(times) > 1:
        opcoes = _listar_opcoes(achados.drop_duplicates("time"), ["time", "liga"])
        return None, f"Mais de um time corresponde a '{texto}'. Informe um destes:\n{opcoes}"
    return times[0], None


@tool
def top_jogadores(
    metrica: str,
    n: int = 5,
    time: str = "",
    liga: str = "",
    minimo_90s: float = MINIMO_90S_PADRAO,
) -> str:
    """Ranking de jogadores por uma métrica (ex: gols, assist, xg, minutos, amarelos,
    ou por 90 min: gols_90, assist_90, xg_90). Filtros opcionais por time e liga
    (sem acento, maiúscula ou nome completo). Rankings por 90 min exigem um mínimo de
    jogos de 90 minutos (minimo_90s, padrão 5). Métrica inválida devolve a lista aceita."""
    df = carregar_jogadores()
    aceitas = metricas_disponiveis(df)
    chave = normalizar(metrica).replace(" ", "_")
    if chave not in aceitas:
        return f"Métrica inválida: '{metrica}'. Métricas aceitas: {', '.join(aceitas)}"

    base, filtros = df, []
    if time:
        nome_time, erro = _resolver_time(df, time)
        if erro:
            return erro
        base, filtros = base[base["time"] == nome_time], filtros + [nome_time]
    if liga:
        base = base[base["liga_busca"].str.contains(normalizar(liga), regex=False)]
        if base.empty:
            return f"Liga '{liga}' não encontrada. Ligas: {', '.join(sorted(df['liga'].unique()))}"
        filtros.append(", ".join(sorted(base["liga"].unique())))

    por_90 = chave.endswith("_90")
    if por_90:
        base = base[base["noventas"] >= minimo_90s]
        filtros.append(f"mínimo de {minimo_90s:g} jogos de 90 min")
    if base.empty:
        return "Nenhum jogador atende aos filtros."

    n = max(1, min(int(n), LIMITE_RANKING))
    topo = base.sort_values([chave, "jogador"], ascending=[False, True]).head(n)
    colunas = ["jogador", "time", "liga"] + (["noventas"] if por_90 else []) + [chave]
    titulo = f"Top {len(topo)} por {chave}" + (f" ({'; '.join(filtros)})" if filtros else "")
    saida = f"{titulo}\n{topo[colunas].to_string(index=False)}"
    if (topo["posicao"] == "GK").any():
        saida += f"\n{AVISO_GOLEIRO}"
    return saida


def _resolver_jogador(df: pd.DataFrame, nome: str, time: str = ""):
    """Devolve (linha, None) ou (None, mensagem).

    Escolhe sozinho só quando há exatamente uma linha com nome IGUAL ao texto, ou, sem nenhuma
    igual, exatamente uma que o contenha. Do contrário devolve as opções.
    """
    alvo = normalizar(nome)
    if not alvo:
        return None, "Informe o nome do jogador."
    base = df
    if time:
        base = base[base["time_busca"].str.contains(normalizar(time), regex=False)]
    exatos = base[base["jogador_busca"] == alvo]
    if len(exatos) == 1:
        return exatos.iloc[0], None
    achados = exatos if len(exatos) > 1 else base[base["jogador_busca"].str.contains(alvo, regex=False)]
    if achados.empty:
        return None, "Jogador não encontrado."
    if len(achados) == 1:
        return achados.iloc[0], None
    return None, (
        f"Mais de um jogador corresponde a '{nome}'. Peça ao usuário para escolher o time "
        f"(ou a liga) e repita a chamada informando o time:\n"
        f"{_listar_opcoes(achados, ['jogador', 'time', 'liga'])}"
    )


@tool
def perfil_jogador(nome: str, time: str = "") -> str:
    """Estatísticas de um jogador (jogos, minutos, gols, assistências, xG, xAG, cartões e
    gols/assistências por 90 min). Busca sem acento ou maiúscula, aceita parte do nome.
    Se houver mais de um jogador, devolve as opções; repita a chamada informando o time."""
    j, erro = _resolver_jogador(carregar_jogadores(), nome, time)
    if erro:
        return erro
    linhas = [
        f"{j['jogador']} ({j['time']}, {j['liga']}), {j['posicao']}, {j['idade']} anos",
        f"Jogos: {j['jogos']} ({j['titular']} como titular) | Minutos: {j['minutos']} ({j['noventas']} jogos de 90 min)",
        f"Gols: {j['gols']} ({j['gols_90']}/90) | Assistências: {j['assist']} ({j['assist_90']}/90)",
        f"xG: {j['xg']} | xAG: {j['xag']}",
        f"Cartões amarelos: {j['amarelos']} | vermelhos: {j['vermelhos']}",
    ]
    if j["noventas"] < MINIMO_90S_PADRAO:
        linhas.append(f"Atenção: menos de {MINIMO_90S_PADRAO:g} jogos de 90 min; médias por 90 podem enganar.")
    if "GK" in j["posicao"].split(","):
        linhas.append(AVISO_GOLEIRO)
    return "\n".join(linhas)


@tool
def comparar_jogadores(nome_a: str, nome_b: str, time_a: str = "", time_b: str = "") -> str:
    """Compara dois jogadores lado a lado (jogos, minutos, gols, assistências, xG, xAG, por 90 min,
    cartões e progressão). Se um nome for ambíguo, devolve as opções; repita informando o time."""
    df = carregar_jogadores()
    a, erro = _resolver_jogador(df, nome_a, time_a)
    if erro:
        return erro
    b, erro = _resolver_jogador(df, nome_b, time_b)
    if erro:
        return erro
    if a.name == b.name:
        return f"Os dois nomes apontam para o mesmo jogador ({a['jogador']}, {a['time']}). Informe dois jogadores diferentes."

    campos = [
        ("posição", "posicao"), ("idade", "idade"), ("jogos", "jogos"), ("minutos", "minutos"),
        ("gols", "gols"), ("assistências", "assist"), ("gols/90", "gols_90"), ("assist/90", "assist_90"),
        ("xG", "xg"), ("xAG", "xag"), ("xG/90", "xg_90"), ("xAG/90", "xag_90"),
        ("amarelos", "amarelos"), ("vermelhos", "vermelhos"),
        ("conduções progressivas", "conducoes_progressivas"),
        ("passes progressivos", "passes_progressivos"),
        ("recepções progressivas", "recepcoes_progressivas"),
    ]
    campos = [(rotulo, c) for rotulo, c in campos if c in df.columns]
    rotulo_a, rotulo_b = f"{a['jogador']} ({a['time']})", f"{b['jogador']} ({b['time']})"
    tabela = pd.DataFrame(
        {rotulo_a: [str(a[c]) for _, c in campos], rotulo_b: [str(b[c]) for _, c in campos]},
        index=[rotulo for rotulo, _ in campos],
    )
    saida = [tabela.to_string()]
    for j in (a, b):
        if j["noventas"] < MINIMO_90S_PADRAO:
            saida.append(f"Atenção: {j['jogador']} tem menos de {MINIMO_90S_PADRAO:g} jogos de 90 min; médias por 90 podem enganar.")
    if any("GK" in j["posicao"].split(",") for j in (a, b)):
        saida.append(AVISO_GOLEIRO)
    return "\n".join(saida)


@tool
def resumo_time(time: str) -> str:
    """Resumo de um time na temporada: gols, assistências, xG, cartões, idade média e os principais
    jogadores. Aceita nome sem acento ou parcial; se for ambíguo, devolve as opções."""
    df = carregar_jogadores()
    if not time.strip():
        return "Informe o time."
    nome, erro = _resolver_time(df, time)
    if erro:
        return erro
    t = df[df["time"] == nome]
    idade_media = (t["idade"] * t["minutos"]).sum() / t["minutos"].sum()
    linhas = [
        f"{nome} ({t['liga'].iloc[0]}): {len(t)} jogadores no dataset",
        f"Gols: {t['gols'].sum()} | Assistências: {t['assist'].sum()} | Pênaltis: {t['penaltis'].sum()} de {t['penaltis_tentados'].sum()}",
        f"xG: {t['xg'].sum():.1f} | xAG: {t['xag'].sum():.1f}",
        f"Cartões amarelos: {t['amarelos'].sum()} | vermelhos: {t['vermelhos'].sum()}",
        f"Idade média (ponderada por minutos): {idade_media:.1f}",
    ]
    for rotulo, chave in (("Artilheiros", "gols"), ("Mais assistências", "assist")):
        topo = t.sort_values([chave, "jogador"], ascending=[False, True]).head(3)
        topo = topo[topo[chave] > 0]
        if not topo.empty:
            linhas.append(f"{rotulo}: " + ", ".join(f"{r['jogador']} ({r[chave]})" for _, r in topo.iterrows()))
    linhas.append(
        "Obs.: os números somam só o que os jogadores fizeram por este time (gols contra e gols "
        "sofridos não estão no dataset)."
    )
    return "\n".join(linhas)


@tool
def ranking_times(metrica: str, n: int = 5, liga: str = "") -> str:
    """Ranking de times pela soma de uma métrica dos jogadores (ex: gols, assist, xg, amarelos,
    vermelhos). Filtro opcional por liga. Não aceita métricas por 90 min. Métrica inválida
    devolve a lista aceita."""
    df = carregar_jogadores()
    aceitas = [m for m in METRICAS_TIME if m in df.columns]
    chave = normalizar(metrica).replace(" ", "_")
    if chave not in aceitas:
        return f"Métrica inválida para times: '{metrica}'. Métricas aceitas: {', '.join(aceitas)}"

    base, filtro = df, ""
    if liga:
        base = base[base["liga_busca"].str.contains(normalizar(liga), regex=False)]
        if base.empty:
            return f"Liga '{liga}' não encontrada. Ligas: {', '.join(sorted(df['liga'].unique()))}"
        filtro = f" ({', '.join(sorted(base['liga'].unique()))})"

    por_time = base.groupby(["time", "liga"], as_index=False)[chave].sum()
    por_time[chave] = por_time[chave].round(1)
    n = max(1, min(int(n), LIMITE_RANKING))
    topo = por_time.sort_values([chave, "time"], ascending=[False, True]).head(n)
    return f"Top {len(topo)} times por {chave}{filtro}\n{topo.to_string(index=False)}"


def escolher_provedor() -> str:
    """LLM_PROVIDER (gemini ou openai) manda. Sem ele, usa o Gemini se houver GOOGLE_API_KEY."""
    escolhido = os.getenv("LLM_PROVIDER", "").strip().lower()
    if escolhido in ("gemini", "openai"):
        return escolhido
    if escolhido:
        raise ValueError(f"LLM_PROVIDER inválido: '{escolhido}'. Use 'gemini' ou 'openai'.")
    return "gemini" if os.getenv("GOOGLE_API_KEY") else "openai"


def criar_embeddings(provedor: str):
    if provedor == "gemini":
        return GoogleGenerativeAIEmbeddings(model=MODELO_EMBEDDING_GEMINI)
    return OpenAIEmbeddings(model="text-embedding-3-small")


def modelo_padrao() -> tuple[str, str]:
    """(provedor, modelo) usado quando o usuário ainda não escolheu."""
    provedor = escolher_provedor()
    return provedor, (MODELO_GEMINI if provedor == "gemini" else MODELO_OPENAI)


def modelos_disponiveis() -> list[tuple[str, str]]:
    """Modelos que podem ser escolhidos: só dos provedores que têm chave no .env."""
    chaves = {"gemini": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY"}
    itens = [(prov, m) for prov, lista in MODELOS.items() if os.getenv(chaves[prov]) for m, _ in lista]
    padrao = modelo_padrao()
    if os.getenv(chaves[padrao[0]]) and padrao not in itens:  # GEMINI_MODEL personalizado
        itens.insert(0, padrao)
    return itens


def criar_llm(provedor: str, modelo: str | None = None):
    if provedor == "gemini":
        return ChatGoogleGenerativeAI(model=modelo or MODELO_GEMINI)
    return ChatOpenAI(model=modelo or MODELO_OPENAI)


def _com_tentativas(acao, tentativas: int = 6, espera: int = 30):
    """Repete só quando o limite de requisições do plano é atingido (429)."""
    for i in range(tentativas):
        try:
            return acao()
        except Exception as e:
            limite = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
            if not limite or i == tentativas - 1:
                raise
            print(f"Limite de requisições atingido; tentando de novo em {espera}s...")
            time.sleep(espera)


def _indexar_regras(emb, pasta: str):
    # pdf
    docs = PyPDFLoader(PDF_REGRAS).load()
    # chunks
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100).split_documents(docs)
    # vetor, em lotes; se falhar, não deixa um índice pela metade
    vs = Chroma(persist_directory=pasta, embedding_function=emb)
    try:
        for i in range(0, len(chunks), TAMANHO_LOTE_INDEXACAO):
            lote = chunks[i:i + TAMANHO_LOTE_INDEXACAO]
            _com_tentativas(lambda: vs.add_documents(lote))
            print(f"Indexando regras: {min(i + len(lote), len(chunks))}/{len(chunks)}")
    except Exception:
        shutil.rmtree(pasta, ignore_errors=True)
        raise
    return vs


def criar_retriever(provedor: str):
    emb = criar_embeddings(provedor)
    pasta = os.path.join(PASTA_VETOR, provedor)
    # reaproveita
    if os.path.exists(pasta):
        vs = Chroma(persist_directory=pasta, embedding_function=emb)
    else:
        vs = _indexar_regras(emb, pasta)
    return vs.as_retriever(search_kwargs={"k": 3})


def criar_agente(provedor: str | None = None, modelo: str | None = None):
    provedor = provedor or escolher_provedor()
    retriever = criar_retriever(provedor)

    @tool
    def consultar_regras(pergunta: str) -> str:
        """Responde dúvidas sobre as regras do futebol."""
        docs = retriever.invoke(pergunta)
        return "\n\n".join(d.page_content for d in docs)

    ferramentas = [consultar_regras]

    # dados (só se o csv existir)
    if os.path.exists(CSV_JOGADORES):
        ferramentas += [top_jogadores, perfil_jogador, comparar_jogadores, resumo_time, ranking_times]

    llm = criar_llm(provedor, modelo)
    return create_react_agent(
        llm,
        tools=ferramentas,
        prompt=PROMPT_AGENTE,
    )
