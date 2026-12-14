import os
import unicodedata
from functools import lru_cache

import pandas as pd
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langgraph.prebuilt import create_react_agent

# chave
load_dotenv()

PASTA_VETOR = "chroma_regras"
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


def criar_retriever():
    emb = OpenAIEmbeddings(model="text-embedding-3-small")
    # reaproveita
    if os.path.exists(PASTA_VETOR):
        vs = Chroma(persist_directory=PASTA_VETOR, embedding_function=emb)
    else:
        # pdf
        docs = PyPDFLoader(PDF_REGRAS).load()
        # chunks
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=100
        ).split_documents(docs)
        # vetor
        vs = Chroma.from_documents(chunks, emb, persist_directory=PASTA_VETOR)
    return vs.as_retriever(search_kwargs={"k": 3})


def criar_agente():
    retriever = criar_retriever()

    @tool
    def consultar_regras(pergunta: str) -> str:
        """Responde dúvidas sobre as regras do futebol."""
        docs = retriever.invoke(pergunta)
        return "\n\n".join(d.page_content for d in docs)

    ferramentas = [consultar_regras]

    # dados (só se o csv existir)
    if os.path.exists(CSV_JOGADORES):
        df = pd.read_csv(CSV_JOGADORES)

        # AJUSTAR: nomes das colunas abaixo conforme o csv do Kaggle
        @tool
        def top_jogadores(metrica: str, n: int = 5, time: str = "") -> str:
            """Ranking de jogadores por uma métrica (ex: gols, assist). Filtro opcional por time."""
            # filtro
            base = df[df["time"] == time] if time else df
            if metrica not in base.columns:
                return f"Métrica inválida. Colunas: {list(base.columns)}"
            # ranking
            return base.nlargest(n, metrica)[["jogador", "time", metrica]].to_string(index=False)

        @tool
        def perfil_jogador(nome: str) -> str:
            """Estatísticas de um jogador, com gols e assistências por 90 minutos."""
            # busca
            j = df[df["jogador"].str.contains(nome, case=False, na=False)]
            if j.empty:
                return "Jogador não encontrado."
            j = j.iloc[0]
            # por 90
            p90 = lambda c: round(j[c] / j["minutos"] * 90, 2)
            return (f"{j['jogador']} ({j['time']}): {j['gols']} gols, {j['assist']} assist, "
                    f"{p90('gols')} gols/90, {p90('assist')} assist/90")

        ferramentas += [top_jogadores, perfil_jogador]

    llm = ChatOpenAI(model="gpt-4o-mini")
    return create_react_agent(
        llm,
        tools=ferramentas,
        prompt=("Você é um analista de futebol. Use as ferramentas. "
                "Nunca invente números. Se não houver dado, diga que não encontrou."),
    )
