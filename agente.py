import os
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
