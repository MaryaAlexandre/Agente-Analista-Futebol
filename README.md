# ⚽ Agente Analista de Futebol

Agente de IA que responde dúvidas sobre as regras do futebol (RAG) e analisa times, métricas e desempenho de jogadores, com interface em Streamlit.

Este projeto é uma evolução do [agente-de-regras-de-futebol](https://github.com/lauraDamacenoAlmeida/agente-de-regras-de-futebol), de Laura Damaceno de Almeida (licença MIT). O notebook original foi mantido em `agente_futebol.ipynb`.

## O que mudou em relação ao original

- A cadeia fixa `RetrievalQA` virou um **agente com ferramentas**: o modelo decide se consulta as regras (RAG) ou os dados de jogadores.
- Estatísticas ficam em **tabela (pandas)**, não em embeddings, para o modelo não errar contas e rankings.
- Interface de chat em **Streamlit**.

## Estrutura

```
├── app.py                   interface Streamlit
├── agente.py                RAG de regras + ferramentas de dados
├── agente_futebol.ipynb     notebook original (referência)
├── data/
│   ├── Regras_do_Jogo_2023_24.pdf
│   └── jogadores.csv        dataset do Kaggle (você adiciona)
├── requirements.txt
└── .env                     sua chave (não vai para o GitHub)
```

## Como rodar

1. Clone o repositório e entre na pasta.
2. Crie e ative o ambiente virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

3. Instale as dependências:

```bash
pip install -r requirements.txt
```

4. Copie `.env.example` para `.env` e coloque sua chave da OpenAI.
5. (Para análise de jogadores) baixe um dataset do Kaggle e salve como `data/jogadores.csv`. Ajuste os nomes das colunas nas ferramentas em `agente.py`. Sem o CSV, o agente responde só sobre regras.
6. Rode:

```bash
streamlit run app.py
```

## Aviso

Projeto de estudo. As respostas sobre regras não substituem os regulamentos oficiais, e os números dependem da qualidade do dataset usado.
