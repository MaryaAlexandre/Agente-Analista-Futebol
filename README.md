# ⚽ Agente Analista de Futebol

Agente de IA que responde dúvidas sobre as regras do futebol (RAG) e analisa times, métricas e desempenho de jogadores, com interface em Streamlit.

Este projeto é uma evolução do [agente-de-regras-de-futebol](https://github.com/lauraDamacenoAlmeida/agente-de-regras-de-futebol), de Laura Damaceno de Almeida (licença MIT). O notebook original foi mantido em `agente_futebol.ipynb`.

## O que mudou em relação ao original

- A cadeia fixa `RetrievalQA` virou um **agente com ferramentas**: o modelo decide se consulta as regras (RAG) ou os dados de jogadores.
- Estatísticas ficam em **tabela (pandas)**, não em embeddings: os números são calculados por ferramentas, nunca pelo modelo.
- Interface de chat em **Streamlit**.

## Estrutura

```
├── app.py                   interface Streamlit
├── agente.py                RAG de regras + ferramentas de dados
├── agente_futebol.ipynb     notebook original (referência)
├── data/
│   ├── Regras_do_Jogo_2023_24.pdf
│   └── jogadores.csv        dataset do Kaggle (não versionado, veja abaixo)
├── tests/test_ferramentas.py  testes das ferramentas (pytest, sem OpenAI)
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
5. (Para análise de jogadores) baixe o dataset abaixo e salve como `data/jogadores.csv`. Sem o CSV, o agente responde só sobre regras.
6. Rode:

```bash
streamlit run app.py
```

## Dados de jogadores

- **Dataset:** 2023-2024 Big 5 European Soccer Player Statistics
- **Autor:** mamounkabbaj (Kaggle)
- **Link:** https://www.kaggle.com/datasets/mamounkabbaj/2023-2024-big-5-european-soccer-player-statistics

O CSV **não é versionado** (está no `.gitignore`): baixe do link acima e salve em `data/jogadores.csv`. O arquivo original não é alterado; o tratamento (cabeçalhos repetidos, tipos, prefixos de país e liga, posições) é feito na carga, em `carregar_jogadores()`, e o mapeamento de colunas fica no topo do `agente.py`.

## Ferramentas

| Ferramenta | O que faz |
|---|---|
| `consultar_regras` | Responde dúvidas sobre as regras (RAG sobre o PDF) |
| `top_jogadores` | Ranking de jogadores por métrica, com filtro de time e liga. Rankings por 90 min exigem mínimo de jogos de 90 min (padrão 5) |
| `perfil_jogador` | Estatísticas de um jogador |
| `comparar_jogadores` | Dois jogadores lado a lado |
| `resumo_time` | Totais de um time e principais jogadores |
| `ranking_times` | Ranking de times pela soma de uma métrica |

A busca por jogador e time ignora acento e maiúscula e aceita parte do nome. Se o nome pedido for igual a uma única linha, ela é escolhida. Se houver mais de uma, a ferramenta devolve as opções (jogador, time, liga) e o agente pede ao usuário que escolha.

## Limitações dos dados

- **Transferências:** jogador que mudou de time na temporada aparece em **duas linhas**, uma por time, com números separados. Nada é somado entre as linhas; é preciso informar o time.
- **Sem estatísticas defensivas:** o dataset não tem desarmes, interceptações, passes, defesas nem gols sofridos. Há gols, assistências, xG/xAG, progressão, cartões e tempo de jogo.
- **Goleiros:** além de tempo de jogo e cartões, não há dados úteis de goleiro.
- **Times:** os totais são a soma do que os jogadores fizeram por aquele time. Gols contra e gols sofridos não estão no dataset, então a soma pode ficar abaixo do total oficial.
- **Por 90 minutos:** amostras pequenas distorcem a média; por isso o mínimo de 5 jogos de 90 min nos rankings.
- **Escopo:** uma temporada (2023-24) e as cinco grandes ligas. Países aparecem só como código de três letras e os nomes de times seguem o dataset (por exemplo, `Paris S-G`, `Manchester Utd`).

## Testes

```bash
pytest
```

Não chamam a OpenAI. Os testes que dependem do CSV são pulados se `data/jogadores.csv` não existir.

## Aviso

Projeto de estudo. As respostas sobre regras não substituem os regulamentos oficiais, e os números dependem da qualidade do dataset usado.
