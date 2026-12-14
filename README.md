# ⚽ Agente Analista de Futebol

Agente de IA que conversa em português e responde dois tipos de pergunta:

- **Regras do futebol**, com base no PDF oficial *Regras do Jogo 2023/24* (RAG).
- **Times, métricas e desempenho de jogadores**, com base em estatísticas da temporada 2023-24 das cinco grandes ligas europeias.

Os números de jogadores e times são calculados por ferramentas em pandas, **nunca pelo modelo**. A interface é um chat em Streamlit.

## Índice

- [Exemplos de perguntas](#exemplos-de-perguntas)
- [Como funciona](#como-funciona)
- [Como rodar](#como-rodar)
- [Dados de jogadores](#dados-de-jogadores)
- [Ferramentas do agente](#ferramentas-do-agente)
- [Limitações dos dados](#limitações-dos-dados)
- [Testes](#testes)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Créditos e licença](#créditos-e-licença)

## Exemplos de perguntas

| Pergunta | O que acontece |
|---|---|
| "O que é impedimento?" | Consulta as regras (RAG sobre o PDF) |
| "Quem foi o artilheiro da temporada?" | Ranking de jogadores por gols |
| "Top 5 em assistências por 90 minutos na La Liga" | Ranking por 90 min, só com quem jogou ao menos 5 jogos de 90 min |
| "Compare Haaland e Mbappé" | Tabela lado a lado dos dois jogadores |
| "Como foi o Barcelona na temporada?" | Resumo do time: gols, assistências, xG, cartões e destaques |
| "Qual time fez mais gols na Serie A?" | Ranking de times |
| "Me mostra o perfil do Silva" | Há vários jogadores com esse nome: o agente lista as opções e pede que você escolha o time |
| "Quantas defesas o Donnarumma fez?" | O agente avisa que o dataset não tem defesas nem gols sofridos |

## Como funciona

```
Você ─► Streamlit (app.py) ─► Agente (agente.py, LangGraph + gpt-4o-mini)
                                   │
                  ┌────────────────┴─────────────────┐
                  ▼                                  ▼
          consultar_regras                  ferramentas de dados
       (RAG: PDF → Chroma → trechos)     (pandas sobre data/jogadores.csv)
```

- O **modelo decide qual ferramenta chamar**, mas só repassa o que a ferramenta devolveu. Se o dado não existe, ele diz que não encontrou.
- As **regras** ficam em um banco vetorial (Chroma, embeddings `text-embedding-3-small`), criado na primeira execução em `chroma_regras/` e reaproveitado depois.
- As **estatísticas** ficam em tabela (pandas), não em embeddings, para que contas e rankings sejam exatos.
- Se `data/jogadores.csv` não existir, o agente funciona só com as regras.

## Como rodar

**Pré-requisitos:** Python 3, git e uma chave da API da OpenAI.

1. Clone o repositório e entre na pasta:

   ```bash
   git clone https://github.com/MaryaAlexandre/Agente-Analista-Futebol.git
   cd Agente-Analista-Futebol
   ```

2. Crie e ative o ambiente virtual:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```

3. Instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```

4. Crie o `.env` com a sua chave (ele não vai para o GitHub):

   ```bash
   cp .env.example .env
   ```

   Abra o `.env` e troque `sua_chave_aqui` pela sua chave da OpenAI.

5. Baixe o dataset de jogadores e salve em `data/jogadores.csv` (veja [Dados de jogadores](#dados-de-jogadores)). Este passo é opcional: sem o CSV, o agente responde só sobre regras.

6. Inicie a interface:

   ```bash
   streamlit run app.py
   ```

   O Streamlit mostra o endereço no terminal, normalmente `http://localhost:8501`.

## Dados de jogadores

- **Dataset:** 2023-2024 Big 5 European Soccer Player Statistics
- **Autor:** mamounkabbaj (Kaggle)
- **Link:** https://www.kaggle.com/datasets/mamounkabbaj/2023-2024-big-5-european-soccer-player-statistics

O CSV **não é versionado** (está no `.gitignore`). Baixe pelo link acima e salve como `data/jogadores.csv`. Antes de redistribuir o arquivo, confira a licença na página do dataset.

**Tratamento na carga.** O arquivo original não é alterado. A função `carregar_jogadores()` (com cache) faz, nesta ordem:

1. remove as linhas de cabeçalho repetidas no meio do CSV;
2. converte as colunas numéricas;
3. tira o prefixo de país de `Nation` e `Competition` (por exemplo, `it Serie A` vira `Serie A`);
4. ordena os tokens de `Position`, para `MF,FW` e `FW,MF` serem iguais;
5. cria colunas auxiliares sem acento e em minúsculas, usadas só na busca.

O mapeamento entre os nomes internos (`jogador`, `time`, `gols`...) e as colunas do CSV fica no topo do `agente.py`, em `MAPA_COLUNAS`.

## Ferramentas do agente

| Ferramenta | O que faz |
|---|---|
| `consultar_regras` | Responde dúvidas sobre as regras (RAG sobre o PDF) |
| `top_jogadores` | Ranking de jogadores por métrica, com filtro opcional de time e liga |
| `perfil_jogador` | Estatísticas de um jogador |
| `comparar_jogadores` | Dois jogadores lado a lado |
| `resumo_time` | Totais de um time e principais jogadores |
| `ranking_times` | Ranking de times pela soma de uma métrica |

### Como a busca funciona

- Jogador e time são buscados **sem acento e sem diferença de maiúscula**, e aceitam parte do nome (`atletico` encontra `Atlético Madrid`).
- Se existe **exatamente uma linha com nome igual** ao digitado, ela é escolhida.
- Se não há nome igual e só uma linha contém o texto, ela também é escolhida.
- Em qualquer outro caso (nomes repetidos, ou vários que contêm o texto), a ferramenta devolve as **opções** (jogador, time, liga) e o agente pede ao usuário que escolha o time ou a liga. Ele nunca escolhe sozinho.
- Time com nome ambíguo (por exemplo, `manchester`) segue a mesma regra.

### Regras dos rankings

- **Por 90 minutos:** só entra quem jogou um mínimo de jogos de 90 min (padrão **5**, configurável no parâmetro `minimo_90s`). Isso evita que quem jogou poucos minutos lidere o ranking.
- **Tamanho:** no máximo 25 linhas por ranking.
- **Métrica inválida:** a ferramenta devolve a lista de métricas aceitas.
- **Goleiros (GK):** a resposta traz um aviso de que o dataset não tem defesas nem gols sofridos.
- **Times:** só aceitam métricas que podem ser somadas (as por 90 min ficam de fora).

### Métricas disponíveis

| Grupo | Nomes internos |
|---|---|
| Jogador | `idade`, `jogos`, `titular`, `minutos`, `noventas` |
| Ataque | `gols`, `assist`, `gols_assist`, `gols_sem_penalti`, `penaltis`, `penaltis_tentados` |
| Esperado | `xg`, `npxg`, `xag`, `npxg_xag` |
| Disciplina | `amarelos`, `vermelhos` |
| Progressão | `conducoes_progressivas`, `passes_progressivos`, `recepcoes_progressivas` |
| Por 90 min | `gols_90`, `assist_90`, `gols_assist_90`, `gols_sem_penalti_90`, `gols_assist_sem_penalti_90`, `xg_90`, `xag_90`, `xg_xag_90`, `npxg_90`, `npxg_xag_90` |

## Limitações dos dados

- **Transferências:** jogador que mudou de time na temporada aparece em **duas linhas**, uma por time, com números separados. Nada é somado entre as linhas, e é preciso informar o time para escolher uma.
- **Sem estatísticas defensivas:** o dataset não tem desarmes, interceptações, passes, defesas nem gols sofridos. Há gols, assistências, xG/xAG, progressão, cartões e tempo de jogo.
- **Goleiros:** além de tempo de jogo e cartões, não há dados úteis de goleiro.
- **Times:** os totais são a soma do que os jogadores fizeram por aquele time. Gols contra e gols sofridos não estão no dataset, então a soma pode ficar abaixo do total oficial.
- **Por 90 minutos:** amostras pequenas distorcem a média, por isso o mínimo de 5 jogos de 90 min nos rankings.
- **Escopo:** uma temporada (2023-24) e as cinco grandes ligas. Países aparecem só como código de três letras, e os nomes de times seguem o dataset (por exemplo, `Paris S-G`, `Manchester Utd`).

## Testes

```bash
pytest
```

Os testes cobrem a carga do CSV, as buscas, os rankings, os avisos e o registro das ferramentas no agente. **Não chamam a OpenAI.** Os que dependem do CSV são pulados se `data/jogadores.csv` não existir.

## Estrutura do projeto

```
├── app.py                      interface Streamlit
├── agente.py                   mapeamento de colunas, carga do CSV, ferramentas e agente
├── agente_futebol.ipynb        notebook original (referência)
├── data/
│   ├── Regras_do_Jogo_2023_24.pdf
│   └── jogadores.csv           dataset do Kaggle (não versionado)
├── tests/
│   └── test_ferramentas.py     testes das ferramentas (pytest)
├── pytest.ini
├── requirements.txt
├── .env.example                modelo do .env (a chave real fica só no seu .env)
└── LICENSE
```

Não vão para o GitHub: `.env`, `.venv/`, `chroma_regras/` e `data/jogadores.csv`.

## Créditos e licença

Este projeto é uma evolução do [agente-de-regras-de-futebol](https://github.com/lauraDamacenoAlmeida/agente-de-regras-de-futebol), de Laura Damaceno de Almeida, sob licença MIT (veja `LICENSE`). O notebook original foi mantido em `agente_futebol.ipynb`.

O que mudou em relação ao original:

- A cadeia fixa `RetrievalQA` virou um **agente com ferramentas**: o modelo decide se consulta as regras (RAG) ou os dados de jogadores.
- As estatísticas passaram para **tabela (pandas)**, com números calculados por ferramentas.
- Entrou uma **interface de chat em Streamlit**.

## Aviso

Projeto de estudo. As respostas sobre regras não substituem os regulamentos oficiais, e os números dependem da qualidade do dataset usado.
