# QQQ — GEX · DEX · Vanna (Streamlit)

App que replica os cálculos da planilha **grafico QQQ**: você importa a cadeia
de opções do mesmo jeito que cola na planilha (até a coluna V) e ele devolve
os gráficos de **GEX**, **DEX** e **Vanna (VEX)** por strike, com cartões de
spot, Call Wall, Put Wall, Net DEX e Net VEX.

## Formato dos dados (igual à planilha)

Cole o texto (Ctrl+V) ou envie CSV/XLSX com esta estrutura:

| Linha | Conteúdo |
|---|---|
| 1 | Nome do ativo / Last (opcional) |
| 2 | Data e **spot do QQQ na coluna B** (opcional; dá para ajustar no app) |
| 3 | Cabeçalhos: `Expiration Date`, calls (Last Sale, Net, Bid, Ask, Volume, IV, Delta, Gamma, Open Interest), `Strike`, puts (mesmas colunas) |
| 4+ | Um strike por linha: calls nas colunas A:K, **Strike na coluna L**, puts em M:V |

As colunas são lidas pela **posição** (A:V), não pelo nome do cabeçalho.

Aceita separador tab (colar do Excel/planilha), `;` ou `,`, e decimal com
vírgula ou ponto. Milhares como `41.919.749` ou `1,234,567` também são lidos.
Ambiguidade: `1,234` (uma vírgula, três dígitos) é lido como decimal (1,234).
Também aceita colar só o cabeçalho + dados, ou só os dados.

O arquivo `dados_exemplo.csv` (opcional, na mesma pasta do `app.py`) alimenta o
botão **Usar dados de exemplo**. Se não existir, o app mostra um aviso.

## Tratamento dos dados

- Strikes são ordenados do menor para o maior antes dos cálculos.
- **IV em percentual:** se a IV máxima dos dados for maior que 1,5, as colunas
  de IV são divididas por 100 (heurística: IV acima de 150% em decimal é
  improvável para o QQQ). Se o seu dado fugir disso, o Vanna sai com escala errada.
- Strikes repetidos (mais de um vencimento) geram um aviso; o app não separa
  por vencimento.

## Cálculos

- `GEX = Gamma_call·OI_call·Volume_call·100·spot²·0,01 − Gamma_put·OI_put·Volume_put·100·spot²·0,01`
- `DEX = Delta_call·OI_call·Volume_call·100 + Delta_put·OI_put·Volume_put·100`
- `Vanna = −pdf(d1)·(d1 − IV)/IV · OI`, com `d1` obtido invertendo o delta
  (`NORM.S.INV`); `VEX = Vanna_call − Vanna_put`. O gráfico exclui strikes com IV = 0.
- **Net DEX, Net VEX e Net GEX:** soma de todos os strikes importados.
- **Call Wall / Put Wall:** strike do maior / menor **GEX líquido**.
  Diferença em relação à planilha: ela retorna o strike da linha seguinte
  (`INDEX(L5:L250, MATCH(..., Y4:Y250, 0))`), um deslocamento de uma linha que o
  app não reproduz. Na planilha, o equivalente correto seria `INDEX(L4:L250, ...)`.

### Limitações conhecidas

- **Vanna sem √T:** o d2 de Black-Scholes é `d1 − σ√T`, mas a fórmula usa
  `(d1 − IV)`. Só coincide com o correto se T = 1 ano; em vencimentos curtos a
  escala do Vanna fica distorcida.
- **GEX multiplica OI por Volume.** O GEX usual é `gamma·OI·100·spot²·0,01`, sem
  volume. Mantido porque é a convenção da planilha.
- **Wall pelo GEX líquido**, e não pelo maior GEX de calls (ou OI) e de puts,
  que é a definição mais comum.

## Rodar local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Subir no GitHub

1. Crie um repositório novo no GitHub (ex.: `grafico-qqq-streamlit`), sem README inicial.
2. Nesta pasta, rode (troque `SEU_USUARIO`):

```bash
git init
git add .
git commit -m "App QQQ GEX DEX Vanna"
git remote add origin https://github.com/SEU_USUARIO/grafico-qqq-streamlit.git
git branch -M main
git push -u origin main
```

(Se a pasta já for um repositório, pule o `git init`.) Inclua no commit o
`app.py`, o `requirements.txt` e, se quiser o botão de exemplo, o `dados_exemplo.csv`.

## Publicar no Streamlit Community Cloud

1. Acesse https://share.streamlit.io e entre com sua conta do GitHub.
2. Crie um novo app a partir do repositório do GitHub.
3. Repository: `SEU_USUARIO/grafico-qqq-streamlit` · Branch: `main` · Main file path: `app.py`.
4. Clique em **Deploy**. O `requirements.txt` é instalado automaticamente.
5. Depois, cada `git push` atualiza o app publicado.

Os nomes exatos dos botões do site podem ter mudado; confira a documentação do Streamlit.
