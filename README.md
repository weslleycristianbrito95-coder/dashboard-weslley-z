# Options Sentiment — SPY + QQQ (referência: SPY)

## Instalação

Requer Python 3.10+. Testado com Streamlit 1.68, pandas 3.0 e yfinance 1.8 (dados do Yahoo simulados; **não** testado contra o Yahoo real).

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Como usar

1. Abra o dashboard no navegador.
2. Na barra lateral, escolha quantos vencimentos consultar.
3. Clique em **Coletar agora** para a primeira coleta.
4. **Deixe uma aba do navegador aberta**: a atualização automática (5 min) é disparada pelo navegador (`streamlit-autorefresh`), não por um agendador no servidor. Sem aba aberta, nada é coletado.
5. Por padrão a coleta automática só ocorre seg–sex 09:30–16:00 (NY). Feriados da bolsa não são tratados.
6. O banco `market_data.sqlite` é criado na mesma pasta. Cada coleta grava a cadeia bruta (`option_snapshots`) e um resumo (`snapshot_summary`); o painel lê o resumo, então continua rápido com histórico grande. Bancos criados pela versão anterior são migrados automaticamente (resumo gerado a partir do bruto).

## Dados e limitações importantes

- SPY e QQQ: cadeias via `yfinance`. Referência de retornos: SPY (Yahoo), diário ajustado por dividendos e intradiário de 5 min só da sessão regular (sem sessão noturna).
- Os dados de referência ficam nas tabelas `ref_daily` e `ref_intraday`. Tabelas `es_*` de versões anteriores não são lidas, para não misturar ES com SPY.
- Yahoo pode atrasar, limitar consultas ou retornar campos incompletos.
- O histórico começa quando o dashboard passa a coletar; não há reconstrução retroativa.
- Volume e open interest não identificam agressor nem abertura/fechamento. O delta × volume não é fluxo direcional observado.
- Greeks: Black–Scholes europeu, **sem dividendos**, com T medido a partir do horário da coleta. Contratos com IV fora de [0,5%; 500%] ficam sem Greeks (o Yahoo usa ~0,00001 como "sem IV").
- GEX é proxy baseado em OI e gamma (calls − puts), sem inferir o lado líquido de dealers.
- A correlação PCR → retorno do SPY no pregão seguinte só aparece com ≥ 20 sessões alinhadas. Usa o último snapshot do dia (por padrão, a partir das 15:00 NY). Como as opções são do próprio SPY, o PCR e o retorno medem o mesmo ativo.

## Recomendação operacional

Para produção, use fonte licenciada com negócios e NBBO e um coletor em processo separado (cron/serviço), em vez de depender de uma aba aberta.
