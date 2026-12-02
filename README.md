# dashboard-weslley-z
# Viés Macro & GEX / DEX Scanner

Dashboard em Streamlit para monitoramento intradiário de viés macro multi-ativos e exposição de opções (GEX 0DTE e DEX/GEX da cadeia completa via Black-Scholes-Merton).

## Estrutura do Projeto
- `vies_macro_15m.py`: Aplicação principal Streamlit.
- `requirements.txt`: Dependências Python.
- `.streamlit/config.toml`: Configuração padrão de tema escuro.

## Execução Local
```bash
pip install -r requirements.txt
streamlit run vies_macro_15m.py
