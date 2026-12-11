```
ollama pull qwen3.5:2b; ollama pull qwen3.5:4b; ollama pull phi4-mini
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m tutor doctor      # checks Ollama + models
python -m tutor web         # http://127.0.0.1:7860
```

Docker: `docker compose up -d --build`.
With dashboards and alerts: `docker compose --profile observability up -d --build`.
