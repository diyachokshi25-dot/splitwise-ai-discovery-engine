# Splitwise AI Discovery Engine

A Streamlit application for evidence-based Splitwise settlement research.

## Run locally

```powershell
cd C:\splitwise
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8502`.

## Configure the AI provider

The app requires credentials at runtime. Do not commit API keys.

For local development, copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` and replace the placeholder value.

Example:

```toml
LLM_API_KEY = "your-api-key"
LLM_MODEL = "your-chat-model"
LLM_BASE_URL = "https://your-openai-compatible-endpoint.example/v1"
```

You may also set `LLM_API_KEY`, `LLM_MODEL` and `LLM_BASE_URL` as environment
variables.

## Deploy with Streamlit Community Cloud

1. Create a GitHub repository and upload this project.
2. In Streamlit Community Cloud, choose **New app**.
3. Select the repository, branch and `app.py`.
4. Open **Advanced settings > Secrets**.
5. Add only deployment secrets:

```toml
LLM_API_KEY = "your-api-key"
LLM_MODEL = "your-chat-model"
LLM_BASE_URL = "https://your-openai-compatible-endpoint.example/v1"
```

6. Deploy and test from an incognito browser window.

Do not upload `.streamlit/secrets.toml`, `.env`, API keys or local SQLite/cache
files to the repository.

## Uploaded CSV requirements

The app accepts a CSV and detects supported feedback, source, URL, date and
rating columns. It does not modify the uploaded file.

## Validation

```powershell
python -m pytest -q
python -m py_compile app.py src/*.py
```
