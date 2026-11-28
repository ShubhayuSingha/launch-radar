# SteamPlay Intelligence (`codename-data`)

An **Agentic AI & Hybrid Data Engineering** system that helps game studios and publishers evaluate market feasibility, detect playtime-cliff anomalies, and diagnose player sentiment from real Steam data.

Instead of a passive dashboard or a basic "chat with a PDF" bot, a **LangGraph** agent plans multi-step investigations across **three specialized databases** (**Neo4j**, **DuckDB**, **ChromaDB**) plus a **live Steam JSON API** fallback—returning a structured, verified **Do's & Don'ts Strategy Report**.

---

## Example Questions It Answers
* *"Can I combine Roguelike and Open World? What are the dos and don'ts?"*
* *"Analyze Hades and summarize what players praise or complain about."*
* *"What tag pairs with Automation have high ratings and low competition?"*
* *"Why did a specific game's reviews suddenly drop, and did a patch cause it?"*

---

## Architecture

```mermaid
flowchart TD
    UI["Streamlit Dark UI (src/app.py)"] -->|"Natural Language Query"| Agent["LangGraph Investigator (src/agent/graph.py)"]
    Agent <-->|"Tool Calls (429 Retry + Model Fallback)"| Tools["Agent Toolkit (src/tools/market_tools.py)"]

    Tools -->|"Tag Networks & Studio Lineage"| Neo4j["Neo4j Aura (Graph DB)"]
    Tools -->|"Bayesian Rankings, Cliffs & Monthly Drops"| DuckDB["DuckDB (OLAP SQL)"]
    Tools -->|"Diversity-Filtered Review Search"| Chroma["ChromaDB (Vector DB)"]
    Tools -->|"New Games & Patch Notes Fallback"| SteamAPI["Steam Public JSON API"]

    Agent -->|"Structured Output (Pydantic)"| Verify["Grounding Verifier (src/agent/schemas.py)"]
    Verify -->|"Verified Report + Execution Trace"| UI
```

---

## Why Each Technology Is Used

| Component | Role | Why It’s Here (Engineering Trade-off) |
| :--- | :--- | :--- |
| **DuckDB** | Embedded OLAP SQL | Columnar analytics engine—computes aggregations, Bayesian-weighted scores, playtime buckets, and monthly sentiment drops in milliseconds without a database server. |
| **Neo4j Aura** | Cloud Graph DB | Models `(Game)-[:HAS_TAG]->(Tag)` and `(Game)-[:DEVELOPED_BY]->(Studio)` for multi-tag intersections and 2-hop white-space discovery without complex recursive SQL joins. |
| **ChromaDB** | Local Vector DB | Stores `all-MiniLM-L6-v2` embeddings of cleaned Steam reviews for semantic search, with per-game diversity filtering so one loud issue doesn't crowd out other bugs. |
| **Steam Public API** | Live Fallback | Fetches real-time store metadata (`appdetails`) and official patch notes (`GetNewsForApp`) for brand-new titles outside the historical Kaggle snapshot. |
| **LangGraph + Pydantic** | Agent Orchestration | Drives a stateful `Investigator ⇄ Tools → Synthesize → Verify` loop with strict schema validation and programmatic citation checking. |
| **Streamlit + Plotly** | Minimalist UI | Clean dark-mode interface displaying KPIs, playtime-cliff charts, competitor tables, Do's/Don'ts, and the agent's tool-call trace. |

---

## Data Engineering & AI Reliability Highlights

1. **Real-World Messy ETL (`src/ingest/clean_kaggle.py`):**
   * Ingests `fronkongames/steam-games-dataset` (401 MB) and `andrewmvd/steam-reviews` (2.16 GB).
   * Automatically handles a real CSV header bug (`DiscountDLC count` missing comma causing column shifts), normalizes mixed price strings (`"Free to Play"`, `"$19.99"`), filters ASCII-art/short spam reviews, and streams reviews with balanced per-game sampling.
2. **Bayesian Confidence Ranking:**
   * Smooths raw positive ratios (`prior_weight=50`, `prior_mean=0.70`) so a game with `3/3` reviews doesn't outrank *Hades*.
3. **Resilient `429`-Only Model Fallback (`src/agent/graph.py`):**
   * Retries each model up to 3 times with backoff and falls back **only** on HTTP `429 / RESOURCE_EXHAUSTED` rate limits across `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemma-4-31b-it` (while surfacing non-429 errors immediately).
4. **Programmatic Grounding Verification (`src/agent/schemas.py`):**
   * `verify_report_grounding()` checks cited competitor names and player quotes against actual tool outputs to flag hallucinations.

---

## Verification & Evaluation Results

* **Unit Tests (`pytest -v`):** **12 / 12 passed** (covering Steam API normalization, CSV ETL cleaning, DuckDB playtime-cliff & monthly drop detection, grounding verification, and `429`-only fallback behavior).
* **Live Agent Evals (`python -u -m tests.eval_agent`):** **3 / 3 passed** against live Neo4j Aura, DuckDB, ChromaDB, and Gemini:
  * `niche_combo_roguelike_open_world` (`29.45s`) — Expected tools hit: `True`, Schema complete: `True`
  * `single_game_hades` (`33.60s`) — Expected tools hit: `True`, Schema complete: `True`, Grounding warnings: `0`
  * `whitespace_automation_tags` (`15.02s`) — Expected tools hit: `True`, Schema complete: `True`, Grounding warnings: `0`

---

## Project Structure

```text
codename-data/
├── data/
│   ├── raw/                  # Local Kaggle CSVs (git-ignored)
│   └── processed/            # Local DuckDB & ChromaDB files (git-ignored)
├── src/
│   ├── config.py             # Pydantic settings loaded from .env
│   ├── ingest/
│   │   ├── clean_kaggle.py   # ETL pipeline (Extract -> Transform -> Load)
│   │   └── steam_api.py      # Polite Steam Store, Reviews & Patch Notes API client
│   ├── db/
│   │   ├── duckdb_client.py  # OLAP SQL queries & anomaly detection
│   │   ├── neo4j_client.py   # Cypher queries for tags & studios
│   │   └── chroma_client.py  # Diversity-filtered semantic review search
│   ├── tools/
│   │   └── market_tools.py   # Typed @tool functions exposed to LangGraph
│   ├── agent/
│   │   ├── schemas.py        # InvestigationReport Pydantic model + verifier
│   │   ├── prompts.py        # Investigator & synthesizer system prompts
│   │   └── graph.py          # LangGraph state machine + 429 fallback chain
│   └── app.py                # Minimalist dark-mode Streamlit UI
├── tests/
│   ├── test_steam_api.py     # Steam API & spam filter unit tests
│   ├── test_db_and_etl.py    # DuckDB analytics & ETL unit tests
│   ├── test_agent_and_tools.py # Verifier & 429-fallback unit tests
│   └── eval_agent.py         # End-to-end live agent benchmark
├── .env.example              # Environment variable template
└── pyproject.toml            # Dependencies & tool config
```

---

## Quickstart

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Configure Environment
```powershell
copy .env.example .env
```
Fill in `.env` with:
* `GOOGLE_API_KEY` (or `OPENAI_API_KEY` with `LLM_PROVIDER=openai`)
* `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` (from Neo4j Aura Free or local Neo4j)
* `KAGGLE_API_TOKEN` (optional, for `--download`)

### 3. Run ETL (Load Kaggle Data)
```powershell
python -m src.ingest.clean_kaggle --download --max-games 2000 --max-reviews 8000
```

### 4. Run Tests & Live Evals
```powershell
pytest -v
python -u -m tests.eval_agent
```

### 5. Launch the Dashboard
```powershell
streamlit run src/app.py
```
Open `http://localhost:8501`, check **Use Live Agent**, and run an investigation.
