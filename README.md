# UBEM-AI

**An LLM-based multi-agent decision-support tool for urban-scale building energy renovation.**

UBEM-AI lets you explore building energy renovation scenarios through natural language. It couples validated Multi-Layer Perceptron (MLP) models — which predict heating energy use (*Qheating*) and Indoor Overheating Degree (*IOD*) for any year between 2020 and 2080 — with a multi-agent LLM interface that interprets your questions, runs the right tools, and returns tables, interactive charts, maps, and written analysis.

> 🌐 **Live demo:** http://144.122.71.59/
> 📄 This tool accompanies the paper *"Integrating LLM-based Agents with Data-Driven UBEM for Enhanced Decision Support (UBEM-AI)."*

---

## What you can do

Ask questions in plain English and the system routes them to the appropriate agent(s):

| Capability | Example query |
| :--- | :--- |
| **Filter** the building/zone dataset | *"Select buildings with U-wall < 2.4 W/m²K."* |
| **Predict** energy & overheating (incl. retrofits) | *"Predict Qheating in 2050 with the window U-value improved by 20%."* |
| **Visualize** results | *"Show IOD vs. heating end use in a scatter plot for 2020, 2050, and 2080."* |
| **Analyze** data statistically | *"Correlation between infiltration and Qheating."* |
| **Combine** the above in one request | *"Filter buildings with U-window > 1.3, predict their 2050 heating demand after a TS 825 retrofit, and plot baseline vs. retrofit."* |

You can switch the underlying LLM at any time from the UI. Supported models:

- **Google Gemini** — `gemini-2.5-flash` (fast), `gemini-2.5-pro` (reasoning)
- **OpenAI GPT-5.1** — no-reasoning and high-reasoning modes
- **DeepSeek** — `deepseek-chat` (fast), `deepseek-reasoner` (reasoning)

You only need an API key for the provider(s) you intend to use. The default model is `gemini-2.5-flash`.

---

## How it works

A central **Orchestrator** interprets each query, decomposes it into steps, asks for clarification when needed, and coordinates a set of specialized agents:

```
User query
    │
    ▼
Orchestrator  ──►  Task Decomposer  ──►  Clarification (if confidence is low)
    │
    ├──►  Filtration agent      (natural language → SQL on the building database)
    ├──►  Prediction agent      (runs the MLP models, incl. retrofit scenarios)
    ├──►  Visualization agent   (generates interactive Plotly charts / maps)
    └──►  Data Analytics agent  (summary statistics, correlations)
```

The backend is a Flask app built with **LangGraph** / **LangChain**; the MLP models run in **PyTorch**; building data is stored in **MySQL**.

---

## Repository layout

```
UBEM-AI/
├── app.py                      # Flask entry point (web server + API)
├── intelligent_orchestrator.py # Orchestrator: planning & coordination
├── llm/llm_manager.py          # Model selection & API configuration
├── tools/                      # Filtration, prediction, visualization, analysis agents
├── prompts/                    # System prompt / instruction templates for every agent
├── ml_models/                  # Trained MLP models (Qheating, IOD)
├── templates/index.html        # Web UI
├── data/                       # Datasets required to run the tool
├── setup_database.py           # One-time database setup script
├── auto_evaluator.py           # Batch evaluation harness
├── tests/                      # Test & reproduction scripts
└── requirements.txt            # Pinned Python dependencies
```

---

## Prerequisites

- **Python 3.11**
- **MySQL** server (running locally)
- At least one LLM provider API key (Google / OpenAI / DeepSeek)

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/metu-energy/UBEM-AI.git
cd UBEM-AI

# 2. Create and activate a virtual environment
python3.11 -m venv venv
source venv/bin/activate          # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Configuration

Copy the example environment file and fill in your keys and database settings:

```bash
cp .env.example .env
```

Then edit `.env`:

```env
# --- LLM API keys (only the providers you plan to use) ---
GOOGLE_API_KEY=your-google-api-key
OPENAI_API_KEY=your-openai-api-key
DEEPSEEK_API_KEY=your-deepseek-api-key

# --- Database (MySQL) ---
DB_HOST=localhost
DB_USER=your-mysql-user
DB_PASSWORD=your-mysql-password
DB_NAME=ubem
DB_TYPE=mysql+pymysql          # SQLAlchemy dialect; ensure the matching driver is installed
```

> ⚠️ Never commit your `.env` file — it contains secrets and is already git-ignored.

---

## Database setup

The tool reads building/zone data from a MySQL table named `baseline`. Run the one-time setup script to create the database and load the bundled dataset (`data/final.csv`):

```bash
python setup_database.py
```

This creates the database named in `DB_NAME` and populates the `baseline` table.

> **Note:** The database scripts connect through the local MySQL socket (`/var/run/mysqld/mysqld.sock` on Linux). If your MySQL socket lives elsewhere (e.g., on macOS), adjust the socket path in `setup_database.py` and `tools/database_manager.py` / `tools/database_connector.py`.

---

## Running the app

```bash
python app.py
```

Then open **http://localhost:8000** in your browser.

Type a question into the chat, pick a model from the dropdown if you want to change it, and the tool will plan, execute, and return the result. For multi-step queries the system shows its reasoning as it works.

---

## Tips

- **Be specific about scope** (buildings vs. zones), years, thresholds, and units. The dataset uses, e.g., infiltration in *m³/s·m²* and U-values in *W/m²K*.
- **Reasoning models** (GPT-5.1 high-reasoning, Gemini 2.5 Pro, DeepSeek Reasoner) tend to be more accurate on complex/multi-step queries but slower; **non-reasoning models** are faster and well-suited to filtering and visualization.
- If a query is ambiguous, the system may ask a clarifying question before proceeding.

---

## Scope & limitations

UBEM-AI is built on MLP models trained for the Bahçelievler district in Ankara, Türkiye, and predicts **heating energy use** and **indoor overheating degree** only. Results are most reliable within the parameter ranges and spatial/temporal boundaries of that dataset. Because LLM outputs are non-deterministic, the same prompt may occasionally produce different results; verify important outputs.

---

## Citation

If you use UBEM-AI in your research, please cite the accompanying paper:

> Canli Akyol, I., Cevik, I., Afandi, O., Gursel Dino, I., & Kalkan, S. *Integrating LLM-based Agents with Data-Driven UBEM for Enhanced Decision Support (UBEM-AI).*

## Acknowledgments

This work was funded by the Scientific and Technological Research Council of Türkiye (TÜBİTAK, Grant no. 22AG019) and Horizon Europe (Grant no. 101096405), with computational resources from METU-ROMER and TRUBA.

## License

Released under the terms of the [LICENSE](LICENSE) in this repository.
