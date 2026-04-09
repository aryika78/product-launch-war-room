# Product Launch War Room - Multi-Agent Decision System

A multi-agent system built with **LangGraph** that simulates a cross-functional war room during a product launch. Multiple AI agents analyze metrics and user feedback, debate the situation, and produce a structured launch decision: **Proceed / Pause / Roll Back**.

## Architecture

```
                    ┌─────────────┐
                    │  Load Data  │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │ Data Analyst │ ← analyze_trends, detect_anomalies, find_correlations
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
     ┌────────▼───┐ ┌─────▼─────┐ ┌───▼──────────┐
     │ PM Agent   │ │ Marketing │ │ SRE/Engineer  │
     │            │ │ Agent     │ │ Agent         │
     └────────┬───┘ └─────┬─────┘ └───┬──────────┘
              │            │            │
              └────────────┼────────────┘
                           │
                    ┌──────▼──────┐
                    │ Risk/Critic │ ← challenges all findings
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │ Confidence  │──── < 75%? ──→ Loop back (max 2 rounds)
                    │   Check     │
                    └──────┬──────┘
                           │ ≥ 75%
                    ┌──────▼──────────┐
                    │ Decision        │
                    │ Synthesizer     │ ← resolves disagreements, weighted voting
                    └──────┬──────────┘
                           │
                    ┌──────▼──────┐
                    │ Output JSON │
                    └─────────────┘
```

## Agents (6 Total)

| Agent | Role | Key Capability |
|-------|------|---------------|
| **Data Analyst** | Analyzes quantitative metrics | Calls `analyze_trends`, `detect_anomalies`, `find_correlations` tools |
| **Product Manager** | Defines success criteria, frames go/no-go | Evaluates against launch objectives |
| **Marketing/Comms** | Assesses user perception | Calls `analyze_sentiment` tool (VADER NLP) |
| **SRE/Engineering** | Evaluates system stability | Assesses hotfix feasibility, rollback complexity |
| **Risk/Critic** | Challenges assumptions | Controls confidence score and debate loop |
| **Decision Synthesizer** | Makes final call | Weighted voting, resolves agent disagreements |

## Tools

| Tool | Method | Purpose |
|------|--------|---------|
| `analyze_trends` | Pandas moving average, % change | Identify metric direction and momentum |
| `detect_anomalies` | SciPy z-score (threshold: \|z\| > 2) | Flag unusual spikes/drops |
| `find_correlations` | Pandas Pearson correlation | Find related metric pairs |
| `analyze_sentiment` | NLTK VADER | Classify feedback as positive/neutral/negative |
| `generate_metric_chart` | Plotly | Interactive metric trend charts |
| `generate_sentiment_chart` | Plotly | Sentiment distribution pie chart |

## Setup & Run

### Prerequisites
- Python 3.10+
- Azure OpenAI API key with `gpt-4.1-mini` deployment

### Installation

```bash
git clone <repo-url>
cd assessment1-war-room

# Create virtual environment
python -m venv venv

# Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1
# OR (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Copy the example environment file and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env` with your Azure OpenAI details:
```
AZURE_OPENAI_API_KEY=your-key-here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
AZURE_OPENAI_API_VERSION=2025-01-01-preview
DEPLOYMENT_MAIN=gpt-4.1-mini
DEPLOYMENT_LIGHT=gpt-4.1-nano
```

### Run the System

```bash
# Run the multi-agent war room (CLI)
python main.py

# Run with ambiguous data (volatile metrics, mixed feedback - tests debate loop)
python main.py --scenario ambiguous

# Launch the Streamlit dashboard (after running main.py)
streamlit run app.py
```

### Docker (Alternative)

```bash
docker-compose up --build
```

This runs the war room system and launches the dashboard at `http://localhost:8501`.

## Output

After running `python main.py`, the following files are generated:

| File | Description |
|------|-------------|
| `output/decision.json` | Structured final decision (JSON) |
| `output/trace.log` | Agent step-by-step trace log |
| `output/charts/*.html` | Interactive Plotly charts for each metric |

### Sample Decision Output

```json
{
  "decision": "Pause",
  "rationale": { "key_drivers": [...], "metric_evidence": [...] },
  "risk_register": [...],
  "action_plan_48h": [...],
  "communication_plan": { "internal": "...", "external": "..." },
  "confidence": { "score": 75, "increase_if": [...] },
  "agent_votes": { "data_analyst": "Pause", "pm": "Pause", ... },
  "debate_rounds": 1
}
```

## Mock Data

The system uses realistic mock data simulating a feature launch:

- **Metrics** (`data/metrics.csv`): 10-day time series for 8 metrics (DAU, crash rate, retention, etc.). Feature launches on Day 5 - some metrics improve (DAU, adoption), others degrade (crash rate, latency).
- **User Feedback** (`data/user_feedback.json`): 35 entries with mixed sentiment across multiple channels (in-app, support, twitter, app-store).
- **Release Notes** (`data/release_notes.md`): Feature description, known issues, monitoring thresholds.

## Traceability

Agent traces are available in two places:
1. **Console output** - real-time logs while the system runs
2. **`output/trace.log`** - persistent log file with timestamped agent steps and tool calls

Each log entry shows: which agent ran, what tools it called, what round it's in, and what decision it made.

## Project Structure

```
assessment1-war-room/
├── main.py                  # CLI entry point
├── app.py                   # Streamlit dashboard
├── config.py                # Configuration and LLM factory
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── data/                    # Mock dashboard inputs
│   ├── metrics.csv
│   ├── metrics_ambiguous.csv
│   ├── user_feedback.json
│   ├── user_feedback_ambiguous.json
│   └── release_notes.md
├── agents/                  # Agent definitions
│   ├── data_analyst_agent.py
│   ├── pm_agent.py
│   ├── marketing_agent.py
│   ├── sre_agent.py
│   ├── risk_agent.py
│   └── synthesizer_agent.py
├── tools/                   # Programmatic tools
│   ├── metric_tools.py
│   ├── sentiment_tools.py
│   ├── correlation_tools.py
│   └── chart_tools.py
├── orchestrator/            # LangGraph workflow
│   ├── state.py
│   └── graph.py
└── output/                  # Generated at runtime
    ├── decision.json
    ├── trace.log
    └── charts/
```

## Tech Stack

- **LangGraph** - Graph-based agent orchestration with conditional loops
- **LangChain** - LLM integration and tool framework
- **Azure OpenAI (GPT-4.1-mini)** - Agent reasoning
- **Pandas + SciPy** - Statistical analysis (trends, anomalies, correlations)
- **NLTK VADER** - Rule-based sentiment analysis
- **Plotly** - Interactive visualizations
- **Streamlit** - Web dashboard
- **Docker** - Containerized deployment
