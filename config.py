"""
Configuration for the War Room multi-agent system.

WHY this file exists:
- Centralizes all settings in one place (LLM models, thresholds, file paths)
- If you want to change the model or a threshold, you change it HERE, not in 20 files
- Loads API keys from environment variables (never hardcoded - security best practice)

AZURE vs REGULAR OPENAI:
- Regular OpenAI: you just pass model name + API key
- Azure OpenAI: you pass endpoint + deployment name + API key + API version
- Azure hosts the SAME models (GPT-4.1-mini etc.) but on YOUR cloud
- So we need to tell it WHERE your model is deployed (endpoint + deployment name)
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- Azure OpenAI Configuration ---
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")

# Deployment names - in Azure, you deploy a model and give it a name
# These names should match what you set up in Azure Portal
DEPLOYMENT_MAIN = os.getenv("DEPLOYMENT_MAIN", "gpt-4.1-mini")    # Smart model for agents
DEPLOYMENT_LIGHT = os.getenv("DEPLOYMENT_LIGHT", "gpt-4.1-nano")  # Light model for tools

LLM_TEMPERATURE = 0.3  # 0 = deterministic, 1 = creative. 0.3 = mostly consistent

# --- Workflow Thresholds ---
CONFIDENCE_THRESHOLD = 75   # Risk agent confidence below this → loop back
MAX_DEBATE_ROUNDS = 2       # Max re-analysis rounds (prevents infinite loops)

# --- Anomaly Detection ---
ANOMALY_Z_THRESHOLD = 2.0   # Z-score above this = anomaly
TREND_WINDOW = 3            # Days for moving average

# --- File Paths ---
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
CHARTS_DIR = os.path.join(OUTPUT_DIR, "charts")

METRICS_FILE = os.path.join(DATA_DIR, "metrics.csv")
FEEDBACK_FILE = os.path.join(DATA_DIR, "user_feedback.json")
RELEASE_NOTES_FILE = os.path.join(DATA_DIR, "release_notes.md")

DECISION_OUTPUT_FILE = os.path.join(OUTPUT_DIR, "decision.json")
TRACE_LOG_FILE = os.path.join(OUTPUT_DIR, "trace.log")


def validate_config():
    """Check that required configuration is present before running."""
    if not AZURE_OPENAI_API_KEY:
        raise ValueError(
            "AZURE_OPENAI_API_KEY not found. "
            "Create a .env file from .env.example and fill in your Azure key."
        )
    if not AZURE_OPENAI_ENDPOINT:
        raise ValueError(
            "AZURE_OPENAI_ENDPOINT not found. "
            "Add your Azure endpoint URL to .env"
        )
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CHARTS_DIR, exist_ok=True)


def get_llm(model_type: str = "main"):
    """
    Factory function to create an Azure OpenAI LLM instance.

    WHY a factory function?
    - Instead of writing the same 6 lines in every agent file, we call get_llm()
    - If we ever switch from Azure to regular OpenAI, we change ONE function
    - model_type="main" → smart model, model_type="light" → cheap/fast model

    Args:
        model_type: "main" for reasoning tasks, "light" for simple tasks
    """
    from langchain_openai import AzureChatOpenAI

    deployment = DEPLOYMENT_MAIN if model_type == "main" else DEPLOYMENT_LIGHT

    return AzureChatOpenAI(
        azure_deployment=deployment,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
        temperature=LLM_TEMPERATURE,
    )
