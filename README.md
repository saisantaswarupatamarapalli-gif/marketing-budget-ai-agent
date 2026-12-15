# Marketing Budget Allocation AI Agent

Built for the **HackerRank Orchestrate Challenge (December 2026)**.

An AI-powered decision-support agent that allocates client advertising budgets across marketing campaigns safely and accurately across 500 evaluation scenarios.

## Architecture & How It Works
This project uses a **hybrid deterministic + LLM architecture** combining natural-language reasoning with strict financial guardrails:

1. **Temporal & Data Filtering (`db.py`):** Filters campaign and placement reports strictly up to each request's `as_of` cutoff date, preventing future data leakage and marking unfinished reports as `pending`.
2. **AI Reasoning (`llm_client.py`, `agent.py`):** Uses **Google Gemini (`gemini-2.5-flash`)** with structured tool-calling loops to interpret client briefs, inspect ad creatives/A/B tests, and propose candidate placements.
3. **Deterministic Guardrails (`validator.py`):** Enforces hard Python rules before approving any spend—blocking unsafe/ineligible placements, honoring protected secondary guardrails, and capping allocations using confirmed cost-per-outcome capacity and budget limits.
4. **End-to-End Pipeline (`main.py`, `evaluator.py`):** Orchestrates database lookups, LLM reasoning, validation checks, and structured output generation.

## Tech Stack
* **Language:** Python 3
* **AI Model:** Google Gemini API (`google-genai`)
* **Data & Validation:** Pandas, Deterministic Rule Engine

## Setup & Usage
1. Clone the repository:
     git clone https://github.com/saisantaswarupatamarapalli-gif/marketing-budget-ai-agent.git
   cd marketing-budget-ai-agent

2. Install dependencies:
   pip install -r requirements.txt

3. Set your API key as an environment variable:
   export GEMINI_API_KEY="your_api_key_here"

4. Run the agent:
   python main.py
