# Trump Predictor

> A multi-agent AI research pipeline for predicting political prediction markets on Polymarket — built on structured Bayesian reasoning, not vibes.

```
Input Question
     │
     ▼
 ┌─────────┐   subclaims + search seeds
 │ Planner │ ─────────────────────────────────────────────┐
 └─────────┘                                              │
     │                                                    │
     ▼                                                    ▼
 ┌────────────┐   PRO evidence   ┌──────────────────────────────┐
 │ Researcher │ ─────────────── ▶│ Bayesian Probability Engine  │
 │ (async)    │   CON evidence   │                              │
 └────────────┘ ─────────────── ▶│  p₀ → log-odds update per   │
     │                           │  evidence cluster → sigmoid  │
     ▼                           └──────────────────────────────┘
 ┌────────┐   gap analysis + follow-up searches                  │
 │ Critic │ ──────────────────────────────────────────────────── ┘
 └────────┘                                                       │
                                                                  ▼
                                                          ┌──────────┐
                                                          │ Analyst  │
                                                          └──────────┘
                                                                  │
                                                                  ▼
                                                          ┌──────────┐
                                                          │ Reporter │ → Markdown forecast card
                                                          └──────────┘
```

## What It Does

Given a binary yes/no question from a Polymarket prediction market (e.g. *"Will Trump sign an executive order on immigration before April 2025?"*), the system:

1. **Plans** the research — decomposing the question into 2–10 causal sub-claims and generating 10–20 targeted search seeds
2. **Searches** — runs concurrent web searches (PRO and CON separately to avoid anchoring bias)
3. **Critiques** — an independent agent reviews evidence quality, flags duplicates, and orders follow-up searches
4. **Aggregates** — applies Bayesian log-likelihood ratio updates per evidence cluster to produce a calibrated posterior probability
5. **Reports** — generates a structured Chinese-language forecast card with citations, confidence level, and key drivers

The output is a probability estimate you can compare to the market price to identify edge opportunities.

## Key Design Choices

**Isolated PRO/CON search** — the researcher runs separate search sessions for supporting and opposing evidence. This prevents the AI from anchoring on the first result and rationalising from there.

**Evidence grading (Type A–D)** — each piece of evidence is graded by verifiability and source type, with hard caps on how much a lower-grade source can shift the probability.

**Cluster-level LLR aggregation** — evidence from the same source or topic cluster is averaged (with trimmed mean) before being applied, preventing a single story covered by 10 outlets from counting 10 times.

**Bayesian math, not AI intuition** — the probability is never produced by asking an LLM "what do you think the odds are?". All probability updates flow through a deterministic `aggregate_neutral()` function. The LLM extracts structured evidence; the math does the aggregation.

## Technical Stack

| Component | Technology |
|-----------|-----------|
| Agent orchestration | Python `asyncio`, custom pipeline |
| Web search | [Tavily](https://tavily.com/) API (AI-native search) |
| LLM gateway | [ZenMux](https://zenmux.ai/) — unified API for Claude, GPT-4, DeepSeek |
| Structured output | Pydantic v2 schema validation |
| Logging | `loguru` |
| Math | NumPy — logit/sigmoid, trimmed mean, recency decay |

## Project Structure

```
trump_predictor/
├── agents/
│   ├── planner.py       # Decomposes question → sub-claims + search seeds
│   ├── researcher.py    # Async concurrent evidence collection (Tavily)
│   ├── critic.py        # Evidence QA: deduplication, gap analysis, recency check
│   ├── analyst.py       # Bayesian aggregation + evidence filtering
│   ├── reporter.py      # Markdown forecast card generation
│   └── orchestrator.py  # Pipeline coordinator with step/log callbacks
├── forecasting/
│   ├── aggregator.py    # aggregate_neutral(): core Bayesian math
│   ├── evidence.py      # TYPE_CAPS, verifiability weights, LLR calculation
│   ├── math_utils.py    # logit, sigmoid, clamp, trimmed_mean
│   ├── cluster.py       # Cluster evidence by origin_id
│   ├── base_rate.py     # Prior probability estimation
│   ├── report_card.py   # ForecastCard output object
│   └── types.py         # Pydantic models: Evidence, InfluenceItem, etc.
├── config.py            # Global config (models, thresholds, API endpoints)
├── llm_client.py        # generate_object() + generate_text() wrappers
├── server.py            # HTTP server for dashboard (experimental)
└── models.py            # Multi-LLM voting logic
```

## Quick Start

**Requirements:** Python 3.11+, API keys for ZenMux and Tavily

```bash
# 1. Clone and install
git clone https://github.com/Richerwang228/trump-predictor.git
cd trump-predictor
pip install -r requirements.txt

# 2. Set up credentials
cp .env.example .env
# Edit .env — add your ZENMUX_API_KEY and TAVILY_API_KEY

# 3. Run an analysis
python -m trump_predictor analyze \
  "Will Trump withdraw from NATO before July 2025?"
```

## Configuration

Key settings in `.env`:

```bash
# LLM provider (via ZenMux unified gateway)
PRIMARY_MODEL=openai/gpt-4o          # Main analysis model
SMALL_MODEL=openai/gpt-4o-mini       # Lightweight tasks (reporter)
VOTE_MODELS=anthropic/claude-sonnet-4-20250514,openai/gpt-4o,deepseek/deepseek-r1

# Thresholds
MIN_EDGE_THRESHOLD=0.10   # Only report if |AI prob - market price| > 10%
MIN_VOLUME=5000           # Skip illiquid markets
```

## How Bayesian Aggregation Works

Each piece of evidence produces a log-likelihood ratio (LLR):

```
LLR = log( P(evidence | YES) / P(evidence | NO) )
```

Evidence is grouped by `origin_id` (source cluster). Within each cluster, LLRs are averaged using a trimmed mean (removes top and bottom 10% to suppress outliers). A recency multiplier is applied:

| Age | Multiplier |
|-----|-----------|
| 0–30 days | ×1.35 |
| 31–180 days | ×1.20 |
| 181–365 days | ×0.95 |
| >365 days | ×0.85 |

The final probability is computed by applying cumulative log-odds updates to the prior `p₀`, then converting back to probability space with sigmoid:

```python
log_odds_prior = logit(p0)          # e.g. logit(0.5) = 0.0
log_odds_posterior = log_odds_prior + sum(cluster_llrs)
p_neutral = sigmoid(log_odds_posterior)
```

## Credits

- Multi-agent research architecture ported from [Polyseer](https://github.com/yorkeccak/Polyseer)
- Multi-LLM voting framework inspired by [probablyprofit](https://github.com/randomness11/probablyprofit)

## License

MIT
