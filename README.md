# Football AI Pro 3.10

FastAPI foundation for an adult men's football data platform. The league registry now contains nine isolated competitions; this repository is not, by itself, proof that every league has live data or a validated prediction model.

## Safeguards
- Seven existing collection targets: EPL, La Liga, Serie A, Bundesliga, Ligue 1, J.League, A-League Men.
- Two newly registered, separately isolated datasets: Primeira Liga (葡超) and EFL Championship (英冠). They remain collection-disabled and prediction-blocked until exact adult-men provider competition IDs, verified historical data, and independent league-specific walk-forward validation are complete.
- Youth competitions excluded from every adult model.
- Prediction endpoint blocks inference until verified pre-match snapshots and a validated league-specific model are registered.
- Sportradar primary and API-Football backup integration points; provider fetching still requires licensed endpoint implementation and credentials.
- Match snapshot and model-run audit records.

## Local run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Never commit API keys. Production deployment requires provider adapter implementation, database migrations, model training/validation, and automated tests.
