# Football AI Pro 3.10

FastAPI foundation for a seven-league adult football data platform. This is not a trained prediction engine and is not production-deployed.

## Safeguards
- Seven isolated adult-league datasets: EPL, La Liga, Serie A, Bundesliga, Ligue 1, J.League, A-League Men.
- Youth competitions excluded from the adult model.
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
