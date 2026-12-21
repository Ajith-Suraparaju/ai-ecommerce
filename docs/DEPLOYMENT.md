# Deploying the E-commerce AI Playground

## Before you deploy (checklist)

- [ ] **New API keys** (OpenRouter / Gemini) that have never been shared anywhere.
- [ ] `.env` on the server with `PUBLIC_MODE=true`, a long random `JWT_SECRET`, and a private `ADMIN_USERNAME` / `ADMIN_PASSWORD`.
- [ ] `LIMIT_GLOBAL_PER_DAY` matches your LLM quota (OpenRouter free: 50 requests/day ≈ 8 questions).
- [ ] You are allowed to publish answers based on this dataset (public mode hides people's names, but cities, ages,
      prices and reviews are still visible).
- [ ] A server with **4 GB+ RAM** (8 GB comfortable) for the full 1M-order dataset.
- [ ] Only the **website (port 8501)** is reachable from the internet, behind HTTPS. The API (8000) stays internal.

## What public mode does

| Protection | Why |
|---|---|
| Owner-only actions (retrain, rebuild index, clear cache, edit prompts, heavy evaluation) need the admin login | The demo login `recruiter / hire-me` is public |
| `customer_name` and `seller_contact_name` removed from SQL and search | No personal names in public answers |
| Visitors' answers are served from the cache but never saved; only `scripts/warm_cache.py` saves | Nobody can plant a bad answer that others would receive |
| Usage limits apply to every visitor (no "this computer" exemption) | Behind a reverse proxy everyone can look like 127.0.0.1 |

Always on, in every mode: the SQL engine has no file-system or network access, and queries stop after
`SQL_TIMEOUT_SECONDS` (15 s).

## Data: one DuckDB file instead of the raw files

`python scripts/build_warehouse.py` converts the 8 raw tables into `artifacts/warehouse.duckdb` (compressed,
validated, typed). The app then attaches that file read-only: near-instant startup, low memory, and **the raw
csv files are not needed on the server** - copy only the `artifacts/` folder. Build it with `PUBLIC_MODE=true`
so people's names are never stored in the file at all. `--status` shows whether it is up to date.

## Docker (any VPS / cloud VM)

```bash
# on the server, in the project folder, with .env and your data folder in place
docker compose run --rm api python scripts/bootstrap.py    # once: DuckDB file, models, search index
docker compose run --rm -it api python scripts/warm_cache.py --review   # once: approve answers to the suggested questions
docker compose up -d --build                               # website on http://<server>:8501
```

Put HTTPS in front of port 8501 (e.g. Caddy, nginx, or your cloud provider's load balancer) and make sure the proxy
sends the `X-Forwarded-For` header, so per-visitor limits see real visitor IPs.

## Only verified answers are saved

`scripts/warm_cache.py` saves an answer only if it passes the quality gate: it completed, used real data, has no
apology/error text, every tool error was fixed, and **every number in it appears in the data the tools returned**.
Add `--review` to approve each answer yourself, `--judge` for an AI fact-check, `--consistency` to require the same
numbers on two runs. `--audit --fix` re-checks and removes saved answers that no longer pass. Rejections and reasons
are logged in `artifacts/cache_rejected.jsonl`.

## After deploying

1. Open the site, ask a suggested question (⚡ instant) and one new question.
2. Check `/agents/usage` is counting (from the server: `curl 127.0.0.1:8000/agents/usage`).
3. Log in to the API docs with the admin account only from the server itself.


## Cloud server (recommended): Docker + Caddy HTTPS

One small Ubuntu server with 4 GB RAM runs everything; Caddy adds free, automatic HTTPS.

* `docker-compose.prod.yml` - only Caddy is public (80/443); website and API have no public ports.
* `deploy/Caddyfile` - HTTPS for `SITE_ADDRESS` (`<ip-with-dashes>.sslip.io` works without buying a domain).
* The server needs **no raw csv files**: upload `warehouse.duckdb` (built with `PUBLIC_MODE=true`)
  and run `bootstrap.py` there, which trains models and builds the index with the server's own
  library versions.

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml run --rm api python scripts/bootstrap.py
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```
