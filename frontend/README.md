# SportsAlgo — Match Analysis Frontend

Modern React + TypeScript frontend for the SportsAlgo football computer-vision pipeline.

> **Status:** Under review on the `frontend` branch. Do not merge to `main` without Founder approval.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Framework | React 19 + TypeScript |
| Build | Vite 6 + Tailwind CSS v4 |
| Routing | React Router v7 |
| Data fetching | TanStack Query v5 |
| State | Zustand v5 |
| Forms | React Hook Form v7 + Zod |
| Icons | Lucide React |

---

## Application Modules

| # | Module | Route |
|---|---|---|
| A | Dashboard | `/` |
| B | Match Management | `/matches`, `/matches/new`, `/matches/:id` |
| C | Reference Image Library | `/matches/:id/references` |
| D | Video Processing | `/matches/:id/processing` |
| E | Analysis Workspace | `/matches/:id/analysis` |
| F | Human Identity Review | `/matches/:id/review` |
| — | Pipeline Registry | `/pipelines` |

---

## Development Setup

```bash
# 1. Install dependencies
cd frontend
npm install

# 2. Copy env template
cp .env.example .env.local

# 3. Start backend (from repo root)
../.venv_sportsalgo/Scripts/python.exe -m uvicorn src.server:app --port 8000 --reload

# 4. Start frontend dev server
npm run dev
# → http://localhost:5173
```

The Vite dev server proxies `/api/*` requests to `http://localhost:8000`.

---

## Production Build

```bash
npm run build
# Output: dist/
# Served by FastAPI at http://localhost:8000/app/
```

---

## Key Design Principles

- **AI proposes. Evidence supports. Humans verify. The system records.**
- Competition format and player-identification conditions are always **two independent fields**.
- All CV inference runs server-side only — the browser never executes the Python pipeline.
- No identity is auto-confirmed without an explicit human decision.
- Demo data is clearly labelled (seeded in SQLite on first backend start).

---

## API Integration

The frontend communicates exclusively with the FastAPI backend at `/api`.

| Group | Endpoints |
|---|---|
| Health | `GET /api/health` |
| Dashboard | `GET /api/dashboard/stats` |
| Matches | `GET/POST /api/matches`, `GET/DELETE /api/matches/:id` |
| Video | `POST /api/matches/:id/video` |
| Processing | `POST /api/matches/:id/process`, `GET /api/jobs/:id` |
| Reference Images | `GET/POST /api/matches/:id/reference-images` |
| Analysis | `GET /api/matches/:id/analysis`, `GET /api/matches/:id/tracklets` |
| Human Review | `GET/POST /api/matches/:id/reviews` |
| Pipelines | `GET /api/pipelines` |

---

## Branch Policy

This branch (`frontend`) is isolated from `main`.
**Do not merge until Founders explicitly approve the PR.**
