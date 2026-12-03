# ShopSphere: 30-day purchase prediction

IT2226 AI Innovation and Deep Learning Project (Y2S2), team Shop Circle.

ShopSphere Global wants to know which customers will buy in the next 30 days, and to help
staff act on it within each country's budget and company policy. This repo holds our
supervised models, the agents that use them, and the staff dashboard.

| Member | Owns |
|---|---|
| Egus (lead) | `models/egus/` |
| Pravin | `models/pravin/` |
| Mahdiya | `models/mahdiya/` |
| Xin Ying | `models/xinying/` |

**PR1 bake-off (19 Nov 2026):** won by Egus's GRU + MLP (`models/egus/`), which is now the team base
model. Agent owners for Progress Review 2: to be confirmed.

## For assessors: where to find each member's work
Each member's model folder starts with a README that lists their files. In shared folders
(`data_prep/`, `docs/slides/`, `docs/ai_use_logs/`), file names start with the member's name.
Each member's commits: GitHub → Insights → Contributors, or `git log --author="<github name>"`.

| Member | Model (start here) | Data cleaning part | AI Use Log |
|---|---|---|---|
| Egus | [`models/egus/README.md`](models/egus/README.md): GRU + MLP, team base model | [`data_prep/egus/personA_browsing.ipynb`](data_prep/egus/personA_browsing.ipynb) (browsing tables) | [`docs/ai_use_logs/egus.md`](docs/ai_use_logs/egus.md) |
| Xin Ying | [`models/xinying/README.md`](models/xinying/README.md): TabularNN | *to add* | [`docs/ai_use_logs/xinying.md`](docs/ai_use_logs/xinying.md) |
| Mahdiya | [`models/mahdiya/`](models/mahdiya/): TabNet | *to add* | *to add* |
| Pravin | [`models/pravin/`](models/pravin/) | *to add* | *to add* |
| Team | [`models/baseline_lgbm/`](models/baseline_lgbm/): baseline `02` | [`data_prep/master_cleaning_script/01_data_cleaning_pipeline.ipynb`](data_prep/master_cleaning_script/01_data_cleaning_pipeline.ipynb) | – |

## Folder layout

```
data/            NOT committed. shopsphere.db, train.csv, test.csv go here locally
data_prep/       notebooks and scripts that clean the raw data pack and build shopsphere.db
shared/          code every model uses
models/          one folder per model, same rules for all (see models/README.md)
  baseline_lgbm/   team baseline 02: every model is compared with this
  egus/ pravin/ mahdiya/ xinying/
    notebooks/ results/ weights/ (weights not committed)
evaluation/
  models/        bake-off: every model scored the same way against the baseline
  agents/        agent test cases and results
agents/          targeting/ compliance/ analytics/ + llm/ (shared LLM wrapper)
dashboard/       Streamlit app for staff
deploy/          Dockerfile and scoring service (PR2 and Final)
outputs/         precomputed scores, weekly contact lists, approval/audit log
submissions/     test-set submissions
tests/           repo-wide tests
docs/            AI Use Logs, meetings, specs, reports, slides, ethics
```

## Rules everyone follows

1. **Data cutoff.** The data pack is as at 30 Sep 2024 and the target is a purchase between
   1 and 30 Oct 2024. No feature may use data dated after 30 Sep 2024.
2. **Validation.** Bake-off results are reported on the team's 80/20 stratified holdout
   (seed 42, 12,800 customers). `test.csv` is never used for validation or model choice.
3. **Metrics.** Primary metric: precision@k, with k from the weekly retention budget.
   ROC-AUC and PR-AUC are reported alongside. Bake-off rule: highest ROC-AUC change + PR-AUC change
   over baseline `02`, with results in the `metrics.json` format.
4. **Nothing large or secret in Git.** Data stays in `data/`. Model weights are shared as a zip on
   a GitHub Release and linked from the model's README. API keys go in `.env`, never in code.
5. **Commits.** Commit from your own account, small and often, with clear messages. Work produced
   mostly by an AI tool goes in its own commit and matches an entry in your AI Use Log
   (`docs/ai_use_logs/<name>.md`).
6. **Branches.** Work on a branch named `<name>/<topic>` (e.g. `pravin/xgboost`) and open a
   pull request into `main`. Changes to `shared/` need a review from the team.

## Setup

```
git clone https://github.com/PravinRram/ShopSphere.git
cd ShopSphere
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env
```

Put the data pack in `data/` (see `data/README.md`). To use a trained model, download its
weights zip from the repo's Releases page and unzip it into that model's `weights/` folder.

## Where things stand

| Milestone | Week | Status |
|---|---|---|
| Idea Presentation | 3 | done |
| Progress Review 1: supervised model | 5 | done (19 Nov 2026); bake-off won by `models/egus/` |
| Progress Review 2: Gen AI / agentic capability | 14 | next |
| Final presentation, report, code and version history | 18 | |
