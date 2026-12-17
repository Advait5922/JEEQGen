#!/usr/bin/env bash
# Initialise git and push ONLY whitelisted project files (never .env, PDFs, .tex, databases, student images).
set -euo pipefail
REPO_URL="${1:-https://github.com/Advait5922/JEEQGen.git}"
cd "$(dirname "$0")"
[ -d .git ] || git init -b main
git add agents config db prompts static templates web tests eval surveys surveys_src tools .github \
        run.py requirements.txt requirements-rag.txt requirements-dev.txt Dockerfile .dockerignore .gitignore \
        .env.example render.yaml README.md SURVEY_PLAN.md publish.sh data/.gitkeep data/chroma_db/.gitkeep
git status --short | head -40
git -c user.name="${GIT_AUTHOR_NAME:-Advait}" -c user.email="${GIT_AUTHOR_EMAIL:-advait@users.noreply.github.com}" \
    commit -m "JEEQGen v3: verified grading, verified question generation, learning profile, surveys, free deploy" || true
git remote get-url origin >/dev/null 2>&1 || git remote add origin "$REPO_URL"
git push -u origin main
