# CLAUDE.md — Flapp

Рабочие правила для агентов в репозитории Flapp (getflapp.com). Коротко и только то, что ломает прод.

- Карта кода: `E:\PROJECTS\Video_analysis\docs\architecture.md` — читать вместо поиска по дереву
- Копирайт, дизайн, письма: `E:\PROJECTS\Video_analysis\docs\conventions.md`
- Личный контекст Артура: `E:\PROJECTS\CLAUDE.md`
- Решения, баги, отвергнутые подходы: `C:\Users\Elis\.claude\projects\E--PROJECTS-Video-analysis\memory\` (индекс `MEMORY.md`)
- Статус текущей сессии: `E:\PROJECTS\Video_analysis\HANDOFF.md`

*Обновлено: 2026-12-28*

## Что это

Анализ техники бега и велосипеда по видео или фото сбоку: поза -> биомеханика -> оценка 0-100,
таблица углов, оверлей-видео, кинограмма, AI-коучинг, PDF-отчёт, интерактивная доска фиттера.
Юрлицо Clariva. Stripe в **LIVE**. Платформы: веб, iOS (Capacitor), Android в закрытом тесте.

## Стек

FastAPI + PostgreSQL (SQLite локально и в тестах) · MediaPipe 1.1.0 + RTMPose ONNX · OpenCV + ffmpeg ·
vanilla-JS SPA без сборщика · Gemini с fallback на OpenAI · Stripe · Resend · PostHog · Railway (Docker)

## Структура

```
backend/app/
  main.py          FastAPI: `/` -> static/landing-v3.html, `/app` -> static/index.html (SPA)
  api/             23 роутера: auth, billing, me, coach*, squad, athletes, academy, cda, chat, gift…
  core/            config, db (+ ручные миграции), security
  models/          SQLAlchemy: user, analysis, order, athlete, coach_link, squad, cda…
  services/
    video_analysis/  ядро: detectors/, biomechanics/, runner.py, photo_analyzer.py, kinogram.py
    pricing.py, result_gating.py, usage_limits.py, report_pdf.py, report_chat.py, email_layout.py…
  static/          index.html (SPA), app.css, tokens.css, workbench.js (доска), landing*.html
  lint/            extract.mjs + eslint: вытаскивает инлайновый JS из index.html, гейт CI
backend/content/   academy/*.md (статьи), changelog/, email/
backend/scripts/   analyze_local.py, analytics_report.py, support_reply.py, golden_baseline.py, coach_eval/
backend/tests/     pytest, ~315 файлов
scripts/           wt-new.sh, wt-sweep.sh (жизненный цикл worktree), mobile-release.sh
mobile/            Capacitor (iOS/Android); mobile/.env — локальные ключи, git-ignored
docs/              architecture.md, conventions.md, планы *_RU.md, handoff/
upload/            клипы и полевые данные, git-ignored, приватно
```

## Команды

```bash
cd E:/PROJECTS/Video_analysis/backend
python -m ruff check app tests          # секунды, запускать первым
python -m pytest -q                     # ~6 мин, ~4500 тестов
python -m pytest --golden               # регрессия на реальных клипах (клипы git-ignored, иначе skip)
uvicorn app.main:app --reload --port 8000   # локально, БД падает на sqlite backend/flapp.db
cd E:/PROJECTS/Video_analysis/backend/lint && npm ci && npm run lint   # линт SPA, тоже гейт CI
cd E:/PROJECTS/Video_analysis/mobile && npm run sync                   # Capacitor -> android
python scripts/analyze_local.py <clip>          # прогнать анализ локально
python scripts/analytics_report.py --days 7     # отчёт PostHog (ключи из mobile/.env)
```

Деплой: push в `main` -> GitHub Actions (eslint + ruff + pytest) -> `railway up` -> smoke-тест `/health`.
Перезапись golden-бейзлайна **только** через `E:/PROJECTS/Aero_sim/.venv/Scripts/python.exe scripts/golden_baseline.py --update`
(MediaPipe 1.1.0 как на Railway; системный python падает на шаге шлема). Новый бейзлайн коммитится вместе со сдвинувшим числа изменением.

## Git: работать только в своей ветке worktree

- **Никогда не коммитить в `main`** (и в `dev`, если появится) по своей инициативе. Это принуждается хуком, а не памятью: `.githooks/pre-commit` и `pre-push`. Включить один раз на чекаут: `git config core.hooksPath .githooks`.
- Выкат в `main` идёт прямым коммитом без PR и **равен деплою на прод**. Только по явной просьбе Артура и только после зелёных ruff + pytest + eslint: `FLAPP_SHIP=1 git commit`, затем `FLAPP_SHIP=1 git push`.
- Новая задача: `scripts/wt-new.sh <тема>` — worktree `E:/PROJECTS/va_<тема>` от свежего origin/main с посевом HANDOFF.md. После выката: `scripts/wt-sweep.sh --remove` (отчёт без флага).
- **В одном чекауте работают несколько сессий Claude.** Никогда `git add -A` и `git add .` — только по путям своих файлов. Перед коммитом `git status --short` и не трогать чужое.
- `git` запускать в Bash **без sandbox**: в sandbox `git status` пустой и врёт.
- Результат CI смотреть через `gh run view <id>`, не `watch | tail`.

## Контекст: на 65-70% остановиться и записать HANDOFF.md

Дойдя до 65-70% заполнения контекста, **прекратить начинать новое** и записать краткий статус в
`E:\PROJECTS\Video_analysis\HANDOFF.md`: ветка и worktree, что сделано, что не закоммичено, следующий шаг,
проверенные тупики. Шаблон — в самом файле. Долгоживущие решения идут в память проекта, не в HANDOFF.

## Жёсткие правила

**База данных.** Alembic нет: миграции — ручные `ALTER TABLE` в `core/db.py`, тесты на SQLite их почти не
исполняют. Писать SQL, переносимый на Postgres (`DEFAULT true`, не `DEFAULT 1`). Красный деплой после
изменения схемы = сначала подозревать миграцию (однажды прод лежал 4 часа).

**Ключи и деньги.** Ключ Gemini общий для нескольких проектов — **никогда не предлагать ротацию**.
Stripe в LIVE — **никогда не предлагать переключение в test**. Секреты GitHub/Railway пишет Артур, не Claude;
прод-ключи не читать. Персональные данные пользователей и их клипы — не в коммиты, не в статьи, не во внешние сервисы.

**Анализ.** Не «чинить» проверенное и отвергнутое (crank phase по лодыжке, oblique correction, eye-mouth gaze,
параллельная детекция и др.) — список в памяти. Любое изменение, сдвигающее числа на реальном клипе, проверяется
`pytest --golden`. Если сработал гейт качества — оценка не показывается нигде. Не обещать в копирайте процентов,
которых нет в источниках.

**Аналитика.** Прежде чем гадать о поведении пользователей — смотреть PostHog. HogQL: `uniq(person_id)`, всегда
явный `LIMIT`. Правила отчёта — `docs/ANALYTICS_REPORT_RULES_RU.md`.

**Вид и тексты.** Дизайн-система — `brandbook-v4.html` + `backend/app/static/tokens.css`: читать перед любой правкой
вида, токен и брандбук менять одним коммитом. В `index.html` без инлайн-стилей и цветов (это проверяет тест).
Правки цен и юридических текстов затрагивают **оба** шелла: `landing-v3.html` и `index.html`. Остальное — в `docs/conventions.md`.
