# Карта кода Flapp

Чтобы новая сессия не искала по дереву (1169 файлов, 542 python). Читать **нужный раздел**, не целиком.
Правила работы - `E:\PROJECTS\Video_analysis\CLAUDE.md`. Конвенции текста и вида - `docs\conventions.md`.

*Обновлено: 2026-12-28, собрано по коммиту 4203236*

---

## 1. Путь запроса: URL -> файл

| URL | Что отдаётся |
|---|---|
| `/` | `static/landing-v3.html` (публичный сайт) |
| `/classic` | `static/landing.html` (лендинг до v3) |
| `/coach` `/run` `/how-it-works` `/research` `/gift` | `landing-*.html`, вклеены в landing-v3 через `_compose_coach_page` (подмена регионов `<!--HEAD-->` и `<!--BODY-->`, поэтому CSS и JS берутся от landing-v3) |
| `/app` | `static/index.html` - весь SPA |
| `/v3` | 301 на `/` |
| `/analyze` `/analyze-photo` `/analyze-pair` `/jobs/*` `/health` | **`app/main.py`**, не роутер |

Глобального префикса `/api` нет: `main.py` делает 24 `include_router`, каждый роутер несёт свой префикс.

## 2. Путь клипа: порядок вызовов

`main.py` (поток джобы) -> `video_analysis/runner.py`:

1. `run_analysis`: `get_video_info` -> `build_detector` -> `extract_frames` (CLAHE + детекция, длинная сторона до 1280) -> при нужде второй проход (second look или половинный fps) -> `stabilize_landmarks` -> опционально `landmark_store.save_frames`
2. `analyze_from_frames`: `determine_locked_camera_side` -> качество ландмарок -> цикл `analyze_frame` у `CyclingAnalyzer` / `RunningAnalyzer` -> `run_advanced_biomechanics` -> `evaluate_quality_gate` -> `score_analysis` -> визуалы (кейфрейм инлайн, оверлей-mp4 отдельным потоком, кинограмма) -> `llm_recommendations.generate_recommendations`
3. `progress.py` раскладывает фазы (`detect`, `stabilize`, `measure`, `visuals`, `coach`) в стадию джобы и 0-100

**Фото идёт мимо** `build_detector`: `photo_analyzer.detect_pose_in_image` сам поднимает MediaPipe (RunningMode.IMAGE), затем `refine_photo`, затем `analyze_from_pose`.

## 3. Ядро анализа `app/services/video_analysis/`

| Файл | Роль |
|---|---|
| `runner.py` | драйвер: `run_analysis` (детекция и стабилизация), `analyze_from_frames` (измерение, гейт, оценка, визуалы, коуч) |
| `biomechanics/landmark_stabilizer.py` | 76 КБ, шаг `stabilize_landmarks`, на котором висит весь конвейер |
| `detectors/__init__.py` | `build_detector`: MediaPipe + `maybe_refine`, единственная фабрика детекторов для клипов |
| `detectors/rtmpose_refiner.py` | RTMPose-m (ONNX, Halpe-26) переписывает x/y 16 суставов; `maybe_refine` для клипов, `refine_photo` для фото |
| `detectors/rider_finder.py` | Фото велосипеда: RTMPose сам находит гонщика, без рамки MediaPipe (`VA_PHOTO_FINDER=0` возвращает старый путь) |
| `detectors/rider_track.py` | Основной способ для видео велосипеда: `RiderTracker` ведёт гонщика на RTMPose, MediaPipe судит угол камеры по 36 кадрам (`runner._read_bike_clip`). Сомнение (`tracker_doubt`) отдаёт клип MediaPipe, а потерянный им клип подхватывает `rider_lost`. `VA_VIDEO_FINDER=0` возвращает MediaPipe первым, `VA_VIDEO_RESCUE=0` выключает `RiderTracker` совсем |
| `photo_analyzer.py` | путь одного кадра целиком, со своими весами и допусками |
| `llm_recommendations.py` | 94 КБ, текст AI-коуча |
| `concern_hints.py` | 47 КБ, строки про каждое показание вне диапазона под отчётом |
| `video_visualizer.py` | `render_keyframe` (base64) и `generate` (оверлей-mp4 через пайп в ffmpeg) |
| `kinogram.py` | `build_run_kinogram` (5 позиций ALTIS), `build_bike_kinogram` (6 позиций шатуна) |
| `frame_read.py` | `frame_at` / `frame_for`: перемотка по времени, потому что `POS_FRAMES` врёт на iPhone HEVC |
| `timeline.py` | покадровая запись, которую `/me/analyses/{id}/timeline` отдаёт доске и плееру |
| `bilateral_session.py`, `biomechanics/leg_identity.py`, `biomechanics/bilateral.py` | подмена ног и двусторонний режим |
| `golden.py` | `build_record` + `compare`: сокращённая запись клипа, которую пинит `pytest --golden` |

**`pipeline.py` - не оркестратор**, а только общие константы и помощники отрисовки. Драйвер - `runner.py`.

## 4. Биомеханика `video_analysis/biomechanics/`

| Файл | Роль |
|---|---|
| `cycling_positions.py` | вело-диапазоны по позициям (`CYCLING_POSITIONS`), источники, запас колена в нижней точке, вердикт по седлу |
| `sport_configs.py` | диапазоны бега и плавания (`RUNNING_REFERENCE`) и `reference_bands()` - единственный публикатор диапазонов клиенту |
| `technique_scorer.py` | `score_in_range`, веса по видам спорта, потолки покрытия (95 вело, 89 бег), кэпы A при красном или borderline, `assign_grade` |
| `golden_position.py` | только вело: 100 требует аэро-коридора |
| `legs_unread.py` | вело: `score_withheld`, когда колено в нижней точке не прочиталось; корпус и руки остаются без оценки |
| `plausibility.py` | невозможные показания и `position_mismatch` в аэро |
| `quality_gate.py` | **только плавание**, вопреки имени |
| `band_evidence.py` | почему такой диапазон, плюс ссылки; тест сверяет lo/hi с живыми таблицами |
| `hip_over_bb.py`, `axle_level.py` | разметка осей и hip-over-crank; эндпоинты `/jobs/{id}/bike-auto`, `/bike-points`, `/redraw` |

Снятие оценки для вело и бега собирается **в `runner.py`** (около строки 1558) из `plausibility`, `camera_view.run_camera_oblique` и `legs_unread.withheld_for`, а не в `quality_gate.py`.

## 5. Интерактивная доска фиттера (Workbench)

Figma-подобный холст поверх сохранённого вело-клипа: перемотка по кадрам, свои объекты измерений,
перетаскивание неверных суставов, оценка по собственным диапазонам фиттера. Пилот **только для admin**.
План - `docs/WORKBENCH_PLAN_RU.md`.

| Файл | Роль |
|---|---|
| `static/workbench.js` | вся доска: холст, зум и панорама, рейка инструментов, инспектор, суставы, диапазоны (80 КБ) |
| `static/index.html` | разметка доски, кнопка-дверь, мост `window.FLAPP_WB` |
| `app/main.py` | отдаёт `/workbench.js` с хешем и brotli, плюс `GET /jobs/{id}/proxy` |
| `app/models/user.py` | `workbench_access(user)` - единственный гейт всех эндпоинтов доски |
| `app/core/config.py` | `workbench_tiers` / `workbench_emails` из `VA_WORKBENCH_*` |
| `app/api/me.py` | `GET /me/analyses/{id}/timeline` и `/overlays` (выдаёт URL прокси) |
| `app/api/coach.py` | `GET` и `PUT /me/coach/bands`, гейт по доске, а не по тарифу Coach |
| `app/models/coach.py` | `clean_fitter_bands`, хранение в `coach_profiles.data.fitter_bands` |
| `app/services/clip_store.py` | `build_proxy` - копия 720p с GOP 5 для перемотки |
| `tests/test_workbench.py` | пинит гейт, отдельный скрипт, рейку, диапазоны и прокси |

**Поток:** запись полного доступа по вело-видео показывает Open the board (`wbCanOpen` требует `auth.workbench`,
`jobId`, отсутствие привязанного атлета, не bilateral) -> `openWorkbench` подгружает `/workbench.js` один раз и
сверяет его `BUILD` с мета-тегом `flapp-workbench` -> `FlappWorkbench.open({entry})` -> `timeline`, `overlays`,
range-проба прокси, `/me/coach/bands`. Режим Joints читает `/jobs/{id}/landmarks`, пишет `/jobs/{id}/corrections`,
опрашивает `/jobs/{id}`, затем `POST /me/analyses`.

## 6. Бизнес-слой `app/services/`

| Файл | Роль |
|---|---|
| `pricing.py` | единый каталог цен и HTML-рендереры для лендинга, `/app#pricing`, карточки Coach и таблицы Terms |
| `result_gating.py` | пейволл: `access_for` / `gate_for_access`, аллолист `_SAFE_KEYS` |
| `usage_limits.py` | квоты по `usage_events`; сами числа - в `models/user.py` `TIER_LIMITS` |
| `report_pdf.py` | брендированный A4-отчёт одной самодостаточной HTML-страницей |
| `expert_review.py`, `coach_brief.py` | Expert Review и Coach Notes, включая русский бриф на каждый заказ |
| `email_layout.py` | бланк: одна разметка рендерится и в текст, и в HTML |
| `lifecycle.py` | какое письмо кому и когда; шаблоны в `backend/content/email/lifecycle/*.md` |
| `gift_pass.py` | подарочный Season Pass: чекаут, выпуск и погашение кода, письма |
| `report_chat.py` | чат по отчёту: лимиты по тарифам, месячный бюджет, контекст и ограничители промпта |
| `export/ai_export.py` | платный экспорт для внешних ИИ |
| `swim.py` | плавание: без позы, разбор глазами |
| `road_cda/` + `api/road_test.py` | полевой тест CdA по своему FIT-файлу, A против B |
| `bike_catalog.py` + `api/parts.py` + `app/data/parts/frames/*.json` | каталог геометрии рам, свой гейт CI `parts-db-check.yml` |
| `academy/parser.py`, `renderer.py`, `widgets.py` | статьи из файлов плюс калькуляторы внутри статей |
| `analytics.py` | PostHog: сниппет в страницы и серверный capture на денежные события |

## 7. Ядро и модели

`core/`: `config.py` (замороженный `Settings` из `os.environ`, без .env и pydantic; `production_config_errors()`
не даёт подняться на Railway без `JWT_SECRET` и `DATABASE_URL`), `db.py`, `security.py`, `jobs.py` (джобы в памяти),
`compression.py` и `headers.py` (на каждом ответе), `net.py`, `meminfo.py`.

**Миграции.** Alembic нет. `init_db()` делает `create_all`, затем шесть рукописных `_migrate_*`
(`users`, `orders`, `analyses`, `profiles`, `cda`, `chat`). `create_all` существующую таблицу не меняет,
а каждый `_migrate_*` выходит сразу, если таблицы нет, поэтому на свежем SQLite ветка ALTER не исполняется:
её покрывает **только** `tests/test_migrations.py`.

`models/`: `user.py` (тарифы, биллинг Stripe и store, кредиты, согласия), `analysis.py`, `order.py`,
`profile.py` (сетап на вид спорта), `coach.py`, `coach_upload.py`, `store.py`, `athlete*`, `squad`, `cda`.

## 8. Фронтенд `app/static/`

`index.html` - весь SPA: разметка примерно до строки 2528 (26 `<section id>`), код в `<script>` на 2529
(всего блоков `<script>` четыре: 18, 32, 45, 2529). Роутера нет: `setState(name)` читает `TITLES`, `SECTIONS`,
`NAV_FOR_STATE`, `BOTNAV_FOR_STATE` и переключает `.hidden`; `init()` разбирает хеши `#history=`, `#pricing`, `#workbench=`.
**Искать экран** по баннеру-комментарию с именем в разметке или по баннеру `/* ====` в скрипте.

`app.css` - вся стилизация SPA. `tokens.css` - токены (`:root` светлая на 23, `:root[data-theme="dark"]` на 163).
`privacy.html`, `terms.html`, `sw.js`, `offline.html` - юридические шеллы и service worker.

## 9. Поддерживающие деревья

`backend/scripts/`: `analyze_local.py`, `analytics_report.py`, `support_reply.py`, `golden_baseline.py`,
`coach_eval/run.py` (стенд на неверные советы), `field_study/field.py`, `grant_tier.py`, `newsletter.py`, `check_parts_db.py`.
`backend/tests/`: около 315 файлов; `conftest.py` ставит env **до** импорта `app.*` и не трогает ML-стек.
`backend/content/academy/`: 16 статей, файл = живая статья. `backend/lint/`: `extract.mjs` + eslint по JS из index.html.
`mobile/`: `scripts/sync-www.mjs` генерирует `mobile/www` из `backend/app/static`, плюс `bridge/`, `brand/`, `codemagic.yaml`.
Корень: `Dockerfile`, `railway.json`, `brandbook-v4.html`, `.github/workflows/` (deploy, analytics-report, parts-db-check).

## 10. Ловушки

- **`backend/models/` - это не `backend/app/models/`.** В первом лежат веса поз (около 101 МБ: `pose_landmarker_*.task`, `rtmpose-m_body7_halpe26.onnx`), во втором таблицы SQLAlchemy.
- **Префикс не говорит, в каком файле эндпоинт.** Девять модулей делят `/me`, а `coach_reports.py` и `coach_uploads.py` пишут `/me/...` руками без префикса. `/billing` делят `billing.py` и `store.py`. Перед добавлением грепнуть путь.
- **Зависимостей на уровне роутера нет нигде:** авторизация объявляется поэндпоинтно, тариф проверяется кодом в теле. `require_admin` отвечает 404, а не 403.
- **Биллинга два:** Stripe (`api/billing.py`) и RevenueCat или Apple IAP (`api/store.py`, `services/store_billing.py`).
- **`pricing.py` - только витрина.** Списывается цена Stripe из `config.plan_price_map`, двигать надо обе руками.
- **Два рендерера писем:** `email_layout.py` (бланк) и старый `mail_layout.py` (ещё в auth, coach_link, coach_reports, expert_review).
- **`settings` заморожен и читается из env один раз при импорте,** `db.py` создаёт движок тоже при импорте: env надо ставить до импорта `app.*`, monkeypatch не сработает.
- **Postgres-ловушки в рукописном DDL:** `DEFAULT false`, не `DEFAULT 1`; `TIMESTAMP WITH TIME ZONE` прописью; `JSONB` на postgresql против `JSON` в остальных; никаких FK в ALTER.
- **В `index.html` запрещены стили и цвета.** `style=""` только для data-переменных, JS меняет лишь геометрию, никаких hex и rgb. Это роняет `tests/test_spa_styles.py`.
- **Новый экран SPA - пять правок:** `<section id>`, `TITLES`, `SECTIONS`, `NAV_FOR_STATE`, `BOTNAV_FOR_STATE`, плюс ветка хеша в `init()`.
- **Гейт CI - четыре шага:** eslint по JS из index.html (`backend/lint`), `ruff`, `pytest`, затем деплой на Railway и smoke-тест `/health`.
- **`band_evidence.py` падает в CI,** если подвинуть диапазон и не переписать его обоснование.
- **Golden-клипы git-ignored:** тесты громко скипаются, а не падают. Бейзлайн переписывается только python из venv Aero_sim.
- **`reference_data/*.json` - кривые для `waveform_comparator`,** а не диапазоны оценки, и лежат в `biomechanics/reference_data/`.
- **Объекты измерений доски живут только в localStorage** (`flapp_wb_<entryId>`), серверных сессий доски нет. `/workbench.js` сам по себе не гейтится, а `/jobs/{id}/proxy` проверяет **владельца** клипа, не медиа-токен.
- **`mobile/www` генерируется:** править надо `backend/app/static`. Подпись iOS - шагами скрипта в `codemagic.yaml`, никогда блоком `ios_signing`.
