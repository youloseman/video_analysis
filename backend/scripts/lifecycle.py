#!/usr/bin/env python
"""The lifecycle letters, by hand: look at them, send yourself the set, see the plan.

    # every letter on one page, with who gets it and when (no database, no mail)
    python scripts/lifecycle.py --preview out.html

    # the real thing in a real inbox: every letter, as it will be sent
    # (needs the app's EMAIL_* variables; nothing is recorded anywhere)
    python scripts/lifecycle.py --send-samples you@example.com
    python scripts/lifecycle.py --send-samples you@example.com --only welcome_no_clip,paid_checkin
    python scripts/lifecycle.py --send-samples admin          # to ADMIN_EMAIL

    # what the engine would do right now on this database (sends nothing)
    python scripts/lifecycle.py --plan

The engine itself runs inside the app every half hour (services/lifecycle.py,
from the grant sweeper) and is switched by LIFECYCLE_MAIL=off|dry|on.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings  # noqa: E402
from app.services import lifecycle as L  # noqa: E402
from app.services import notify  # noqa: E402

SAMPLE_UNSUB = "https://getflapp.com/unsubscribe?u=0&t=sample&list=news"

# For the preview page: the node of the map each letter answers. Russian,
# because the page is read by Artur, not by a customer.
WHO = {
    "welcome_no_clip": ("Новый аккаунт, клипа ещё нет", "через 15 минут после регистрации", "уже есть анализ"),
    "welcome_report": ("Новый аккаунт, первый отчёт готов", "через 15 минут после регистрации", "-"),
    "welcome_failed": ("Новый аккаунт, первый клип не прошёл", "через 15 минут после регистрации", "появился отчёт с оценкой"),
    "fail_help": ("Клип упал или не получил оценку", "через 1 час", "за это время прошёл удачный анализ"),
    "fail_reply": ("Клип не прошёл, новой попытки нет", "через 3 дня", "появился удачный анализ"),
    "noclip_3d": ("Регистрация без единого клипа", "через 3 дня после welcome", "загрузил клип"),
    "reshoot_7d": ("Один отчёт, бесплатный тариф", "через 7 дней после отчёта", "снял второй клип или купил план"),
    "unlock_thanks": ("Купил отчёт за $4", "сразу после оплаты", "-"),
    "review_ordered": ("Купил Coach Notes или Expert Review", "сразу после оплаты", "-"),
    "plan_welcome_enthusiast": ("Оформил Enthusiast", "сразу после оплаты", "-"),
    "plan_welcome_full": ("Оформил Full", "сразу после оплаты", "-"),
    "paid_no_clip": ("Платит, клипа после оплаты нет", "через 3 дня после оплаты", "загрузил клип или план закончился"),
    "paid_checkin": ("Первый отчёт на платном тарифе", "через 3 дня после него", "план закончился"),
    "review_unused": ("В плане есть неиспользованный Expert Review", "через 14 дней после оплаты; существующим при раскладке базы", "ревью заказано"),
    "entry_payer": ("Существующая база: платит сейчас", "один раз, при раскладке базы", "-"),
    "entry_lapsed": ("Существующая база: план закончился", "один раз, при раскладке базы", "снова оформил план"),
    "entry_many": ("Существующая база: 2+ отчёта, бесплатный", "один раз, при раскладке базы", "-"),
    "entry_one": ("Существующая база: один отчёт", "один раз, при раскладке базы", "снял второй клип"),
    "entry_no_clip": ("Существующая база: ни одного клипа", "один раз, при раскладке базы", "загрузил клип"),
    "digest": ("Все, кто берёт предложения: большие изменения за прошлый месяц (changelog, major: yes), "
               "по своему виду спорта и только то, что изменилось после регистрации",
               "раз в месяц, с 1-го числа, по 40 человек в день, не позже 20-го; первый выпуск в январе",
               "в прошлом месяце не было больших изменений, или для человека в них ничего нет"),
}


def _kind_of(name: str) -> L.Letter:
    base = "plan_welcome" if name.startswith("plan_welcome") else "welcome" if name.startswith("welcome") else name
    return L.LETTERS[base]


def rendered(name: str) -> tuple[str, str, str]:
    return L.render(name, L.sample_context(name), unsubscribe=SAMPLE_UNSUB)


def preview(out: Path) -> None:
    cards = []
    for name in L.TEMPLATES:
        subject, _text, body = rendered(name)
        letter = _kind_of(name)
        who, when, stop = WHO[name]
        cls = "помощь, без цен" if letter.cls == L.HELP else "с предложением: не идёт тем, кто оставил галочку пустой"
        cards.append(
            f'<section><h2>{html.escape(name)}</h2>'
            f'<dl><dt>Кому</dt><dd>{html.escape(who)}</dd><dt>Когда</dt><dd>{html.escape(when)}</dd>'
            f'<dt>Не уходит, если</dt><dd>{html.escape(stop)}</dd><dt>Класс</dt><dd>{cls}</dd>'
            f'<dt>Тема</dt><dd><b>{html.escape(subject)}</b></dd></dl>'
            f'<iframe loading="lazy" srcdoc="{html.escape(body, quote=True)}"></iframe></section>'
        )
    page = (
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Flapp lifecycle letters</title>"
        "<style>body{margin:0;padding:24px 16px;background:#F6F5F2;color:#14181F;"
        "font:15px/1.5 -apple-system,'Segoe UI',sans-serif}main{max-width:720px;margin:0 auto}"
        "h1{font-size:24px;margin:0 0 6px}section{margin:28px 0}h2{font:600 13px ui-monospace,Menlo,monospace;"
        "letter-spacing:.06em;text-transform:uppercase;color:#5B6470;margin:0 0 8px}"
        "dl{display:grid;grid-template-columns:auto 1fr;gap:2px 12px;margin:0 0 10px;font-size:14px}"
        "dt{color:#5B6470}dd{margin:0}iframe{width:100%;height:640px;border:1px solid #DEDBD4;background:#fff}</style>"
        f"<main><h1>Письма Flapp по карте пути клиента</h1><p>{len(cards)} писем, как они уйдут. "
        "Данные в письмах примерные.</p>" + "".join(cards) + "</main>"
    )
    out.write_text(page, encoding="utf-8")
    print(f"{len(cards)} letters -> {out}")


def send_samples(to: str, only: set[str] | None) -> int:
    if not notify.email_enabled():
        print("No mail provider configured (EMAIL_PROVIDER / EMAIL_API_KEY / EMAIL_FROM).")
        return 1
    if to == "admin":            # the owner's own address, without typing it
        to = settings.admin_email or ""
        if not to:
            print("ADMIN_EMAIL is not set.")
            return 1
    sent = 0
    for name in L.TEMPLATES:
        if only and name not in only:
            continue
        subject, text, body = rendered(name)
        ok = notify.send_email(
            to, f"[sample] {subject}", text, body,
            sender=settings.lifecycle_from, reply_to=settings.lifecycle_reply_to,
        )
        print("sent  " if ok else "FAILED", name)
        sent += bool(ok)
        time.sleep(0.6)
    print(f"{sent} sent to {to[:2]}***@{to.partition('@')[2]}")
    return 0 if sent else 1


async def show_plan() -> None:
    from app.core.db import SessionLocal, init_db

    await init_db()
    async with SessionLocal() as db:
        print(json.dumps(await L.plan(db), indent=2, ensure_ascii=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", metavar="OUT.html")
    ap.add_argument("--send-samples", metavar="EMAIL")
    ap.add_argument("--only", help="comma-separated template names")
    ap.add_argument("--plan", action="store_true")
    args = ap.parse_args()
    if args.preview:
        preview(Path(args.preview))
        return 0
    if args.send_samples:
        only = {n.strip() for n in args.only.split(",")} if args.only else None
        return send_samples(args.send_samples, only)
    if args.plan:
        asyncio.run(show_plan())
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
