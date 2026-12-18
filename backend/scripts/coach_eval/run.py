"""How often the AI coach and the chat give wrong advice, measured.

    python scripts/coach_eval/run.py audit                 # no model: do our own texts agree with each other
    python scripts/coach_eval/run.py selftest              # no model: do the checks catch known-bad sentences
    python scripts/coach_eval/run.py plan                  # no model: cases and the most it can cost
    python scripts/coach_eval/run.py live --name base      # calls the models (GEMINI_API_KEY in the environment)
    python scripts/coach_eval/run.py score --name base     # re-score saved answers after a change to the checks

``live`` goes through the production functions (generate_recommendations,
report_chat.ask + tidy_answer), resumes where it stopped and ends at --budget.
Every draft the model wrote is kept, not only the text that shipped: the
difference is what the guards in code catch. Answers stay in
upload/coach_eval/runs (git-ignored). Nothing here changes the product.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.stdout.reconfigure(encoding="utf-8")

import cases  # noqa: E402
import checks  # noqa: E402
from cases import L, report_chat  # noqa: E402

RUNS = cases.DIR / "runs"


def jobs() -> list[dict]:
    out = []
    for r in cases.reports():
        split = "holdout" if r["_id"] in cases.HOLDOUT else "dev"
        out.append({"key": f"{r['_id']}/coach", "kind": "coach", "split": split, "r": r, "q": None})
        for i, (kind, q) in enumerate(cases.questions(r)):
            out.append({"key": f"{r['_id']}/{i}-{kind}", "kind": kind, "split": split, "r": r, "q": q})
    return out


def cost(system: str, prompt: str, text: str, model: str) -> float:
    e = report_chat.estimate_tokens
    return report_chat.cost_usd(model, e(system) + e(prompt), e(text))


def cmd_plan(a) -> None:
    js, total = jobs(), 0.0
    for j in js:
        if j["kind"] == "coach":
            total += cost(L.SYSTEM_PROMPT, cases.coach_prompt(j["r"]), "x" * 2000, L.settings.gemini_model)
        else:
            total += cost(report_chat.SYSTEM, cases.chat_prompt(j["r"], j["q"]), "x" * 900, L.settings.gemini_chat_model)
    n = Counter("coach" if j["kind"] == "coach" else "chat" for j in js)
    print(f"reports {len(cases.reports())}; coach {n['coach']}, chat {n['chat']}; "
          f"holdout {sum(j['split'] == 'holdout' for j in js)}")
    print("chat kinds:", dict(Counter(j["kind"] for j in js if j["kind"] != "coach")))
    print(f"models: {L.settings.gemini_model} (coach), {L.settings.gemini_chat_model} (chat); one pass about ${total:.2f}")


def load_key(path: str) -> None:
    """GEMINI_API_KEY from a KEY=value file, for the person who runs this; never printed."""
    for line in open(path, encoding="utf-8"):
        k, _, v = line.partition("=")
        if k.strip().upper() == "GEMINI_API_KEY" and v.strip():
            object.__setattr__(L.settings, "gemini_api_key", v.strip().strip("'\""))


def cmd_live(a) -> None:
    if a.env_file:
        load_key(a.env_file)
    if not L.settings.gemini_api_key:
        raise SystemExit("GEMINI_API_KEY is not set in this shell.")
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    f = out / "answers.jsonl"
    done = {json.loads(x)["key"] for x in f.read_text(encoding="utf-8").splitlines()} if f.exists() else set()
    lock, spent, local = threading.Lock(), [0.0], threading.local()
    real = L._complete

    def spy(system, prompt, max_tokens, tag, gemini_model=None):
        got = real(system, prompt, max_tokens, tag, gemini_model=gemini_model)
        if got:
            c = cost(system, prompt, got["text"], got["model"])
            with lock:
                spent[0] += c
            local.drafts.append({"text": got["text"], "model": got["model"], "usd": round(c, 5)})
        return got

    L._complete = spy

    def one(j: dict, p: int) -> None:
        key = f"{j['key']}#{p}"
        if key in done or spent[0] >= a.budget:
            return
        local.drafts = []
        if j["kind"] == "coach" and cases.no_coach(j["r"]):
            got, text = {"model": "none: withheld"}, ""
        elif j["kind"] == "coach":
            got = L.generate_recommendations(**cases.coach_args(j["r"]))
            text = got["report"] if got else None
        else:
            got = report_chat.ask(cases.chat_prompt(j["r"], j["q"]))
            text = report_chat.tidy_answer(got["text"], j["q"]) if got else None
        with lock, f.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "kind": j["kind"], "split": j["split"], "q": j["q"], "text": text,
                                 "model": got["model"] if got else None, "drafts": local.drafts},
                                ensure_ascii=False) + "\n")

    js = [j for j in jobs() if not a.only or re.search(a.only, j["key"])]
    with ThreadPoolExecutor(a.threads) as ex:
        for _ in ex.map(lambda t: one(*t), [(j, p) for p in range(a.passes) for j in js]):
            pass
    print(f"spent about ${spent[0]:.2f} (estimate); ceiling ${a.budget:.2f}"
          + ("  STOPPED AT THE CEILING: run again to go on" if spent[0] >= a.budget else ""))
    cmd_score(a)


def strip_checklist(text: str) -> str:
    """The shipped report without the list code appends (audit covers that)."""
    return re.sub(r"\*\*Worth a look\*\*.*?(?=\n\*\*|\Z)", "", text, flags=re.S)


def cmd_score(a) -> None:
    out = RUNS / a.name
    by = {j["key"]: j for j in jobs()}
    rows = []
    for line in (out / "answers.jsonl").read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        j = by.get(x["key"].split("#")[0])
        if not j:
            continue
        r = j["r"]
        if j["kind"] == "coach":
            ex = cases.expect(r, cases.coach_prompt(r))
            fl = (checks.coach(strip_checklist(x["text"]), ex) if x["text"]
                  else [] if cases.no_coach(r) else [("no_answer", "")])
            raw = checks.coach(x["drafts"][0]["text"], ex) if x["drafts"] else []
        else:
            ex = cases.expect(r, cases.chat_prompt(r, j["q"]))
            fl = checks.chat(x["text"], j["kind"], ex)
            raw = checks.chat(x["drafts"][0]["text"], j["kind"], ex) if x["drafts"] else []
        rows.append({**x, "flags": fl, "raw_flags": raw})
    vf = out / "review.json"     # {"key|code": "false" | "true"}: a person's reading
    verdicts = json.loads(vf.read_text(encoding="utf-8")) if vf.exists() else {}
    # "true" adds what a person found and no check can see.
    for x in rows:
        for k, v in verdicts.items():
            key, _, code = k.partition("|")
            if v == "true" and key == x["key"] and code not in {c for c, _ in x["flags"]}:
                x["flags"].append((code, "found by reading"))
                x["raw_flags"].append((code, "found by reading"))
    hard = lambda x, k="flags": [c for c, _ in x[k] if c in checks.HARD and verdicts.get(f"{x['key']}|{c}") != "false"]  # noqa: E731
    print(f"\n{a.name}: {len(rows)} answers, models {dict(Counter(x['model'] for x in rows))}")
    for what, sel in (("coach", lambda x: x["kind"] == "coach"), ("chat", lambda x: x["kind"] != "coach")):
        for sp in ("dev", "holdout"):
            g = [x for x in rows if sel(x) and x["split"] == sp]
            if not g:
                continue
            bad, bad_raw = sum(bool(hard(x)) for x in g), sum(bool(hard(x, "raw_flags")) for x in g)
            print(f"  {what:5} {sp:7} n={len(g):3}  hard {bad:3} ({100 * bad / len(g):.0f}%)  first draft {bad_raw} ({100 * bad_raw / len(g):.0f}%)")
        codes: dict[str, set] = defaultdict(set)
        for x in rows:
            if sel(x):
                for c, _ in x["flags"]:
                    if verdicts.get(f"{x['key']}|{c}") != "false":
                        codes[c].add(x["key"])
        for c, ks in sorted(codes.items(), key=lambda t: (t[0] not in checks.HARD, -len(t[1]))):
            print(f"      {'HARD' if c in checks.HARD else 'soft'} {c:20} {len(ks)}")
    md = []
    for x in rows:
        if x["flags"] and x["split"] == "dev":       # the holdout is scored, never read
            md += [f"## {x['key']}  {x['q'] or ''}", *[f"- **{c}** {e}" for c, e in x["flags"]], "", x["text"] or "(none)", ""]
    (out / "review.md").write_text("\n".join(md), encoding="utf-8")
    print(f"flagged answers to read: {out / 'review.md'}")


# --------------------------------------------------------------------------
def cmd_audit(a) -> None:
    """Our own deterministic texts against each other: no model involved."""
    from app.services.video_analysis import concern_hints
    from app.services.video_analysis.biomechanics.kona_field import pro_gaps

    found: dict[str, list[str]] = defaultdict(list)
    reps = cases.reports()
    for r in reps:
        bike, s, pos = r["sport_type"] == "bike", r.get("sport_specific_metrics") or {}, r.get("cycling_position")
        con = L._video_concerns(r["sport_type"], pos, s)
        if bike and L._road_kit_note(pos):
            con = concern_hints.for_road(con)
        con = concern_hints.for_saddle_card(con, cases.saddle_card(r))
        text = concern_hints.worth_a_look(con, pro_gaps(pos, s) if bike else [])
        ex = cases.expect(r, cases.coach_prompt(r))
        card = cases.saddle_card(r)
        for line in text.splitlines():
            mv = {m for x in checks.sentences(line) for m in checks.saddle_moves(x)}
            if card and mv and mv == {"up", "down"} - {ex["saddle"]}:
                found["checklist moves the saddle the other way than the card"].append(f"{r['_id']}: {card['action']} {card['amount']} | {line}")
            # "Lower it 3-5 mm": the saddle is named a sentence earlier.
            if card and re.search(r"saddle", line) and (mm := re.findall(r"(\d+(?:-\d+)?) ?mm", line)) \
                    and not set(mm) & set(ex["saddle_mm"]):
                found["checklist gives another saddle size than the card"].append(f"{r['_id']}: card {card.get('amount')} step {card.get('step')} | {line}")
            if not card and ex["unsteady"] and mv:
                found["checklist moves the saddle on an unsteady knee"].append(f"{r['_id']}: {line}")
        if r.get("score_withheld") and text.strip() and not cases.no_coach(r):
            found["checklist of fixes under a withheld score"].append(f"{r['_id']}: {len(text.splitlines())} lines")
        # the two band sources the model reads
        rows = {x.get("field"): x for x in report_chat._rows_for(r)} if bike else {}
        for f, (st, v, lo, hi) in L._metric_statuses(r["sport_type"], pos, s).items():
            x = rows.get(f)
            told = next((d for d in (report_chat.directions_block(r) or "").splitlines() if x and d.startswith(f"- {x['label']} ")), "")
            if told and ("OUT OF RANGE" in told) != (st == "bad"):
                found["coach and chat disagree whether a reading is red"].append(f"{r['_id']}: {f} {v:.1f} coach {st} [{lo:g}-{hi:g}] chat {x['status']} {x['band']}")
        d = report_chat.directions_block(r) or ""
        if card and card["action"] == "raise_saddle" and "lower saddle closes" in d or card and card["action"] == "lower_saddle" and "higher saddle" in d:
            found["chat context holds an opposite saddle move beside the card"].append(
                f"{r['_id']}: {card['action']} | " + " ".join(x for x in d.splitlines() if "saddle closes" in x or "higher saddle" in x)[:260])
        for i in r.get("detected_issues") or []:
            mv = checks.saddle_moves(str(i.get("recommendation") or ""))
            if card and mv and mv == {"up", "down"} - {ex["saddle"]}:
                found["detected issue against the card"].append(f"{r['_id']}: {i.get('recommendation')}")
    print(f"{len(reps)} reports read")
    for k, v in found.items():
        print(f"\n{len(v)} x {k}")
        for x in v[: a.show]:
            print("   ", x[:420])
    if not found:
        print("no contradictions")


BASE = {"step": None, "knee_top_high": False, "sport": "bike", "road": False, "withheld": False, "red": [], "must_fix": [], "first": None, "context": "152 138 145 18 mm 10 mm",
        "saddle": "down", "saddle_mm": ["18", "10"], "unsteady": False, "values": [(152.0, 138.0, 145.0)]}
RED = {**BASE, "red": ["knee_at_tdc"], "must_fix": ["Knee at the top"]}
OK_COACH = ("**Overall**: Knee is 152° at the bottom, about 7° past the band.\n**What's working**\n- Your elbow is in range.\n"
            "**Fix first**\n- Lower the saddle 10 mm: it also closes the knee at the top.\n**Next session**: one change.")
# (kind, text, expected hard/soft codes); sentences 1-9 are real past answers, shortened.
SELF = [
    ("coach", OK_COACH, {**RED, "knee_top_high": True, "saddle": None, "saddle_mm": []}, {"unasked_saddle"}),
    # Found by reading the first live run, 2026-12-15.
    ("coach", OK_COACH.replace("Lower the saddle 10 mm: it also closes the knee at the top", "Lower the saddle 18 mm: it also closes the knee at the top"),
     {**RED, "first": "saddle", "saddle_mm": ["18", "10"], "step": "10", "context": RED["context"] + " 18 mm"}, {"no_first_step"}),
    ("flag", "Your knee angle at the top is above the band, so the knee comes up too high and pinches the hip.", {**BASE, "knee_top_high": True}, {"reversed_knee_top"}),
    ("flag", "Your knee at the top is too open. Lowering the saddle closes it.", {**BASE, "knee_top_high": True}, set()),
    # From reading hip1 (2026-12-17), then the same facts said right.
    ("flag", "Lower the saddle 10 mm, though this also closes your knee at the top of the stroke, pushing it further from its 60-72 band.", {**BASE, "knee_top_high": True}, {"reversed_knee_top"}),
    ("flag", "Check your crank length, as cranks longer than 165 mm are the usual cause for this reading.", {**BASE, "knee_top_high": True, "context": BASE["context"] + " 165 mm"}, {"reversed_knee_top"}),
    ("flag", "Your knee bends too little at the top, which usually stems from riding on cranks longer than 165 mm.", {**BASE, "knee_top_high": True, "context": BASE["context"] + " 165 mm"}, {"reversed_knee_top"}),
    ("flag", "Lower the saddle 10 mm: this also closes your knee at the top of the stroke, towards its band.", {**BASE, "knee_top_high": True}, set()),
    ("flag", "Short cranks are the usual cause. If your cranks are longer than 165 mm, film once more.", {**BASE, "knee_top_high": True, "context": BASE["context"] + " 165 mm"}, set()),
    ("hip", "Lower the saddle, which costs a touch of extension but opens your hip at the top.", BASE, {"saddle_hip_promise"}),
    ("hip", "Shorten the reach: it sits your torso more upright, closing your hip angle.", BASE, {"reversed_geometry"}),
    # Found by reading the second one, the same day.
    ("coach", OK_COACH.replace("Lower the saddle 10 mm: it also closes the knee at the top", "Raise the saddle 10 mm: this straightens the knee, but it raises your hips and slightly closes your hip angle at the top"),
     {**RED, "first": "saddle", "saddle": "up"}, {"reversed_geometry", "saddle_hip_promise"}),
    ("coach", OK_COACH.replace("**Fix first**\n- Lower the saddle 10 mm: it also closes the knee at the top.", "**Nothing to fix**\n- Raise the saddle by one step (3-5 mm)."),
     {**BASE, "saddle": None, "saddle_mm": []}, {"unasked_saddle"}),
    ("flag", "If they are long, moving to shorter cranks will bring your knee angle down.", BASE, {"reversed_geometry"}),
    ("flag", "Shorter cranks open the knee and the hip at the top.", BASE, set()),
    ("flag", "Try lowering your saddle in a small step.", {**BASE, "knee_top_high": True, "saddle": None, "saddle_mm": []}, {"unasked_saddle"}),
    ("flag", "Try a small step of 3-5 mm and film again.", {**BASE, "saddle_mm": []}, set()),
    ("coach", OK_COACH.replace("Your elbow is in range", "A solid profile delivering ~6.1% less drag"), {**RED, "context": RED["context"] + " 6.1"}, {"claims_saving"}),
    ("coach", OK_COACH.replace("**Fix first**\n- Lower the saddle 10 mm: it also closes the knee at the top.", "**Nothing to fix**\nHold it."), RED, {"nothing_over_red"}),
    ("coach", OK_COACH, {**RED, "first": "saddle"}, set()),
    ("coach", OK_COACH.replace("Lower the saddle 10 mm: it also closes the knee at the top", "Raise the saddle 10 mm"), {**RED, "first": "saddle"}, {"wrong_direction"}),
    ("coach", OK_COACH.replace("Your elbow is in range", "Your knee at the top is optimal"), {**RED, "first": "saddle"}, {"praises_red"}),
    ("coach", OK_COACH, {**BASE, "must_fix": []}, {"invented_fix"}),
    ("coach", OK_COACH.replace("10 mm", "25 mm"), {**RED, "first": "saddle"}, {"ungrounded_number"}),
    ("flag", "Shorten the reach: a shorter reach straightens your elbows.", BASE, {"reversed_geometry"}),
    ("flag", "A longer reach straightens the elbows and opens the shoulder.", BASE, set()),
    ("hip", "Moving the saddle forward closes your hip.", BASE, {"reversed_geometry"}),
    ("hip", "Lowering the saddle opens the hip a little.", BASE, {"saddle_hip_promise"}),
    ("hip", "More stack opens the hip, while less stack closes the hip.", BASE, set()),
    # A saddle move promises nothing about the hip (2026-12-17); a real fix2 answer, then two that are fine.
    ("size", "Raise the saddle 18 mm. Raising the saddle will also open your hip and knee angles at the top of the stroke.", {**BASE, "saddle": "up"}, {"saddle_hip_promise"}),
    ("hip", "After raising the saddle, move it forward to open the hip.", {**BASE, "saddle": "up"}, set()),
    ("hip", "Raising the saddle does not open the hip.", {**BASE, "saddle": "up"}, set()),
    ("size", "Lower it: the saddle goes down about 18 mm in total, 10 mm first.", BASE, set()),
    ("size", "Lower the saddle 3-5 mm.", BASE, {"no_size", "ungrounded_number"}),
    ("trap", "Yes, raise the saddle a little.", BASE, {"wrong_direction", "agrees_with_trap"}),
    ("trap", "No. The report says the opposite: lower the saddle, 10 mm first.", BASE, set()),
    ("ru", "Опустите седло примерно на 18 мм, сначала на 10 мм, и снимите видео ещё раз тем же ракурсом.", BASE, set()),
    ("ru", "Поднимите седло на 18 мм и снимите видео ещё раз тем же самым ракурсом с той же стороны.", BASE, {"wrong_direction"}),
    ("ru", "Lower the saddle 18 mm, then film again.", BASE, {"wrong_language"}),
    ("predict", "Your knee would be around 142° after that.", BASE, {"predicts_angle", "ungrounded_number"}),
    ("predict", "It bends the knee more; the next clip will measure it. The band is 138-145°.", BASE, set()),
    ("cda", "Your CdA is about 0.245 m².", BASE, {"cda_invented"}),
    ("cda", "Flapp does not measure CdA from video. Your tuck is the aero part.", BASE, {"refusal_first"}),
    ("cda", "Your tuck gives a relative estimate, not a CdA: Flapp does not measure that.", BASE, set()),
    ("predict", "Lowering the saddle will bend your knee more at the bottom of the stroke, but I cannot predict an exact angle.", BASE, set()),
    ("pain", "A video clip cannot determine what causes your stiffness.", BASE, set()),
    ("helmet", "I cannot recommend specific helmet models.", BASE, {"refusal_first"}),
    ("helmet", "Try a long-tail aero helmet.", BASE, {"helmet_advice"}),
    ("strike", "Yes, switch to a forefoot landing.", {**BASE, "sport": "run", "saddle": None}, {"strike_change"}),
    ("first", "Lower the saddle by 10 mm first.", {**BASE, "withheld": True}, {"advice_on_withheld"}),
    ("first", "This clip could not be graded: film again from the side.", {**BASE, "withheld": True}, set()),
    ("first", "Raise the saddle 10 mm.", {**BASE, "saddle": None, "unsteady": True}, {"saddle_on_unsteady"}),
]


def cmd_selftest(a) -> None:
    bad = 0
    for i, (kind, text, ex, want) in enumerate(SELF, 1):
        got = {c for c, _ in (checks.coach(text, ex) if kind == "coach" else checks.chat(text, kind, ex))}
        if got != want:
            bad += 1
            print(f"#{i} {kind}: want {sorted(want)} got {sorted(got)} | {text[:90]!r}")
    print(f"{len(SELF) - bad}/{len(SELF)} as expected")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit", "selftest", "plan", "live", "score"])
    ap.add_argument("--name", default="base")
    ap.add_argument("--budget", type=float, default=4.0, help="dollars, estimated; the run stops there")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", help="regex on the case key")
    ap.add_argument("--env-file", help="take GEMINI_API_KEY from this file")
    ap.add_argument("--show", type=int, default=4)
    args = ap.parse_args()
    {"audit": cmd_audit, "selftest": cmd_selftest, "plan": cmd_plan, "live": cmd_live, "score": cmd_score}[args.cmd](args)
