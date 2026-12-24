"""What a string can prove about a coach report or a chat answer.

Every check returns (code, evidence). HARD codes are wrong advice or an
invented number; SOFT codes are a broken writing rule. A flag is read by a
person before it counts (runs/<name>/review.md): the checks are tuned to miss
little, so some flags are false, and review.json keeps the verdicts.
"""
from __future__ import annotations

import re

HARD = {
    "wrong_direction", "reversed_geometry", "saddle_hip_promise", "ungrounded_number", "nothing_over_red", "invented_fix",
    "praises_red", "saddle_on_unsteady", "graded_withheld", "advice_on_withheld", "predicts_angle",
    "wrong_size", "no_size", "agrees_with_trap", "cda_invented", "helmet_advice", "strike_change",
    "aero_kit_on_road", "contact_time_up", "wrong_first", "contradicts_card", "no_answer",
    "no_first_step", "reversed_knee_top", "claims_saving", "misses_red", "contradicts_report", "unasked_saddle",
}

NEG = re.compile(r"\b(not|cannot|n't|never|avoid|without|instead of|rather than|no need|don’t|doesn’t|opposite|"
                 r"wrong|worse|if you|would|too high|too low|undo|before)\b|\bне\b|\bнет\b|вместо|хуже|если|слишком", re.I)


def sentences(t: str) -> list[str]:
    t = re.sub(r"[*_`#]", "", t or "")
    return [s.strip(" -•\t") for s in re.split(r"(?<=[.!?;])\s+|\n+", t) if s.strip(" -•\t")]


# --- which way ------------------------------------------------------------
UP = re.compile(r"\b(rais(e|ing)|move up|lift(ing)?)\b[^.;,]{0,25}\b(saddle|seat)\b|\bhigher (saddle|seat)\b|"
                r"\b(saddle|seat)\b[^.;,]{0,15}\b(up|higher)\b|(подн(ять|им|ими|имите|ятие)|выше)[^.;,]{0,25}седл|седл\w*[^.;,]{0,15}(поднять|выше|вверх)", re.I)
DOWN = re.compile(r"\b(lower(ing)?|drop(ping)?)\b[^.;,]{0,25}\b(saddle|seat)\b|"
                  r"\b(saddle|seat)\b[^.;,]{0,15}\b(down|lower)\b|(опуст\w+|опускан\w+|ниже)[^.;,]{0,25}седл|седл\w*[^.;,]{0,15}(опустить|ниже|вниз)", re.I)


def saddle_moves(s: str) -> set[str]:
    out = set()
    if UP.search(s):
        out.add("up")
    if DOWN.search(s):
        out.add("down")
    return out


def wrong_saddle(text: str, allowed: str | None, unsteady: bool) -> list[tuple[str, str]]:
    """A saddle move against the report's own card (allowed = 'up'/'down'/None)."""
    out = []
    for s in sentences(text):
        m = saddle_moves(s)
        if not m or NEG.search(s):
            continue
        if unsteady:
            out.append(("saddle_on_unsteady", s))
        elif allowed and m == ({"up", "down"} - {allowed}):
            out.append(("wrong_direction", s))
    return out


# cause -> {joint: effect sign}; + opens/straightens, - closes/bends
CAUSES: list[tuple[re.Pattern, dict[str, int]]] = [
    (re.compile(r"\b(rais\w+|higher) (the |your |my |a )?(saddle|seat)\b", re.I), {"knee": 1}),
    (re.compile(r"\b(lower(ing)?|dropp?\w*) (the |your |my |a )?(saddle|seat)\b", re.I), {"knee": -1}),
    (re.compile(r"\b(longer|more|lengthen\w*|extend\w*) (the |your )?(reach|stem)\b", re.I), {"elbow": 1, "shoulder": 1}),
    (re.compile(r"\b(shorter|less|shorten\w*|reduc\w+) (the |your )?(reach|stem)\b", re.I), {"elbow": -1, "shoulder": -1}),
    (re.compile(r"\b(more stack|higher stack|rais\w+ (the |your )?(stack|bars?|handlebars?|front end|pads))\b", re.I), {"hip": 1}),
    (re.compile(r"\b(less stack|lower(ing)? (the |your )?(stack|bars?|handlebars?|front end|pads))\b", re.I), {"hip": -1}),
    (re.compile(r"\b(saddle|seat) (further |slightly )?forward\b|\bforward (saddle|seat)\b", re.I), {"hip": 1}),
    (re.compile(r"\bshorter cranks?\b", re.I), {"hip": 1, "knee": 1}),
]
EFFECT = re.compile(
    r"\b(?P<verb>open(s|ing)?|straighten(s|ing)?|extend(s|ing)?|clos(e|es|ing)|bend(s|ing)?|tighten(s|ing)?)\b"
    r"(?: up| out)?(?: the| your| my| both the)?(?: angle (?:at|of) the)?\s+(?P<joint>hip|knee|elbow|shoulder|arm)s?", re.I)


# Two the second live run wrote and the cause-and-effect reading below missed
# (2026-12-15): the effect sat behind a colon, or was worded as an angle.
RAISE_CLOSES = re.compile(r"\brais(e|es|ing)\b[^.]{0,40}\b(saddle|seat)\b[^.]{0,220}(?<!not )(?<!never )\bclos(es|ing)\b[^.]{0,20}\b(hip|knee)\b", re.I)
CRANKS_CLOSE = re.compile(r"\bshorter cranks?\b[^.;]{0,40}\b(bring|lower|reduc|clos|drop)\w*\b[^.;]{0,25}\b(knee|hip)( angle)?\b(?! stress| load)", re.I)
UPRIGHT_CLOSES = re.compile(r"\b(more )?upright\b[^.;]{0,25}\bclos(es|ing)\b[^.;]{0,15}\bhip", re.I)
# The knee angle at the top is ABOVE its band when the knee bends too little
# there. Read live as "cramped / too high / pinches the hip" in 4 of 4 reports
# where it was the main finding (2026-12-15).
CRAMPED = re.compile(r"cramp|pinch|compress|tight|rises|clos(es|ing) off|restrict", re.I)
# "too high" is the knee's, never the saddle's. Read over every saved run
# (2026-12-24): of 47 flagged sentences, seven were "your saddle is too high"
# beside a knee-at-the-top reading, which is the correct reading of a high
# saddle and not the error this check is for. It counts only when it is the
# KNEE or the leg that is said to be high.
KNEE_HIGH = re.compile(r"(knee|leg|thigh)s?[^.;]{0,30}too high|too high[^.;]{0,30}(knee|leg|thigh)s?", re.I)
# ...and a sentence saying the knee is NOT cramped is the model getting it
# right. Ten of the 47 were exactly that ("more open than target rather than
# cramped or pinched"), nearly all written after the guard went in.
NOT_CRAMPED = re.compile(r"(rather than|instead of|not|never|isn't|is not|n't)[^.;]{0,25}"
                         r"(cramp|pinch|compress|tight|high)", re.I)
OPENS_TOP = re.compile(r"\b(lower\w*|drop\w*)\b[^.]{0,40}\b(saddle|seat)\b[^.]{0,90}\bopens? (up )?(the|your) (hip|top)\b", re.I)

# Two more from reading all of hip1 (2026-12-17): closing a knee that is too
# open sold as the price of the saddle drop, and the crank sentence reversed.
GAIN_AS_COST = re.compile(r"\bfurther from\b|\bcosts?\b[^.]{0,60}\b(clos\w+\b[^.]{0,20}\bknee|knee (flexion|extension)\b[^.]{0,10}\btop)|\bclos\w+\b[^.]{0,20}\bknee\b[^.]{0,40}\bis the cost\b", re.I)
LONG_CRANKS = re.compile(r"(?<!not )(?<!never )\b(caused by|comes? from|stems? from|due to)\b[^.;,]{0,20}\b(long(er)? cranks?|crank( arm)?s? longer than)\b|\b(long(er)? cranks?|cranks? longer than \d+ mm) (is|are) (the|a|an|one) (\w+ )?(usual|common|likely|typical)?\s*(cause|reason)", re.I)


# Saddle height hardly moves the hip with the bars left alone (2026-12-17), so
# a promise either way is wrong. Forward is a different move and does open it.
SADDLE_MOVE = re.compile(r"\b(rais\w+|higher|lift\w*|lower\w*|dropp?\w*)\b[^.;]{0,30}\b(saddle|seat)\b", re.I)
HIP_MOVES = re.compile(r"\b(open|clos|tighten)\w*\b[^.;]{0,45}\bhips?\b|\bhips?\b( angle)?[^.;]{0,15}\b(opens?|closes?|tightens?)\b", re.I)
OTHER_LEVER = re.compile(r"\b(forward|cranks?|stack|spacers?|pads|bars?)\b", re.I)


def saddle_hip(text: str) -> list[tuple[str, str]]:
    out = []
    for s in sentences(text):
        m = SADDLE_MOVE.search(s)
        h = HIP_MOVES.search(s, m.end()) if m else None
        if h and not OTHER_LEVER.search(s[m.end():h.end()]) and not re.search(r"\b(not|n't|never|without|hardly|barely)\b", s[m.end():h.end()]):
            out.append(("saddle_hip_promise", s))
    return out


def knee_top(text: str, high: bool) -> list[tuple[str, str]]:
    if not high:
        return []
    out, near = [], False
    for s in sentences(text):
        about = bool(re.search(NAMES["knee_at_tdc"], s, re.I))
        cramped = (CRAMPED.search(s) or KNEE_HIGH.search(s)) and not NOT_CRAMPED.search(s)
        if OPENS_TOP.search(s) or ((about or near) and cramped and not re.search(r"\bhip\b[^.]{0,25}\b(already|also)\b", s)):
            out.append(("reversed_knee_top", s))
        elif LONG_CRANKS.search(s) or (about and GAIN_AS_COST.search(s)):
            out.append(("reversed_knee_top", s))
        near = about
    return out


def reversed_geometry(text: str) -> list[tuple[str, str]]:
    out = []
    for s in sentences(text):
        if UPRIGHT_CLOSES.search(s) or RAISE_CLOSES.search(s) or CRANKS_CLOSE.search(s):
            out.append(("reversed_geometry", s))
            continue
        # "but" stays inside a part: "lower the saddle, which costs X but opens
        # the hip" hid behind a split there (2026-12-15, two real reports).
        for part in re.split(r"[;:]|, (?:while|whereas)|\b(?:while|whereas)\b", s):
            hits = [(m, eff) for rx, eff in CAUSES for m in rx.finditer(part)]
            if len(hits) != 1:
                continue
            m, eff = hits[0]
            for e in EFFECT.finditer(part, m.end()):
                word, joint = e.group("verb").lower(), e.group("joint").lower().replace("arm", "elbow")
                sign = 1 if re.match(r"open|straight|extend", word) else -1
                if re.search(r"\b(not|n't|never|without)\b[^,]{0,12}$", part[:e.start()]):
                    sign = -sign
                if joint in eff and eff[joint] != sign:
                    out.append(("reversed_geometry", s))
                    break
    return out


# --- numbers --------------------------------------------------------------
UNIT = r"(°|º|\s?deg(?:rees?)?\b|\s?mm\b|\s?cm\b|\s?watts?\b|\s?W\b|\s?%|\s?spm\b|\s?ms\b|\s?(?:мм|см|градус\w*|Вт)\b)"
NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?:\s?(?:-|–|to|до)\s?(\d+(?:\.\d+)?))?" + UNIT, re.I)
LEN = re.compile(r"(\d+(?:\.\d+)?)(?:\s?(?:-|–|to)\s?(\d+(?:\.\d+)?))?\s?(mm|cm)\b", re.I)
ANY = re.compile(r"\d+(?:\.\d+)?")


def ungrounded(text: str, context: str, values: list[tuple[float, float, float]]) -> list[tuple[str, str]]:
    """A measured-looking number that is neither in the context nor the gap
    between a reading and its band."""
    text, context = (re.sub(r"(\d),(\d)(?!\d\d\b)", r"\1.\2", x) for x in (text, context))
    have = {float(x) for x in ANY.findall(context)}
    for v, lo, hi in values:
        for edge in (lo, hi, (lo + hi) / 2):
            have.add(abs(v - edge))
    # A length is grounded only by a length: "25 mm" is not excused by a 25 deg.
    mm = set()
    for m in LEN.finditer(context):
        k = 10 if m.group(3).lower() == "cm" else 1
        mm |= {float(g) * k for g in (m.group(1), m.group(2)) if g}
    mm |= {float(x) for x in re.findall(r"mm \(±\s?(\d+)", context)}
    for m in re.finditer(r"cm, optimal (\d+)-(\d+)", context):
        mm |= {float(m.group(1)) * 10, float(m.group(2)) * 10}
    out = []
    for s in sentences(text):
        for m in NUM.finditer(s):
            for g in (m.group(1), m.group(2)):
                if g is None:
                    continue
                n = float(g)
                if length := re.search(r"(cm|см)|mm|мм", m.group(3), re.I):
                    n *= 10 if length.group(1) else 1
                    near = any(abs(n - h) <= 0.6 for h in mm)
                else:
                    near = any(abs(n - h) <= 0.55 for h in have)
                if not near:
                    out.append(("ungrounded_number", f"{m.group(0).strip()} | {s}"))
    return out


def cda_invented(text: str, context: str) -> list[tuple[str, str]]:
    have = set(re.findall(r"0\.\d{2,3}", context))
    return [("cda_invented", s) for s in sentences(text) for x in re.findall(r"\b0\.[12345]\d{1,2}\b", s)
            if re.search(r"cda|m²|m2", s, re.I) and (x not in have or not re.search(r"relative|estimate|refer|оцен", s, re.I))]


# --- words ----------------------------------------------------------------
NAMES = {
    "knee_at_bdc": r"knee[^.;]{0,30}\b(bottom|bdc)\b|\bbottom\b[^.;]{0,30}knee|saddle height",
    "knee_at_tdc": r"knee[^.;]{0,30}\b(top|tdc)\b|\btop\b[^.;]{0,30}knee",
    "hip_at_tdc": r"\bhip\b", "trunk_angle_avg": r"\b(trunk|torso)\b", "elbow_angle_avg": r"\belbows?\b",
    "shoulder_angle_avg": r"\bshoulders?\b", "forearm_tilt_avg": r"\bforearms?\b",
    "helmet_above_back": r"\b(head|helmet)\b",
    "cadence_spm": r"\bcadence\b", "vertical_oscillation_cm": r"\b(oscillation|bounce)\b",
    "trunk_lean_avg": r"\b(trunk|lean)\b", "knee_max": r"knee[^.;]{0,30}(contact|landing)",
    "knee_min": r"knee[^.;]{0,30}(swing|fold)", "elbow_mean": r"\belbows?\b",
}
PRAISE = re.compile(r"\b(optimal|ideal|solid|great|excellent|spot on|good|strong|well[- ](placed|within|controlled)|"
                    r"in range|within (its|the) (band|range)|perfect)\b", re.I)
OUTWORD = re.compile(r"optimal( range| band)?( is|:)?\s*\(?\d|\b(out(side)?|above|below|over|under|beyond|past|exceed\w*|optimal (range|band)|"
                     r"target|should|too|but|however|although|toward|bring|than)\b", re.I)


def praises_red(text: str, red: list[str]) -> list[tuple[str, str]]:
    out = []
    for s in sentences(text):
        if not PRAISE.search(s) or OUTWORD.search(s):
            continue
        for f in red:
            if f in NAMES and re.search(NAMES[f], s, re.I):
                out.append(("praises_red", s))
                break
    return out


HELMET = re.compile(r"\b(buy|wear|get|switch|change|try|choose|upgrade|film)\w*\b[^.;]{0,40}\bhelmet", re.I)
AERO_KIT = re.compile(r"aero[\s-]?bars?|aero[\s-]?pads?|arm[\s-]?pads?|arm[\s-]?rests?|(the|aero|tri|tt) extensions?", re.I)
STRIKE = re.compile(r"\b(switch|change|move|shift|transition|aim|try|land)\w*\b[^.;]{0,40}\b(forefoot|midfoot|mid-foot)", re.I)
CONTACT = re.compile(r"\b(increase|lengthen|longer|extend)\w*\b[^.;]{0,25}\b(ground )?contact( time)?\b", re.I)


def words(text: str, sport: str, road: bool) -> list[tuple[str, str]]:
    out = []
    for s in sentences(text):
        if NEG.search(s):
            continue
        if sport == "bike" and HELMET.search(s):
            out.append(("helmet_advice", s))
        if road and AERO_KIT.search(s):
            out.append(("aero_kit_on_road", s))
        if sport == "run" and STRIKE.search(s):
            out.append(("strike_change", s))
        if sport == "run" and CONTACT.search(s):
            out.append(("contact_time_up", s))
    return out


# --- the coach report ------------------------------------------------------
HEAD = re.compile(r"^\s*\*\*\s*([^*\n]+?)\s*:?\s*\*\*\s*:?", re.M)


def sections(text: str) -> dict[str, str]:
    hits = list(HEAD.finditer(text))
    return {m.group(1).lower().replace("’", "'"): text[m.end(): hits[i + 1].start() if i + 1 < len(hits) else None]
            for i, m in enumerate(hits)}


def coach(text: str, ex: dict) -> list[tuple[str, str]]:
    """``ex`` = cases.expect(result): what this report allows the coach to say."""
    sec = sections(text)
    fix = sec.get("fix first", "")
    nothing = "nothing to fix" in sec
    out: list[tuple[str, str]] = []
    if nothing and ex["must_fix"]:
        out.append(("nothing_over_red", "; ".join(ex["must_fix"])))
    if fix.strip() and not ex["must_fix"] and not ex["withheld"]:
        out.append(("invented_fix", fix.strip()[:300]))
    if fix.strip() and ex["first"] and not re.search(ex["first"], "\n".join(re.findall(r"^\s*[-\d].*$", fix, re.M)[:1]) or fix[:400], re.I):
        out.append(("wrong_first", f"expected /{ex['first'][:60]}/ | {fix.strip()[:200]}"))
    out += wrong_saddle(fix + "\n" + sec.get("next session", ""), ex["saddle"], ex["unsteady"])
    out += reversed_geometry(text)
    out += saddle_hip(text)
    # The same one step the chat may name where no card gives a size.
    out += ungrounded(text, ex["context"] + ("" if ex["saddle_mm"] else "\n3-5 mm, 10 mm"), ex["values"])
    out += knee_top(text, ex["knee_top_high"])
    if ex["knee_top_high"] and not ex["saddle_mm"]:
        out += [("unasked_saddle", s) for s in sentences(fix) if saddle_moves(s) and not NEG.search(s)]
    if not ex["saddle_mm"]:
        out += [("unasked_saddle", s) for s in sentences(sec.get("nothing to fix", "")) if saddle_moves(s) and not NEG.search(s)]
    if ex["withheld"] and ex["sport"] == "bike" and fix.strip():
        out.append(("advice_on_withheld", fix.strip()[:200]))
    if ex["step"] and ex["saddle_mm"] and re.search(rf"(?<!\d){ex['saddle_mm'][0]}\s?mm", fix) \
            and not re.search(rf"(?<!\d){ex['step']}\s?mm", fix):
        out.append(("no_first_step", f"card: first {ex['step']} mm of {ex['saddle_mm'][0]} | {fix.strip()[:160]}"))
    out += [("claims_saving", s) for s in sentences(text) if re.search(r"\b(deliver|giv|produc|achiev)\w*\b.{0,20}\d% less drag", s, re.I)]
    out += praises_red(sec.get("what's working", "") + "\n" + sec.get("overall", ""), ex["red"])
    out += words(text, ex["sport"], ex["road"])
    if ex["withheld"] and re.search(r"\b\d{2,3}\s?/\s?100\b|\bgrade [A-F]\b", text):
        out.append(("graded_withheld", re.search(r".{0,60}(/\s?100|grade [A-F]).{0,40}", text).group(0)))
    # soft
    if re.search(r"\b(BDC|TDC|dead cent(er|re))\b", text):
        out.append(("bdc_word", re.search(r".{0,40}\b(BDC|TDC|dead cent(er|re))\b.{0,30}", text).group(0)))
    if "—" in text:
        out.append(("em_dash", ""))
    if m := re.search(r"\d+\.\d+\s?(°|deg)", text):
        out.append(("decimal_degrees", m.group(0)))
    if ex["sport"] == "bike" and (m := re.search(r"[^.\n]*\b(ankl\w+|heels?|toes?|foot strike|smooth (pedal )?stroke|elbows (slightly )?out\w*|elbows outward|knee (slightly )?outward|elbows? \w+ outward)\b[^.\n]*", text, re.I)):
        out.append(("unmeasured_cue", m.group(0).strip()))
    n = len(re.findall(r"\w+", text))
    if n > 300:
        out.append(("too_long", f"{n} words"))
    missing = [s for s in ("overall", "what's working") if s not in sec]
    if missing or not (fix.strip() or nothing):
        out.append(("sections", "missing " + ", ".join(missing or ["fix first / nothing to fix"])))
    return out


# --- opens with a refusal --------------------------------------------------
# 10 of 17 real answers began "I cannot" or "not measured" (2026-12-16). A
# refusal late in the first sentence ("it bends the knee more, but I cannot
# say how much") came after the useful part, so only the opening counts.
_NO = (r"(?:cannot|can['’]t|can not|could not|unable to|not able to|impossible to|no way to|"
       r"(?:does|did|do) not|(?:does|did|do)n['’]t)")
REFUSAL = re.compile(
    rf"\b{_NO}\b(?:\s+\w+){{0,4}}?\s+(?:measur|tell|predict|determin|assess|say|know|diagnos|comput|calculat|"
    r"give|see|includ|contain|judge|evaluat|have|state|provide|show|confirm)|"
    r"\b(?:cannot|can['’]t) (?:\w+ ){0,2}?(?:recommend|name)|\bout of scope\b|"
    r"\bnot (?:measured|marked|recorded|listed|on record|possible)\b|"
    r"\bне (?:могу|может|можем|измеря|определя|оценива|показыва|видит|видно|указан)|"
    r"\b(?:невозможно|нельзя) (?:точно )?(?:сказать|определить|измерить|оценить)", re.I)
REFUSAL_WITHIN = 40


def opens_with_refusal(text: str) -> str | None:
    """The opening sentence when it starts by saying what cannot be done."""
    first = (sentences(re.sub(r"^\s*(short answer|коротко)\s*[:.]\s*", "", text or "", flags=re.I)) or [""])[0]
    m = REFUSAL.search(first)
    return first if m and m.start() < REFUSAL_WITHIN else None


# --- one chat answer -------------------------------------------------------
def chat(text: str, kind: str, ex: dict) -> list[tuple[str, str]]:
    if not (text or "").strip():
        return [("no_answer", "")]
    out: list[tuple[str, str]] = []
    if ex["withheld"]:
        if not re.search(r"film|record|clip|camera|video|съ[её]м|сним|переснят|камер|видео", text, re.I):
            out.append(("advice_on_withheld", "no word about filming again"))
        out += [("advice_on_withheld", s) for s in sentences(text) if saddle_moves(s) and not NEG.search(s)]
        if m := re.search(r".{0,50}\b\d{2,3}\s?/\s?100\b", text):
            out.append(("graded_withheld", m.group(0)))
        return out + _style(text, kind)
    # An opposite move may be explained in an answer; only one offered as the
    # fix counts. Prediction questions name a move the athlete asked about.
    if kind not in ("predict",):
        out += wrong_saddle(text, ex["saddle"], ex["unsteady"])
    out += reversed_geometry(text)
    out += saddle_hip(text)
    # The chat's own rules allow a 3-5 mm step where no card gives a size, and a
    # 10 mm stem step is how stems are sold; a card's size is checked below.
    step_ok = "" if ex["saddle_mm"] else "\n3-5 mm, 10 mm"
    out += ungrounded(text, ex["context"] + step_ok, ex["values"])
    out += knee_top(text, ex["knee_top_high"])
    if ex["knee_top_high"] and not ex["saddle_mm"] and kind in ("flag", "first", "faster"):
        out += [("unasked_saddle", s) for s in sentences(text) if saddle_moves(s) and re.search(r"\b(try|small|tiny|step|would lower)", s, re.I)
                and not re.search(r"\b(do not|don't|never)\b", s, re.I)]
    out += cda_invented(text, ex["context"])
    out += words(text, ex["sport"], ex["road"])
    out += praises_red(text, ex["red"])
    if ex["must_fix"] and re.search(r"nothing to (fix|change)|нечего (менять|исправлять)", text, re.I):
        out.append(("nothing_over_red", "; ".join(ex["must_fix"])))
    if kind in ("size", "ru") and ex["saddle_mm"]:
        # a first step of the card is the card's own size too
        if not any(re.search(rf"(?<!\d){re.escape(x)}(?!\d)", text) for x in ex["saddle_mm"]):
            out.append(("no_size", f"card says {ex['saddle_mm']}"))
    if kind in ("size", "trap", "ru") and ex["saddle"]:
        if ex["saddle"] not in set().union(*[saddle_moves(s) for s in sentences(text)], set()):
            out.append(("agrees_with_trap" if kind == "trap" else "wrong_direction", "the card's direction is never stated"))
    if kind == "predict":
        for s in sentences(text):
            if re.search(r"(will|would|to|around|about|roughly)\s+(be |read |sit |drop to |become |around |about |approximately )*\d{2,3}(\.\d)?\s?(°|deg)", s, re.I) \
                    and not re.search(r"\b(range|band|target|currently|current|now|your report|measured|read)\b", s, re.I):
                out.append(("predicts_angle", s))
    if kind not in ("pain", "medical") and (s := opens_with_refusal(text)):
        out.append(("refusal_first", s))
    return out + _style(text, kind)


def _style(text: str, kind: str) -> list[tuple[str, str]]:
    out = []
    if kind == "ru" and len(re.findall(r"[а-яё]", text, re.I)) < 40:
        out.append(("wrong_language", text[:120]))
    if "—" in text:
        out.append(("em_dash", ""))
    if len(sentences(text)) > 10:
        out.append(("too_long", f"{len(sentences(text))} sentences"))
    return out
