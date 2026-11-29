"""A free photo report can be bought for $4, like a clip's (Artur, 2026-11-28).

A rider who changes the position once a quarter wants that one report, not a
plan (David, NZ: "I am not going to attempt a bike position adjustment more
than once per quarter"). The photo had no $4 offer because the server never
held its report: the free route drew the picture without numbers and kept
nothing. Photos are also the cheapest thing to upload and most are never
bought, so what is held for a sale has to be small and cost nothing:

* a free bike photo is analysed exactly as before (one pass, picture without
  numbers); what a sale would open is held under a token
  (services/photo_stash): the numbers already measured, the pose, and ONE
  frame with the numbers on, drawn on a copy no wider than 1080 px;
* no LLM call until somebody may read the coaching: it is written on unlock,
  with the photo's own prompt;
* the upload itself is not kept (privacy policy: "Uploaded photo: not
  stored"); the held frame is the annotated still a saved analysis keeps;
* the history save hands the token back and the row takes the result,
  owner-checked, never after the report was bought;
* a withheld score is not for sale.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from app.api import billing, me
from app.models.analysis import Analysis
from app.models.user import TIER_STARTER
from app.services import photo_stash
from app.services.result_gating import ACCESS_FULL, ACCESS_TEASER

SPA = Path(__file__).resolve().parents[1] / "app" / "static" / "index.html"
NUMBERED = "data:image/jpeg;base64,TlVNQkVSUw=="


@pytest.fixture(autouse=True)
def _empty_stash():
    photo_stash.clear()
    yield
    photo_stash.clear()


def _photo_result(**over):
    res = {
        "sport": "bike", "camera_side": "right", "cycling_position": "triathlon",
        "angles": {"knee": 140.0, "hip": 45.0},
        "angles_with_context": {"knee": {"value": 140.0, "status": "good"}},
        "score": {"overall_score": 92, "grade": "A"},
        "thumbnail_base64": NUMBERED, "warnings": [],
    }
    res.update(over)
    return res


# --------------------------------------------------------------------------
# The stash
# --------------------------------------------------------------------------
def test_a_held_result_is_only_for_the_account_it_was_issued_to():
    token = photo_stash.put(1, {"x": 1})
    assert photo_stash.get(1, token) == {"x": 1}
    assert photo_stash.get(2, token) is None
    assert photo_stash.get(1, "nope") is None
    assert photo_stash.get(1, None) is None


def test_a_held_result_expires(monkeypatch):
    token = photo_stash.put(1, {"x": 1})
    real = time.time
    monkeypatch.setattr(photo_stash.time, "time", lambda: real() + photo_stash.TTL_SECONDS + 1)
    assert photo_stash.get(1, token) is None


def test_the_stash_has_a_ceiling(monkeypatch):
    monkeypatch.setattr(photo_stash, "MAX_ENTRIES", 3)
    first = photo_stash.put(1, {"n": 0})
    for n in range(1, 5):
        photo_stash.put(1, {"n": n})
    assert photo_stash.get(1, first) is None


# --------------------------------------------------------------------------
# The photo route: hold the full result, hand back the numberless frame
# --------------------------------------------------------------------------
main = None


def _main():
    global main
    if main is None:
        main = pytest.importorskip("app.main", reason="needs the analysis stack")
    return main


def _real_photo_and_pose():
    from tests.test_photo_corrections import _photo_bytes, _pose_result

    from app.services import photo_corrections as PC

    photo = _photo_bytes()
    return photo, PC.build_pose_blob(photo, _pose_result(photo))


class _U:
    id = 4242
    tier = TIER_STARTER


def _size(data_uri: str) -> tuple[int, int]:
    import base64

    import cv2
    import numpy as np

    raw = base64.b64decode(data_uri.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return img.shape[1], img.shape[0]


def test_the_report_frame_is_drawn_small_from_the_pose():
    """No model pass, and no wider than the cap whatever the upload was."""
    import cv2
    import numpy as np

    from tests.test_photo_corrections import _pose_result

    from app.services import photo_corrections as PC

    big = np.random.default_rng(0).integers(40, 200, size=(1800, 2700, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", big)
    assert ok
    photo = buf.tobytes()
    blob = PC.build_pose_blob(photo, _pose_result(photo))
    frame = PC.report_frame(photo, "bike", "triathlon", blob)
    assert frame.startswith("data:image/")
    assert max(_size(frame)) == PC.REPORT_FRAME_MAX_SIDE
    # A pose issued for the other sport draws nothing.
    assert PC.report_frame(photo, "run", None, blob) is None


async def test_a_free_bike_photo_is_held_with_its_numbers_and_one_small_frame():
    m = _main()
    photo, blob = _real_photo_and_pose()
    result = _photo_result(pose=blob, thumbnail_base64="data:image/jpeg;base64,TUFTS0VE")
    token = await m._hold_free_photo(_U(), photo, "bike", result, focus="knee")
    assert token
    held = photo_stash.get(_U.id, token)
    assert held["kind"] == "photo" and held["focus"] == "knee"
    assert held["angles"] == {"knee": 140.0, "hip": 45.0}
    # One picture, drawn here with the numbers on: not the reader's numberless one.
    assert held["thumbnail_base64"].startswith("data:image/")
    assert held["thumbnail_base64"] != result["thumbnail_base64"]
    assert "keyframe_base64" not in held
    # The free reader's own result is untouched.
    assert result["thumbnail_base64"] == "data:image/jpeg;base64,TUFTS0VE"


async def test_a_withheld_photo_is_not_for_sale():
    m = _main()
    photo, blob = _real_photo_and_pose()
    token = await m._hold_free_photo(
        _U(), photo, "bike", _photo_result(pose=blob, score={"withheld": True}), focus=None,
    )
    assert token is None


async def test_a_photo_without_a_pose_is_not_for_sale():
    """A run photo outside the run-photo read carries no pose to draw from."""
    m = _main()
    photo, _ = _real_photo_and_pose()
    assert await m._hold_free_photo(_U(), photo, "run", _photo_result(), focus=None) is None


async def test_a_frame_that_will_not_draw_is_not_for_sale():
    m = _main()
    _, blob = _real_photo_and_pose()
    token = await m._hold_free_photo(
        _U(), b"not a picture", "bike", _photo_result(pose=blob), focus=None,
    )
    assert token is None


def test_the_free_photo_costs_no_llm_call_and_one_model_pass():
    """Photos are uploaded far more often than they are bought."""
    import inspect

    m = _main()
    src = inspect.getsource(m.analyze_photo_endpoint)
    # Analysed as before: the free picture is drawn without numbers, once.
    assert "analyze_photo, data, sport, cycling_position, free," in src
    assert "if coaching and not free and not withheld" in src
    assert "_hold_free_photo(user, data, sport, result" in src
    assert 'result["photo_token"] = photo_token' in src
    hold = inspect.getsource(m._hold_free_photo)
    assert "generate_photo_recommendations" not in hold and "analyze_photo" not in hold
    src = inspect.getsource(m.analyze_photo_recompute_endpoint)
    assert "hide_angle_values=free" in src
    # Held before the free copy goes back to the automatic score.
    assert src.index("_hold_free_photo(") < src.index('result["score"] = base_score')


async def test_the_reviewer_sees_the_bought_photo_with_its_numbers(db, make_user):
    user = await make_user(tier=TIER_STARTER)
    row = await _save(db, user, photo_stash.put(user.id, {**_photo_result(), "kind": "photo"}))
    row.keyframe = "data:image/jpeg;base64,TUFTS0VE"
    await db.commit()
    media = await billing._analysis_media(db, user.id, "hp1")
    assert media["keyframe"] == NUMBERED


# --------------------------------------------------------------------------
# The history save files it, and the unlock opens it
# --------------------------------------------------------------------------
async def _save(db, user, token, *, cid="hp1"):
    await me._upsert(db, user, {"id": cid, "at": 1, "kind": "photo", "sport": "bike",
                                "score": 92, "photoToken": token})
    await db.commit()
    from sqlalchemy import select

    return (await db.execute(select(Analysis).where(
        Analysis.user_id == user.id, Analysis.client_id == cid))).scalar_one()


async def test_the_save_files_the_full_photo_and_makes_it_sellable(db, make_user):
    user = await make_user(tier=TIER_STARTER)
    token = photo_stash.put(user.id, {**_photo_result(), "kind": "photo"})
    row = await _save(db, user, token)
    assert row.result["angles"] == {"knee": 140.0, "hip": 45.0}
    assert "photoToken" not in row.data
    assert row.job_id is None
    await billing._require_unlockable(db, user, "hp1")   # raises if not for sale


async def test_another_accounts_token_files_nothing(db, make_user):
    user = await make_user(tier=TIER_STARTER)
    token = photo_stash.put(user.id + 1, {**_photo_result(), "kind": "photo"})
    row = await _save(db, user, token)
    assert row.result is None


async def test_a_bought_photo_is_not_replaced_by_a_remeasure(db, make_user):
    user = await make_user(tier=TIER_STARTER)
    row = await _save(db, user, photo_stash.put(user.id, {**_photo_result(), "kind": "photo"}))
    row.unlocked_at_ms = 123
    await db.commit()
    later = photo_stash.put(user.id, {**_photo_result(angles={"knee": 150.0}), "kind": "photo"})
    row = await _save(db, user, later)
    assert row.result["angles"] == {"knee": 140.0, "hip": 45.0}


async def test_a_remeasure_before_buying_replaces_the_held_report(db, make_user):
    user = await make_user(tier=TIER_STARTER)
    await _save(db, user, photo_stash.put(user.id, {**_photo_result(), "kind": "photo"}))
    later = photo_stash.put(user.id, {**_photo_result(angles={"knee": 150.0}), "kind": "photo"})
    row = await _save(db, user, later)
    assert row.result["angles"] == {"knee": 150.0}


async def test_the_unlocked_photo_reads_in_full_and_gets_its_coaching(db, make_user, monkeypatch):
    from app.services.video_analysis import llm_recommendations

    seen = []

    def coach(sport, result):
        seen.append((sport, result.get("angles")))
        return {"report": "drop the saddle 5 mm", "model": "test"}

    monkeypatch.setattr(llm_recommendations, "generate_photo_recommendations", coach)
    user = await make_user(tier=TIER_STARTER)
    row = await _save(db, user, photo_stash.put(user.id, {**_photo_result(), "kind": "photo"}))

    out = await me.get_analysis_result("hp1", user, db)
    assert out["access"] == ACCESS_TEASER and "angles" not in out["result"]

    row.unlocked_at_ms = 123
    await db.commit()
    out = await me.get_analysis_result("hp1", user, db)
    assert out["access"] == ACCESS_FULL
    assert out["result"]["angles"] == {"knee": 140.0, "hip": 45.0}
    assert out["result"]["ai_recommendations"]["report"] == "drop the saddle 5 mm"
    assert seen == [("bike", {"knee": 140.0, "hip": 45.0})]


async def test_a_withheld_photo_gets_no_coaching(db, make_user, monkeypatch):
    from app.services.video_analysis import llm_recommendations

    monkeypatch.setattr(llm_recommendations, "generate_photo_recommendations",
                        lambda *a: pytest.fail("coached a withheld photo"))
    user = await make_user(tier=TIER_STARTER)
    row = await _save(db, user, photo_stash.put(
        user.id, {**_photo_result(score={"withheld": True}), "kind": "photo"}))
    await me._ensure_coaching(db, row)
    assert "ai_recommendations" not in row.result


# --------------------------------------------------------------------------
# The SPA sells it
# --------------------------------------------------------------------------
def test_the_photo_card_sells_the_report_fresh_and_saved():
    spa = SPA.read_text(encoding="utf-8")
    assert "function renderPhotoUpsell(containerId, locked, blockIds, unlockId){" in spa
    assert "unlockOfferHtml(unlockId, 'Open this photo'" in spa
    # Saved before the card, so the card has an entry to sell.
    i_save = spa.index("state.photoHistId=saveToHistory('photo', res, opts.reuseHistId||null);\n    renderPhotoUpsell(")
    assert i_save > 0
    assert "res.photo_token?state.photoHistId:null" in spa
    assert "...(!isV&&res.photo_token?{photoToken:res.photo_token}:{})" in spa
    # The cabinet sells a saved photo only when the server holds its report.
    assert "(e.sellable===true || (e.sellable==null && e.photoToken))" in spa
    assert "sellable: sellable," in spa
