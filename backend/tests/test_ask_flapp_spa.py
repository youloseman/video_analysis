"""Ask Flapp: the chat as a chat, and one screen for every thread (2026-12-03).

Artur: "ии чат в приложении не выглядит как чат ... в боковое меню надо тоже
добавить ... заходишь в раздел и выбираешь какой отчет ... или general
questions". String checks, like the other SPA tests: the wiring a Python test
can see.
"""

from __future__ import annotations

import re

from conftest import read_app_css, read_spa

from app.services.academy import renderer

SPA = read_spa()
CSS = read_app_css()


def _fn(name: str) -> str:
    m = re.search(r"(?:async )?function " + name + r"\(.*?\n}\n", SPA, re.S)
    assert m, f"{name} is gone"
    return m.group(0)


def test_the_sidebar_has_ask_flapp_after_history_in_the_app_and_on_the_site():
    side = SPA[SPA.index('<aside class="sidebar"'):]
    side = side[:side.index("</aside>")]
    assert side.index('id="navHistory"') < side.index('id="navAsk"') < side.index('id="navCompare"')
    assert '<span>Ask Flapp</span>' in side
    site = renderer._sidebar("academy")
    assert 'href="/app#ask"' in site and 'id="acadAsk"' in site
    assert "a&&a.report_chat" in renderer._AUTH_JS


def test_the_item_shows_only_where_the_chat_exists_for_the_account():
    assert "el.classList.toggle('hidden', !(auth&&auth.report_chat));" in SPA
    assert "if(auth.report_chat) work.push({label:'Ask Flapp'" in SPA   # the phone's More page


def test_the_screen_is_a_view_with_a_route_and_a_hash():
    assert '<section id="ask" class="hidden" aria-labelledby="askTitle" data-view="list">' in SPA
    assert "ask:'ask'," in SPA and "ask:'#navAsk'" in SPA and "ask:'#botMore'" in SPA
    assert "ask:           (e) => openAsk(e&&e.id, true)," in SPA
    assert "location.hash==='#ask'" in SPA


def test_the_list_is_general_questions_then_the_reports_the_chat_answers_about():
    body = _fn("renderAskList")
    assert 'data-ask="_general"' in body and "General questions" in body
    assert "Asked before" in body and "observeKeyframes(host)" in body
    pool = _fn("askEntries")
    assert "e.access==='full'" in pool and "e.kind!=='photo'" in pool
    assert "hasCoachPlan()?coachPool():loadHist()" in pool


def test_general_questions_talk_to_their_own_endpoint():
    assert "chatUrl:(window.FLAPP_API_BASE||'')+'/me/chat/general'" in SPA
    assert "'/me/chat/threads'" in _fn("loadAskThreads")


def test_the_chat_is_a_window_with_bubbles():
    body = _fn("renderChat")
    for cls in ("chat-panel", "chat-top", "chat-ava", "chat-who", "chat-log", "chat-form", "chat-send"):
        assert cls in body, cls
    draw = _fn("drawChat")
    assert "chat-row chat-row-q" in draw and "chat-row chat-row-a" in draw
    assert "chat-day" in draw and "chat-wait" in draw
    assert "log.scrollTop=log.scrollHeight" in draw
    # the athlete on the right in the chosen-value fill, Flapp on the left on a card
    assert re.search(r"\.chat-q\{[^}]*background:var\(--c-brand-navy\)", CSS)
    assert re.search(r"\.chat-a\{[^}]*background:var\(--c-bg\)", CSS)
    assert "@media (prefers-reduced-motion:reduce){.chat-wait i{animation:none" in CSS


def test_a_report_chat_links_to_all_chats_and_ask_flapp_does_not_link_to_itself():
    assert "openAsk(e&&e.id)" in _fn("wireChatTop")
    pane = _fn("renderAskPane")
    assert pane.count("all:false") == 2 and pane.count("head:false") == 2
    assert "Open the report" in pane


def test_a_report_that_cannot_be_asked_about_says_why_on_ask_flapp():
    load = _fn("chatLoad")
    assert "blockId==='askChatBlock'" in load and "j.detail" in load
    assert "b.classList.add('hidden')" in load          # a report's own page still just hides the block


def test_on_a_phone_the_list_and_the_window_are_two_steps():
    assert '#ask[data-view="chat"] .ask-list,#ask[data-view="list"] .ask-pane,#ask[data-view="chat"] .ask-head{display:none}' in CSS
    assert "askView('chat')" in SPA and "back.addEventListener('click',()=>askView('list'))" in SPA


# --------------------------------------------------------------------------
# About you: the athlete card behind the general chat (2026-12-03)
# --------------------------------------------------------------------------
def test_the_general_chat_has_about_you_and_report_chats_do_not():
    pane = _fn("renderAskPane")
    assert pane.count("about:true") == 1
    assert pane.index("about:true") < pane.index("renderChat('askChatBlock', e,")     # the general branch only
    chat = _fn("renderChat")
    assert "data-chatabout" in chat and "opts.about&&paid" in chat      # never on the locked window
    assert '<div class="chat-about"></div>' in chat


def test_about_you_is_the_five_fields_and_saves_them_whole():
    form = _fn("renderAbout")
    for name in ("height_cm", "weight_kg", "event", "event_date", "keep_in_mind"):
        assert f'name="{name}"' in form, name
    assert 'min="120" max="230"' in form and 'min="30" max="200"' in form      # the server's bounds
    save = _fn("saveAbout")
    assert "'/me/chat/card',{method:'PUT'" in save
    for key in ("height_cm:", "weight_kg:", "event:", "event_date:", "keep_in_mind:"):
        assert key in save, key
    assert "auth.height_cm=ASKCARD.data.height_cm" in save          # one height, the Analyze field follows
    assert "delete chatThreads._general" in save                    # the questions on offer follow the card


def test_about_you_shows_what_flapp_already_holds_and_the_notes_can_be_forgotten():
    form = _fn("renderAbout")
    assert "'Your bikes'" in form and "'Your running'" in form and "'From your chats'" in form
    assert "/me/chat/memory',{method:'DELETE'" in form
    row = _fn("aboutSetup")
    assert "Out of range: " in row and "No full video report on it yet" in row
    # In the general chat the notes live in About you, not under the box as well.
    assert "const notes=t.memory&&!block.dataset.about;" in _fn("drawChat")


def test_what_a_field_holds_never_goes_to_analytics():
    opened = _fn("toggleAbout")
    assert "track('chat_card_opened',{height:ASKCARD.data.height_cm!=null, weight:a.weight_kg!=null, event:!!a.event, keep_in_mind:!!a.keep_in_mind})" in opened


def test_the_panel_turns_the_window_over_and_fits_a_phone():
    assert '.chat-panel[data-about="1"] .chat-about{display:block}' in CSS
    assert '.chat-panel[data-about="1"] .chat-log,' in CSS
    assert ".about-grid{grid-template-columns:minmax(0,1fr)}" in CSS       # one column on a phone
    assert ".chat-top-about .chat-ctx{display:none}" in CSS
