"""A removed Academy article sends its old URL on instead of a 404."""
from fastapi.testclient import TestClient

from app.api.academy import REDIRECTS
from app.main import app
from app.services.academy import get_article


def test_removed_article_redirects():
    r = TestClient(app).get("/academy/short-cranks", follow_redirects=False)
    assert r.status_code in (301, 302)
    assert r.headers["location"] == REDIRECTS["short-cranks"][0]


def test_every_redirect_lands_on_a_live_page_and_never_shadows_an_article():
    client = TestClient(app)
    for old, (target, status) in REDIRECTS.items():
        assert status in (301, 302)
        assert get_article(old) is None, f"{old} is still an article, the redirect hides it"
        assert client.get(target).status_code == 200, f"{old} -> {target}: target is not live"
