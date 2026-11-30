from fastapi.testclient import TestClient

from backend.main import app


def test_auth_signup_signin_logout_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("WQ_AUTH_DB", str(tmp_path / "auth.sqlite3"))
    client = TestClient(app)

    created = client.post("/auth/signup", json={
        "email_or_phone": "Researcher@example.org",
        "password": "correct horse battery staple",
        "confirm_password": "correct horse battery staple",
    })
    assert created.status_code == 201
    user = created.json()["user"]
    assert user["display_name"] == "researcher@example.org"
    assert "password" not in created.text
    assert "password_hash" not in created.text

    weak_password = client.post("/auth/signup", json={
        "email_or_phone": "weak@example.org",
        "password": "short-pass",
        "confirm_password": "short-pass",
    })
    assert weak_password.status_code == 400

    duplicate = client.post("/auth/signup", json={
        "email_or_phone": "researcher@example.org",
        "password": "correct horse battery staple",
        "confirm_password": "correct horse battery staple",
    })
    assert duplicate.status_code == 409

    mismatch = client.post("/auth/signup", json={
        "email_or_phone": "other@example.org",
        "password": "correct horse battery staple",
        "confirm_password": "different password",
    })
    assert mismatch.status_code == 400

    signed_in = client.post("/auth/signin", json={
        "email_or_phone": "researcher@example.org",
        "password": "correct horse battery staple",
    })
    assert signed_in.status_code == 200
    token = signed_in.json()["access_token"]
    auth = {"Authorization": f"Bearer {token}"}
    assert client.get("/auth/me", headers=auth).json()["user"] == user

    wrong_password = client.post("/auth/signin", json={
        "email_or_phone": "researcher@example.org",
        "password": "incorrect password",
    })
    assert wrong_password.status_code == 401

    missing_credentials = client.post("/auth/signin", json={"email_or_phone": "researcher@example.org"})
    assert missing_credentials.status_code == 422
    missing_signup_fields = client.post("/auth/signup", json={"email_or_phone": "missing@example.org"})
    assert missing_signup_fields.status_code == 422

    logged_out = client.post("/auth/logout", headers=auth)
    assert logged_out.status_code == 200
    assert logged_out.json() == {"logged_out": True}
    assert client.get("/auth/me", headers=auth).status_code == 401
