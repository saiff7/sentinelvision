from conftest import ADMIN_PW, CSRF, login, setup_admin


def test_setup_once_then_login_logout(client):
    assert client.get("/api/auth/setup-status").json() == {"needs_setup": True}
    me = setup_admin(client)
    assert me["role"] == "admin" and "manage_users" in me["permissions"]
    assert client.get("/api/auth/setup-status").json() == {"needs_setup": False}
    r = client.post("/api/auth/setup", json={"username": "evil", "password": ADMIN_PW}, headers=CSRF)
    assert r.status_code == 409
    assert client.get("/api/auth/me").status_code == 200
    assert client.post("/api/auth/logout", headers=CSRF).status_code == 200
    assert client.get("/api/auth/me").status_code == 401
    login(client, "admin", ADMIN_PW)
    assert client.get("/api/auth/me").json()["username"] == "admin"


def test_session_cookie_flags(client):
    r = client.post("/api/auth/setup", json={"username": "admin", "password": ADMIN_PW}, headers=CSRF)
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "path=/api" in cookie


def test_weak_password_rejected(client):
    r = client.post("/api/auth/setup", json={"username": "admin", "password": "short"}, headers=CSRF)
    assert r.status_code == 422


def test_bad_login_generic_and_lockout(make_client):
    c = make_client(login_max_failures=3)
    setup_admin(c)
    c.post("/api/auth/logout", headers=CSRF)
    r = c.post("/api/auth/login", json={"username": "ghost", "password": "x" * 12}, headers=CSRF)
    assert r.status_code == 401 and r.json()["detail"] == "Invalid username or password"
    for _ in range(3):
        r = c.post("/api/auth/login", json={"username": "admin", "password": "wrong-password!"}, headers=CSRF)
        assert r.status_code == 401
    r = c.post("/api/auth/login", json={"username": "admin", "password": ADMIN_PW}, headers=CSRF)
    assert r.status_code == 423  # locked even with the right password


def test_csrf_header_required_for_unsafe_methods(admin_client):
    r = admin_client.post("/api/users", json={"username": "op1", "password": ADMIN_PW, "role": "operator"})
    assert r.status_code == 403 and "CSRF" in r.json()["detail"]
    r = admin_client.post("/api/auth/login", json={"username": "admin", "password": ADMIN_PW})
    assert r.status_code == 403


def test_user_management_and_roles(admin_client):
    c = admin_client
    r = c.post("/api/users", json={"username": "viewer1", "password": ADMIN_PW, "role": "viewer"}, headers=CSRF)
    assert r.status_code == 201
    vid = r.json()["id"]
    assert c.post("/api/users", json={"username": "viewer1", "password": ADMIN_PW}, headers=CSRF).status_code == 409
    c.post("/api/auth/logout", headers=CSRF)
    login(c, "viewer1", ADMIN_PW)
    assert c.get("/api/users").status_code == 403
    assert c.get("/api/settings").status_code == 403
    assert c.get("/api/incidents").status_code == 200
    c.post("/api/auth/logout", headers=CSRF)
    login(c, "admin", ADMIN_PW)
    r = c.put(f"/api/users/{vid}", json={"is_active": False}, headers=CSRF)
    assert r.status_code == 200 and r.json()["is_active"] is False
    c.post("/api/auth/logout", headers=CSRF)
    r = c.post("/api/auth/login", json={"username": "viewer1", "password": ADMIN_PW}, headers=CSRF)
    assert r.status_code == 401


def test_admin_cannot_demote_self(admin_client):
    me = admin_client.get("/api/auth/me").json()
    r = admin_client.put(f"/api/users/{me['id']}", json={"role": "viewer"}, headers=CSRF)
    assert r.status_code == 400


def test_password_change_rotates_session(admin_client):
    c = admin_client
    old = c.cookies.get("sv_session")
    r = c.post(
        "/api/auth/password", json={"current_password": ADMIN_PW, "new_password": "another-strong-pass-2"}, headers=CSRF
    )
    assert r.status_code == 200
    assert c.cookies.get("sv_session") != old
    assert c.get("/api/auth/me").status_code == 200


def test_health_public_and_minimal(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["demo_mode"] is True
    assert set(h) == {"status", "version", "database", "scheduler", "demo_mode"}
    assert client.get("/api/system").status_code == 401
