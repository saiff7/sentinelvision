import json

from conftest import ADMIN_PW, CSRF, login, wait_for

SECRET = "Cam-P4ss-XYZ-987"


def test_camera_crud_and_credentials_never_returned(admin_client, caplog):
    c = admin_client
    body = {"name": "Gate", "source_type": "rtsp", "uri": f"rtsp://svc:{SECRET}@127.0.0.1:9/live", "enabled": False}
    r = c.post("/api/cameras", json=body, headers=CSRF)
    assert r.status_code == 201, r.text
    cam = r.json()
    assert cam["uri"] == "rtsp://127.0.0.1:9/live" and cam["has_credentials"] is True
    for resp in (r, c.get("/api/cameras"), c.get(f"/api/cameras/{cam['id']}")):
        assert SECRET not in resp.text and "svc" not in json.dumps(resp.json())
    # test connection against a closed port: fails, without leaking credentials
    t = c.post(f"/api/cameras/{cam['id']}/test", headers=CSRF)
    assert t.status_code == 200 and t.json()["ok"] is False
    assert SECRET not in t.text
    # update keeps creds when omitted, clears with ""
    r = c.put(f"/api/cameras/{cam['id']}", json={"location": "North"}, headers=CSRF)
    assert r.json()["has_credentials"] is True and r.json()["location"] == "North"
    r = c.put(f"/api/cameras/{cam['id']}", json={"username": "", "password": ""}, headers=CSRF)
    assert r.json()["has_credentials"] is False
    audit = c.get("/api/audit").text
    assert SECRET not in audit
    assert SECRET not in caplog.text
    assert c.delete(f"/api/cameras/{cam['id']}", headers=CSRF).status_code == 204
    assert c.get(f"/api/cameras/{cam['id']}").status_code == 404


def test_validation(admin_client):
    c = admin_client
    bad = [
        {"name": "x", "source_type": "file", "uri": "../../etc/passwd.mp4"},
        {"name": "x", "source_type": "file", "uri": "clip.txt"},
        {"name": "x", "source_type": "rtsp", "uri": "http://cam/stream"},
        {"name": "x", "source_type": "usb", "uri": "abc"},
        {"name": "x", "source_type": "file", "uri": "a.mp4", "password": "p"},
        {"name": "x", "source_type": "smb", "uri": "a"},
        {"name": "x", "source_type": "rtsp", "uri": "rtsp://h/x", "sample_fps": 0},
    ]
    for b in bad:
        assert c.post("/api/cameras", json=b, headers=CSRF).status_code == 422, b


def test_file_camera_runs_and_serves_snapshot(admin_client, media_file):
    c = admin_client
    assert media_file in c.get("/api/cameras/media").json()["files"]
    r = c.post(
        "/api/cameras",
        json={"name": "Fixture", "source_type": "file", "uri": media_file, "loop_file": True, "sample_fps": 2},
        headers=CSRF,
    )
    assert r.status_code == 201
    cid = r.json()["id"]
    assert wait_for(lambda: c.get(f"/api/cameras/{cid}").json()["status"] == "online", 10)
    assert wait_for(lambda: c.get(f"/api/cameras/{cid}/snapshot").status_code == 200, 10)
    snap = c.get(f"/api/cameras/{cid}/snapshot")
    assert snap.headers["content-type"] == "image/jpeg" and snap.content[:2] == b"\xff\xd8"
    t = c.post(f"/api/cameras/{cid}/test", headers=CSRF).json()
    assert t["ok"] and t["width"] == 640
    assert c.post(f"/api/cameras/{cid}/stop", headers=CSRF).json()["status"] in ("stopped", "online")
    assert wait_for(lambda: c.get(f"/api/cameras/{cid}").json()["status"] == "stopped", 5)
    assert (
        c.post(
            "/api/cameras", json={"name": "Fixture", "source_type": "file", "uri": media_file}, headers=CSRF
        ).status_code
        == 409
    )


def test_operator_cannot_manage_cameras(admin_client, media_file):
    c = admin_client
    c.post("/api/users", json={"username": "operator1", "password": ADMIN_PW, "role": "operator"}, headers=CSRF)
    cid = c.post(
        "/api/cameras", json={"name": "F", "source_type": "file", "uri": media_file, "enabled": False}, headers=CSRF
    ).json()["id"]
    c.post("/api/auth/logout", headers=CSRF)
    login(c, "operator1", ADMIN_PW)
    assert c.post("/api/cameras", json={"name": "G", "source_type": "usb", "uri": "0"}, headers=CSRF).status_code == 403
    assert c.delete(f"/api/cameras/{cid}", headers=CSRF).status_code == 403
    assert c.post(f"/api/cameras/{cid}/test", headers=CSRF).status_code == 200
