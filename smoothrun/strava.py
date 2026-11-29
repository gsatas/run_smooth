"""Posting runs to Strava, for the Smooth tab.

Your own Strava API app (strava.com/settings/api) gives a client ID and secret, saved next to the
Smashrun token as strava_client_id and strava_client_secret. Connecting once in the browser
(OAuth, scope read,activity:read_all,activity:write) gives tokens, kept in strava_token.json there and refreshed as
needed. Secrets only ever reach curl through its config on stdin (-K -), never its arguments,
and are never logged.

A run is posted as a TCX file built from its Smashrun activity JSON (the run copy's, which is
the smoothed version after a replace). Strava's API can't edit a track or delete an activity,
so each run is posted once; mirror/strava.json remembers which Strava activity it became.
"""
import json
import os
import re
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from xml.sax.saxutils import escape

from smoothrun import mirror

TOKEN_FILE = os.environ.get("TOKEN_FILE", os.path.expanduser("~/.config/mile_marker/smashrun_token"))
SECRETS_DIR = os.environ.get("STRAVA_DIR", os.path.dirname(TOKEN_FILE))
API = "https://www.strava.com/api/v3"
OAUTH = "https://www.strava.com/oauth"
# activity:read_all lets us change a run after posting it (hide it from the home feed, mark a
# race: Strava answers "Record Not Found" without read access) and see what's already there.
SCOPE = "read,activity:read_all,activity:write"
_lock = threading.RLock()


class StravaError(RuntimeError):
    pass


class NotConnected(StravaError):
    pass


def _path(name):
    return os.path.join(SECRETS_DIR, name)


def _read(name):
    try:
        with open(_path(name)) as f:
            return f.read().strip()
    except OSError:
        return ""


def creds():
    cid, secret = _read("strava_client_id"), _read("strava_client_secret")
    return (cid, secret) if re.fullmatch(r"\d{1,12}", cid) and re.fullmatch(r"[0-9A-Za-z]{20,80}", secret) else None


def _tokens():
    try:
        t = json.loads(_read("strava_token.json") or "{}")
    except ValueError:
        return {}
    return t if isinstance(t, dict) else {}


def _save_tokens(t):
    """Written in place: in Docker the file is its own read-write bind mount (the folder around
    it is read-only), so it can't be swapped by rename."""
    data = json.dumps(t).encode()
    fd = os.open(_path("strava_token.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def _q(v):
    return '"%s"' % str(v).replace("\\", "\\\\").replace('"', '\\"')


def _curl(method, url, data=None, bearer=None, form=None, timeout=60):
    """(status, parsed JSON or text). data: url-encoded fields; form: multipart fields, where a
    value ("@file", path) uploads a file."""
    cfg = ["silent", "show-error", "max-time = %d" % timeout, "request = %s" % _q(method),
           "write-out = %s" % _q("\\n%{http_code}"), "url = %s" % _q(url)]
    if bearer:
        cfg.append("header = %s" % _q("Authorization: Bearer %s" % bearer))
    for k, v in (data or {}).items():
        cfg.append("data-urlencode = %s" % _q("%s=%s" % (k, v)))
    for k, v in (form or {}).items():
        if isinstance(v, tuple):
            cfg.append("form = %s" % _q("%s=@%s" % (k, v[1])))
        else:
            cfg.append("form-string = %s" % _q("%s=%s" % (k, v)))
    out = subprocess.run(["curl", "-K", "-"], input="\n".join(cfg).encode(), capture_output=True)
    text = out.stdout.decode(errors="replace")
    for secret in filter(None, [bearer, *(data or {}).values()]):
        text = text.replace(str(secret), "<redacted>")
    payload, _, code = text.rpartition("\n")
    if out.returncode != 0 or not code.isdigit():
        raise StravaError("Strava couldn't be reached (%s)" % out.stderr.decode(errors="replace")[:200].strip())
    try:
        body = json.loads(payload) if payload.strip() else None
    except ValueError:
        body = payload[:300]
    return int(code), body


def _message(body):
    if isinstance(body, dict):
        errs = "; ".join("%s %s" % (e.get("field", ""), e.get("code", "")) for e in body.get("errors") or [])
        return ("%s (%s)" % (body.get("message", ""), errs) if errs else str(body.get("message") or body.get("error") or "")).strip()
    return str(body or "")[:200]


# ---------------------------------------------------------------- connecting

def status():
    t = _tokens()
    a = t.get("athlete") or {}
    return {"configured": creds() is not None, "connected": bool(t.get("refresh_token")),
            "athlete": " ".join(filter(None, [a.get("firstname"), a.get("lastname")])) or None,
            "scope_ok": "activity:write" in (t.get("scope") or ""),
            "read_ok": "activity:read_all" in (t.get("scope") or "")}


def authorize_url(redirect_uri, state):
    c = creds()
    if not c:
        raise StravaError("the Strava client ID and secret aren't on the server")
    return "https://www.strava.com/oauth/authorize?" + urlencode({
        "client_id": c[0], "redirect_uri": redirect_uri, "response_type": "code",
        "approval_prompt": "auto", "scope": SCOPE, "state": state})


def _token_call(fields):
    c = creds()
    if not c:
        raise StravaError("the Strava client ID and secret aren't on the server")
    code, body = _curl("POST", OAUTH + "/token", data=dict(fields, client_id=c[0], client_secret=c[1]))
    if code >= 400 or not isinstance(body, dict) or not body.get("access_token"):
        raise StravaError("Strava refused (%s)" % (_message(body) or "HTTP %d" % code))
    return body


def exchange(code, scope):
    if "activity:write" not in (scope or ""):
        raise StravaError("posting runs needs the “Upload your activities” permission. Connect again and leave it ticked")
    body = _token_call({"code": code, "grant_type": "authorization_code"})
    a = body.get("athlete") or {}
    with _lock:
        _save_tokens({"access_token": body["access_token"], "refresh_token": body["refresh_token"],
                      "expires_at": body.get("expires_at", 0), "scope": scope,
                      "athlete": {"id": a.get("id"), "firstname": a.get("firstname"), "lastname": a.get("lastname")}})
    return status()


def access_token():
    with _lock:
        t = _tokens()
        if not t.get("refresh_token"):
            raise NotConnected("Strava isn't connected. Connect it in the Smooth tab")
        if t.get("expires_at", 0) > time.time() + 300:
            return t["access_token"]
        try:
            body = _token_call({"refresh_token": t["refresh_token"], "grant_type": "refresh_token"})
        except StravaError as e:
            raise NotConnected("Strava needs connecting again (%s)" % e)
        t.update(access_token=body["access_token"], refresh_token=body.get("refresh_token", t["refresh_token"]),
                 expires_at=body.get("expires_at", 0))
        _save_tokens(t)
        return t["access_token"]


def disconnect():
    with _lock:
        t = _tokens()
        if t.get("access_token"):
            try:   # tell Strava too; forgetting the tokens here is what matters
                _curl("POST", OAUTH + "/deauthorize", data={"access_token": access_token()})
            except StravaError:
                pass
        _save_tokens({})
    return status()


# ---------------------------------------------------------------- what was posted

def _posted_file():
    return os.path.join(mirror.MIRROR_DIR, "strava.json")


def posted():
    try:
        with open(_posted_file()) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def posted_for(aid, start=None):
    """The Strava post for this run: by Smashrun ID, or by start time (a replace changes the ID)."""
    p = posted()
    if str(aid) in p:
        return p[str(aid)]
    return next((v for v in p.values() if start and v.get("start") == start), None)


def _remember(aid, start, strava_id):
    p = posted()
    p[str(aid)] = {"strava_id": int(strava_id), "start": start, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    tmp = _posted_file() + ".tmp"
    with open(tmp, "w") as f:
        json.dump(p, f, indent=1)
    os.replace(tmp, _posted_file())


def link(strava_id):
    return "https://www.strava.com/activities/%d" % int(strava_id)


# ---------------------------------------------------------------- the file

def tcx(a):
    """A TCX file for a Smashrun activity: one lap, every recorded point. Smashrun's cadence is
    strides per minute, which is what TCX's RunCadence holds (Strava doubles it for steps)."""
    keys = a.get("recordingKeys") or []
    vals = a.get("recordingValues") or []
    col = {k: vals[i] for i, k in enumerate(keys) if i < len(vals)}
    start = datetime.fromisoformat(a["startDateTimeLocal"])
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    start = start.astimezone(timezone.utc)
    when = lambda s: (start + timedelta(seconds=float(s))).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    clock = col.get("clock") or []
    pts = []
    for i, c in enumerate(clock):
        if c is None:
            continue
        la, lo, el, d, cad, hr = (col[k][i] if k in col and i < len(col[k]) else None
                                  for k in ("latitude", "longitude", "elevation", "distance", "cadence", "heartRate"))
        x = ["<Trackpoint><Time>%s</Time>" % when(c)]
        if la is not None and lo is not None and not (la == -1 and lo == -1):
            x.append("<Position><LatitudeDegrees>%.7f</LatitudeDegrees><LongitudeDegrees>%.7f</LongitudeDegrees></Position>" % (la, lo))
        if el is not None:
            x.append("<AltitudeMeters>%.1f</AltitudeMeters>" % el)
        if d is not None:
            x.append("<DistanceMeters>%.1f</DistanceMeters>" % (float(d) * 1000.0))
        if hr:
            x.append("<HeartRateBpm><Value>%d</Value></HeartRateBpm>" % round(hr))
        if cad:
            x.append("<Extensions><ns3:TPX><ns3:RunCadence>%d</ns3:RunCadence></ns3:TPX></Extensions>" % round(cad))
        x.append("</Trackpoint>")
        pts.append("".join(x))
    total_m = float(a.get("distance") or 0) * 1000.0
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<TrainingCenterDatabase xmlns="http://www.garmin.com/xmlschemas/TrainingCenterDatabase/v2" '
            'xmlns:ns3="http://www.garmin.com/xmlschemas/ActivityExtension/v2">'
            '<Activities><Activity Sport="Running"><Id>%s</Id><Lap StartTime="%s">'
            '<TotalTimeSeconds>%.1f</TotalTimeSeconds><DistanceMeters>%.1f</DistanceMeters>%s'
            '<Intensity>Active</Intensity><TriggerMethod>Manual</TriggerMethod><Track>%s</Track></Lap>'
            '<Notes>%s</Notes></Activity></Activities></TrainingCenterDatabase>\n') % (
        when(0), when(0), float(a.get("duration") or 0), total_m,
        "<Calories>%d</Calories>" % int(a["calories"]) if a.get("calories") else "",
        "".join(pts), escape(a.get("notes") or ""))


# ---------------------------------------------------------------- posting

def post(a, is_race=False, step=lambda s: None, tmp_dir="/tmp"):
    """Upload one run. Returns {"strava_id", "link", "duplicate"}. A run Strava already has (same
    start) comes back as a duplicate with that activity's ID, and is remembered too."""
    aid, start = int(a["activityId"]), a.get("startDateTimeLocal")
    done = posted_for(aid, start)
    if done:
        raise StravaError("this run is already on Strava: %s" % link(done["strava_id"]))
    if not a.get("recordingKeys"):
        raise StravaError("this run has no recording to upload")
    token = access_token()
    step("Uploading to Strava")
    path = os.path.join(tmp_dir, "strava-%d.tcx" % aid)
    with open(path, "w") as f:
        f.write(tcx(a))
    try:
        form = {"file": ("@file", path), "data_type": "tcx", "external_id": "mile-marker-%d.tcx" % aid}
        if a.get("notes"):
            form["description"] = a["notes"][:1000]
        code, body = _curl("POST", API + "/uploads", bearer=token, form=form, timeout=120)
    finally:
        os.remove(path)
    if code == 401:
        raise NotConnected("Strava needs connecting again (it refused the login)")
    if code >= 400 or not isinstance(body, dict) or not body.get("id"):
        raise StravaError("Strava refused the upload (%s)" % (_message(body) or "HTTP %d" % code))
    step("Waiting for Strava to process the run")
    upload_id, deadline = body["id"], time.time() + 90
    while not body.get("activity_id") and not body.get("error"):
        if time.time() > deadline:
            raise StravaError("Strava is still processing the upload. Check your Strava feed in a minute; "
                              "it may well be there")
        time.sleep(2)
        code, body = _curl("GET", API + "/uploads/%d" % upload_id, bearer=token)
        if code >= 400 or not isinstance(body, dict):
            raise StravaError("couldn't check the upload (%s)" % (_message(body) or "HTTP %d" % code))
    duplicate = False
    if body.get("error"):
        m = re.search(r"/activities/(\d+)", body["error"])
        if "duplicate" not in body["error"].lower() or not m:
            raise StravaError("Strava couldn't use the file: %s" % re.sub(r"<[^>]+>", "", body["error"])[:200])
        sid, duplicate = int(m.group(1)), True
    else:
        sid = int(body["activity_id"])
    _remember(aid, start, sid)
    if is_race and not duplicate:
        step("Marking it as a race")
        try:   # nice to have; the run is already posted
            _curl("PUT", API + "/activities/%d" % sid, bearer=token, data={"workout_type": 1})
        except StravaError:
            pass
    return {"strava_id": sid, "link": link(sid), "duplicate": duplicate}
