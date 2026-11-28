#!/usr/bin/env python
"""On-demand cloud workers for the RL job queue (Hetzner Cloud for now).

Spins up a big CPU server that boots directly into the claim-based job queue
(see infra/user-data.yaml.tmpl): it clones the code branch and the results
branch, seeds finished runs, runs N workers, pushes results back to the results
branch, and DELETES ITSELF when the queue is empty or the cost cap is reached.

Requirements:
    export HETZNER_TOKEN=...   # Hetzner project API token (read/write)
    export GITHUB_TOKEN=...    # fine-grained token: Contents read+write on the repo

Usage:
    python infra/run_cloud.py up --job kl_log --workers 4 --hours 12
    python infra/run_cloud.py list
    python infra/run_cloud.py ssh --id 12345678
    python infra/run_cloud.py destroy --id 12345678   # or --all [--job kl_log]

GPU jobs (RunPod) will be added to this CLI later; the queue itself is
provider-agnostic.
"""
import argparse
import calendar
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.hetzner.cloud/v1"
TEMPLATE = Path(__file__).resolve().parent / "user-data.yaml.tmpl"

REPO = "Bilal-Waraich/RL-Project"
LABEL_PROJECT = "rl-project"


def api(method, path, token, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        API + path, data=data, method=method,
        headers={"Authorization": "Bearer " + token,
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode()
    except urllib.error.HTTPError as e:
        detail = e.read().decode().strip()
        raise RuntimeError("%s %s -> HTTP %d: %s" % (method, path, e.code, detail)) from None
    return json.loads(body) if body else {}


def render_user_data(args):
    values = {
        "HETZNER_TOKEN": required_env("HETZNER_TOKEN"),
        "GH_TOKEN": required_env("GITHUB_TOKEN"),
        "REPO": REPO,
        "BRANCH": args.branch,
        "RESULTS_BRANCH": args.results_branch,
        "MODE": args.mode,
        "KL_THRESHOLD": args.threshold,
        "N_WORKERS": str(args.workers),
        "MAX_HOURS": str(args.hours),
        "NUM_ENV_STEPS": "60000" if args.smoke else "20000000",
    }
    text = TEMPLATE.read_text()
    for key, value in values.items():
        text = text.replace("{{%s}}" % key, value)
    assert "{{" not in text, "unfilled placeholder in user-data template"
    return text


def required_env(name):
    value = os.environ.get(name)
    if not value:
        sys.exit("Set %s in the environment" % name)
    return value


def hourly_price(token, server_type, location=None):
    pricing = api("GET", "/pricing", token)["pricing"]["server_types"]
    for entry in pricing:
        if entry["name"] == server_type:
            for price in entry["prices"]:
                if location is None or price["location"] == location:
                    return (float(price["price_hourly"]["net"]),
                            float(price["price_monthly"]["net"]))
    return None, None


def resolve_ssh_key(token, pubkey_path):
    """Return the Hetzner SSH key ID for the local public key, creating it if needed."""
    out = subprocess.run(["ssh-keygen", "-lf", str(pubkey_path), "-E", "md5"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit("cannot fingerprint %s: %s" % (pubkey_path, out.stderr.strip()))
    # Hetzner reports MD5 fingerprints ("aa:bb:..."), so compare in that format
    fingerprint = out.stdout.split()[1].removeprefix("MD5:")
    keys = api("GET", "/ssh_keys", token)["ssh_keys"]
    for key in keys:
        if key["fingerprint"] == fingerprint:
            return key["id"]
    created = api("POST", "/ssh_keys", token, payload={
        "name": "rl-project-" + time.strftime("%Y%m%d"),
        "public_key": Path(pubkey_path).read_text().strip()})
    return created["ssh_key"]["id"]


def resolve_image(token):
    images = api("GET", "/images?type=system&architecture=x86"
                 "&name=" + urllib.parse.quote("ubuntu-24.04"), token)["images"]
    if not images:
        sys.exit("no ubuntu-24.04 x86 image found")
    return images[0]["id"]


def create_server(token, payload, location, attempts=10, delay=25):
    """POST /servers with retry: Hetzner often 412s ('error during placement')
    when a location is temporarily out of capacity, so rotate through the
    fallback locations and back off between attempts."""
    locations = [location] + [l for l in ("fsn1", "nbg1", "hel1") if l != location]
    last_error = None
    for attempt in range(attempts):
        loc = locations[attempt % len(locations)]
        try:
            return api("POST", "/servers", token, payload=dict(payload, location=loc)), loc
        except RuntimeError as e:
            if "resource_unavailable" not in str(e):
                raise
            last_error = e
            print("  placement failed in %s (attempt %d/%d), retrying in %ds..."
                  % (loc, attempt + 1, attempts, delay))
            time.sleep(delay)
    raise last_error


def cmd_up(args):
    token = required_env("HETZNER_TOKEN")
    user_data = render_user_data(args)
    net, monthly = hourly_price(token, args.type, args.location)
    if net is None:
        sys.exit("unknown server type %r (try: list via GET /server_types)" % args.type)
    print("server type %s: EUR %.4f/h (EUR %.2f/month)" % (args.type, net, monthly))
    print("planned cost cap: EUR %.2f/server (%.1fh)" % (net * args.hours, args.hours))

    ssh_key_id = resolve_ssh_key(token, args.ssh_key) if args.ssh_key else None
    payload = {
        "name": "rl-%s-%s" % (args.job, time.strftime("%m%d%H%M")),
        "server_type": args.type,
        "location": args.location,
        "image": resolve_image(token),
        "user_data": user_data,
        "start_after_create": True,
        "labels": {LABEL_PROJECT: "true", "job": args.job},
    }
    if ssh_key_id:
        payload["ssh_keys"] = [ssh_key_id]
    created, used_location = create_server(token, payload, args.location)
    server = created["server"]
    print("created server %s (id %s) in %s, waiting for it to start..." % (
        server["name"], server["id"], used_location))

    for _ in range(60):
        server = api("GET", "/servers/%d" % server["id"], token)["server"]
        if server["status"] == "running" and server["public_net"]["ipv4"].get("ip"):
            break
        time.sleep(5)
    ip = server["public_net"]["ipv4"]["ip"]
    print("running: id=%s ip=%s ssh root@%s" % (server["id"], ip, ip))
    print("it will destroy itself when the queue is empty or after %.1fh" % args.hours)


def cmd_list(args):
    token = required_env("HETZNER_TOKEN")
    selector = "label_selector=" + urllib.parse.quote(LABEL_PROJECT + "=true")
    servers = api("GET", "/servers?" + selector, token)["servers"]
    if args.job:
        servers = [s for s in servers if s["labels"].get("job") == args.job]
    if not servers:
        print("no servers")
        return
    for s in servers:
        created = s["created"].rstrip("Z").split(".")[0]
        age_h = (time.time() - calendar.timegm(
            time.strptime(created, "%Y-%m-%dT%H:%M:%S"))) / 3600
        net, _ = hourly_price(token, s["server_type"]["name"],
                              s["location"]["name"]) or (float("nan"), None)
        print("id=%-9s %-28s %-12s up %.1fh  ~EUR %.2f so far  %s" % (
            s["id"], s["name"], s["status"], age_h, age_h * net,
            s["public_net"]["ipv4"]["ip"]))


def cmd_destroy(args):
    token = required_env("HETZNER_TOKEN")
    if args.id:
        api("DELETE", "/servers/%d" % args.id, token)
        print("destroyed %d" % args.id)
        return
    selector = "label_selector=" + urllib.parse.quote(LABEL_PROJECT + "=true")
    servers = api("GET", "/servers?" + selector, token)["servers"]
    if args.job:
        servers = [s for s in servers if s["labels"].get("job") == args.job]
    for s in servers:
        api("DELETE", "/servers/%d" % s["id"], token)
        print("destroyed %s (%s)" % (s["id"], s["name"]))


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("up")
    p_up.add_argument("--job", required=True, help="job label, e.g. kl_log, kl_stop, spread_grid")
    p_up.add_argument("--type", default="cx43",
                      help="8 vCPU / 16 GB shared (new gen; legacy cpx/ccx types are "
                           "blocked on new accounts, dedicated needs a quota increase)")
    p_up.add_argument("--location", default="fsn1")
    p_up.add_argument("--hours", type=float, default=12.0, help="hard cost cap per server")
    p_up.add_argument("--workers", type=int, default=4, help="concurrent runs on this server")
    p_up.add_argument("--mode", default="log", choices=["log", "stop"])
    p_up.add_argument("--threshold", default="0.02")
    p_up.add_argument("--branch", default="feature/kl-diagnostics")
    p_up.add_argument("--results-branch", default="kaggle-runs")
    p_up.add_argument("--ssh-key", default=str(Path.home() / ".ssh" / "id_ed25519.pub"))
    p_up.add_argument("--smoke", action="store_true",
                      help="validate the cloud path: 60k-step runs instead of 20M")
    p_up.set_defaults(func=cmd_up)

    p_list = sub.add_parser("list")
    p_list.add_argument("--job")
    p_list.set_defaults(func=cmd_list)

    p_destroy = sub.add_parser("destroy")
    p_destroy.add_argument("--id", type=int)
    p_destroy.add_argument("--all", action="store_true")
    p_destroy.add_argument("--job")
    p_destroy.set_defaults(func=cmd_destroy)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
