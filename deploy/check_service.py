"""Run the DEPLOYMENT.md section 6 checklist against a running service, local or live.

    python deploy/check_service.py http://127.0.0.1:7860 report.txt

The report file is optional. Waits up to three minutes for the service to start. Standard library
only. Compares with outputs/scores_e8_v1.csv and the published contact list, so run it
from the repo root. Prints one line per check; exit code 1 if any fails. It changes nothing on the
service, but it does send two 1,000-customer requests at once, on purpose.
"""
from __future__ import annotations

import csv
import json
import sys
import threading
import time
import urllib.error
import urllib.request

MODEL, SERVICE = "e8_v1", "1.1.0"
WAIT = 180                      # seconds to let a new container start
BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:7860"
failed, passed, lines = [], [], []


def say(text):
    """Print and keep for the report. ASCII only: a Command Prompt window may not show more."""
    text = text.encode("ascii", "replace").decode()
    lines.append(text)
    print(text, flush=True)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


opener = urllib.request.build_opener(NoRedirect)


def call(path, body=None):
    """(status, parsed body or None, headers, seconds). HTTP errors are answers here, not exceptions."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"})
    t = time.time()
    try:
        r = opener.open(req, timeout=240)
    except urllib.error.HTTPError as e:
        r = e
    raw = r.read()
    try:
        out = json.loads(raw)
    except ValueError:
        out = None
    return r.status, out, r.headers, time.time() - t


def check(name, test):
    """`test` returns (passed, what was seen). An exception is a failure, not a crash."""
    try:
        ok, seen = test()
    except Exception as e:
        ok, seen = False, f"{type(e).__name__}: {e}"
    (passed if ok else failed).append(name)
    say(f"{'PASS' if ok else 'FAIL'}  {name}: {seen}")


def whatif(cid, changes):
    return call("/whatif", {"customer_id": cid, "changes": changes})


def health():
    s, b, _, t = call("/health")
    want = {"status": "ok", "service_version": SERVICE, "model_version": MODEL, "models_loaded": 25,
            "customers": 80000, "no_history_customers": 6455}
    seen = {k: b.get(k) for k in want}
    return s == 200 and seen == want, f"{seen}, startup {b.get('startup_seconds')} s, answered in {t:.1f} s"


def score(cid, want, rank):
    s, b, _, t = call(f"/score/{cid}")
    return s == 200 and abs(b["score"] - want) < 2e-6 and b["rank"] == rank, f"{b['score']}, rank {b['rank']}, {t:.1f} s"


def status(want, path, body=None, text=""):
    s, b, _, _ = call(path, body)
    detail = str((b or {}).get("detail", ""))
    return s == want and text in detail, f"{s} {detail[:90]}"


def partial():
    s, b, _, _ = call("/scores", {"customer_ids": [33281, 16, 1, 999999]})
    return (s == 200 and [r["customer_id"] for r in b["scores"]] == [33281, 16, 1] and b["not_found"] == [999999],
            f"{len(b['scores'])} scored, not_found {b['not_found']}")


def parity():
    with open(f"outputs/scores_{MODEL}.csv", newline="") as f:
        table = {int(r["customer_id"]): float(r["score"]) for r in csv.DictReader(f)}
    ids = list(range(0, 80000, 80))
    s, b, _, t = call("/scores", {"customer_ids": ids})
    d = [abs(r["score"] - table[r["customer_id"]]) for r in b["scores"]]
    return s == 200 and len(d) == 1000 and max(d) < 1e-5, f"{len(d)} customers, max difference {max(d):.1e}, {t:.1f} s"


def contact_list():
    with open(f"outputs/contact_list_{MODEL}_k6709_age.csv", newline="") as f:
        want = [int(r["customer_id"]) for r in csv.DictReader(f)]
    fair = [c["customer_id"] for c in call("/contact-list?k=6709&fair=age&alpha=1")[1]["customers"]]
    zero = [c["customer_id"] for c in call("/contact-list?k=6709&fair=age&alpha=0")[1]["customers"]]
    plain = [c["customer_id"] for c in call("/contact-list?k=6709")[1]["customers"]]
    swapped = len(set(fair) - set(plain))
    return fair == want and set(zero) == set(plain) and swapped == 497, \
        f"same {len(fair)} customers in the file's order: {fair == want}; alpha 0 is the plain list: " \
        f"{set(zero) == set(plain)}; {swapped} swapped at alpha 1"


def whatif_values():
    s, b, _, _ = whatif(33281, [{}, {"loyalty_score": 0.5}])
    v = b["variants"][1]["score"]
    return (s == 200 and abs(b["baseline_score"] - 0.994411) < 2e-6 and abs(v - 0.993565) < 2e-6 and b["real_scenario"],
            f"baseline {b['baseline_score']}, loyalty 0.5 gives {v}")


def features():
    s, contract, _, _ = call("/features")
    t, one, _, _ = call("/features/33281")
    names = [f["name"] for f in contract["features"]]
    v = one["features"]
    return (s == t == 200 and len(names) == 51 and list(v) == names and v["customer_tier"] == "Platinum"
            and v["total_orders"] == 85, f"{len(names)} in the contract, {len(v)} for 33281, total_orders {v['total_orders']}")


def uplift():
    s, b, _, _ = call("/uplift/3098")
    offers = {o["offer_code"]: o for o in b["offers"]}
    ok = (s == 200 and b["customer_tier"] == "Bronze" and len(offers) == 7 and offers["OFF-V15"]["tier_eligible"] == 0
          and all(o["is_dummy"] == 1 and o["model_version"] == "uplift_dummy_v0" for o in offers.values()))
    return ok, f"{b['customer_tier']}, {len(offers)} offers, OFF-V15 eligible {offers['OFF-V15']['tier_eligible']}, all dummies"


def two_at_once():
    """Two full batches together, /health meanwhile, and no restart. This is what ran out of memory before."""
    before = call("/health")[1]["uptime_seconds"]
    ids, out, slowest, t0 = [5669] * 1000, [], 0.0, time.time()
    jobs = [threading.Thread(target=lambda i=i: out.append(call("/scores", {"customer_ids": i})[0]))
            for i in (ids, list(range(0, 80000, 80)))]
    for j in jobs:
        j.start()
    while any(j.is_alive() for j in jobs):
        s, _, _, t = call("/health")
        slowest = max(slowest, t if s == 200 else 999)
        time.sleep(0.2)
    took, after = time.time() - t0, call("/health")[1]["uptime_seconds"]
    same = after >= before + took - 1                        # a restarted container counts from 0 again
    return out == [200, 200] and slowest < 3 and same, \
        f"{out} in {took:.1f} s, slowest /health {slowest:.2f} s, uptime {before} to {after} s " \
        f"({'no restart' if same else 'RESTARTED, or another container answered'})"


def root():
    s, _, h, _ = call("/")
    return s in (302, 307) and h["Location"].endswith("/docs"), f"{s} to {h['Location']}"


def wait_until_up():
    t = time.time()
    while time.time() - t < WAIT:
        try:
            if call("/health")[0] == 200:
                return True, f"answered after {time.time() - t:.1f} s"
        except OSError:                                      # nothing is listening yet
            pass
        time.sleep(2)
    return False, f"no answer in {WAIT} s"


def finish():
    say(f"\n{len(passed)} of {len(passed) + len(failed)} passed")
    say(f"FAILED: {', '.join(failed)}\nSTOP: do not push or keep this version." if failed else "ALL CHECKS PASSED")
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as f:
            f.write("\n".join(lines) + "\n")
    sys.exit(1 if failed else 0)


say(f"Checking {BASE}, {time.strftime('%d %b %Y %H:%M')}\n")
check("the service is up", wait_until_up)
if failed:
    finish()
check("health", health)
check("score 33281, the top customer", lambda: score(33281, 0.994410, 1))
check("score 16, no history", lambda: score(16, 0.038468, 47252))
check("unknown customer", lambda: status(404, "/score/999999"))
check("id that is not a number", lambda: status(422, "/score/abc"))
check("1,001 ids refused (MAX_BATCH is 1,000)", lambda: status(413, "/scores", {"customer_ids": list(range(1001))}, "limit of 1000"))
check("known and unknown ids together", partial)
check("scores match the published file", parity)
check("contact list matches the published file", contact_list)
check("bad fair option", lambda: status(422, "/contact-list?k=10&fair=bogus"))
check("reasons", lambda: status(501, "/reasons/33281", text="AI pair"))
check("/ goes to /docs", root)
check("what-if", whatif_values)
check("what-if refuses age -5", lambda: status(422, "/whatif", {"customer_id": 16, "changes": [{"age": -5}]}, "outside 18 to 78"))
check("what-if refuses an unknown customer", lambda: status(404, "/whatif", {"customer_id": 900001, "changes": [{}]}, "not in the feature pack"))
check("what-if refuses 201 variants", lambda: status(413, "/whatif", {"customer_id": 16, "changes": [{}] * 201}, "limit of 200"))
check("features", features)
check("features of an unknown customer", lambda: status(404, "/features/900001", text="not in the feature pack"))
check("uplift is a labelled dummy with the official tier", uplift)
check("two 1,000-customer requests at once", two_at_once)
finish()
