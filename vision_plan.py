#!/usr/bin/env python3
"""What vision.yml builds: for our torch releases (v<torch>-py<python>), the torchvision that goes with each (the
newest on PyPI whose own torch requirement takes that torch), once per torchvision and Python version, against the
lowest of our torch releases it takes. Skips those released already (vision-v<torchvision>-py<python>).
Prints a JSON list for the workflow's matrix: [{"vision", "torch", "python", "pin"}]."""
import json, os, re, sys, urllib.request
try:
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version
except ImportError:   # every pip carries it
    from pip._vendor.packaging.specifiers import SpecifierSet
    from pip._vendor.packaging.version import Version


def get(url):
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "jacket-torch"})
    if "api.github.com" in url and os.environ.get("GH_TOKEN"): req.add_header("Authorization", "Bearer " + os.environ["GH_TOKEN"])
    return json.load(urllib.request.urlopen(req, timeout=60))


def main():
    repo = os.environ.get("GITHUB_REPOSITORY", "sebula/jacket-torch")
    # releases whose wheel is older than the time in vision_again.txt are built again, in place (a fix of ours)
    again = {}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision_again.txt")) as f:
        for l in f:
            if w := l.split("#")[0].split(): again[w[0]] = w[1]
    old = lambda r: r["tag_name"] in again and all(a["updated_at"] < again[r["tag_name"]] for a in r["assets"])
    tags, page = [], 1
    while True:
        rs = get(f"https://api.github.com/repos/{repo}/releases?per_page=100&page={page}")
        tags += [r["tag_name"] for r in rs if any(a["name"].endswith(".whl") for a in r["assets"]) and not old(r)]
        if len(rs) < 100: break
        page += 1
    torch = {}   # python ("313") -> [torch versions]
    for t in tags:
        if m := re.fullmatch(r"v(\d+\.\d+\.\d+)-py(\d+)", t): torch.setdefault(m[2], []).append(Version(m[1]))
    have = set(tags)
    for t in os.environ.get("PLAN_ALSO", "").split():   # a torch release to plan as if it were there (to try this)
        if m := re.fullmatch(r"v(\d+\.\d+\.\d+)-py(\d+)", t): torch.setdefault(m[2], []).append(Version(m[1]))
    # torchvision on PyPI: version -> its torch requirement
    wants = {}
    for v in get("https://pypi.org/pypi/torchvision/json")["releases"]:
        try: ver = Version(v)
        except Exception: continue
        if ver.is_prerelease or ver < Version("0.27"): continue
        reqs = get(f"https://pypi.org/pypi/torchvision/{v}/json")["info"].get("requires_dist") or []
        spec = next((re.sub(r"^torch\s*", "", r.split(";")[0]).strip() for r in reqs if re.match(r"torch\b(?!vision|audio)", r)), None)
        if spec: wants[ver] = SpecifierSet(spec.strip("()"))
    out = []
    for py, versions in sorted(torch.items()):
        pick = {}   # torchvision -> [our torch versions it is the newest for]
        for tv in versions:
            fits = [v for v, s in wants.items() if s.contains(tv)]
            if fits: pick.setdefault(max(fits), []).append(tv)
        for vv, tvs in sorted(pick.items()):
            if f"vision-v{vv}-py{py}" in have: continue
            exact = any(sp.operator == "==" for sp in wants[vv])
            out.append({"vision": str(vv), "torch": str(min(tvs)), "python": f"{py[0]}.{py[1:]}", "pin": "exact" if exact else ""})
    print(json.dumps(out))


if __name__ == "__main__":
    main()
