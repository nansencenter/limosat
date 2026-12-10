"""M3 download benchmark: Sentinel-1 EW GRDM zips from ASF and/or CDSE, timed per file, verified against the ESA
SAFE manifest inside each zip (MD5 of every data object listed in manifest.safe) and the zip CRCs.

Sources:
  asf   https://datapool.asf.alaska.edu/GRD_MD/S{A,B,C}/<name>.zip with Earthdata login (~/.netrc
        machine urs.earthdata.nasa.gov), as arktalas-deployment/scripts/download_s1_urls.sh.
  cdse  Copernicus Data Space OData: product Id by name, then download.dataspace.copernicus.eu/.../$value with an
        access token (CDSE_USER / CDSE_PASSWORD, or ~/.netrc machine identity.dataspace.copernicus.eu).
  both  split the list by a hash of the scene name, each source with its own concurrency.
Each finished file appends one JSON line to OUT_DIR/log.jsonl; files are deleted after verification unless --keep.
The outbound proxy of Olivia compute nodes is taken from https_proxy when set.

Usage: python3 download_bench.py SCENES.txt OUT_DIR --source asf|cdse|both [--asf-workers 8] [--cdse-workers 4]
       [--limit N] [--keep]
SCENES.txt: scene names or ASF URLs, one per line."""
import argparse, hashlib, json, netrc, os, re, subprocess, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

ASF = "https://datapool.asf.alaska.edu/GRD_MD/{sat}/{name}.zip"
CDSE_CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products?$filter=Name%20eq%20'{name}.SAFE'"
CDSE_DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products({id})/$value"
CDSE_TOKEN = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"


def proxy_args():
    proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
    return ["--proxy", proxy] if proxy else []


class CdseToken:
    """Access tokens live 10 minutes: refresh after 8."""

    def __init__(self):
        user, password = os.environ.get("CDSE_USER"), os.environ.get("CDSE_PASSWORD")
        if not user:
            auth = netrc.netrc().authenticators("identity.dataspace.copernicus.eu")
            if not auth:
                raise SystemExit("no CDSE credentials (CDSE_USER/CDSE_PASSWORD or ~/.netrc)")
            user, _, password = auth
        self.user, self.password, self.token, self.time = user, password, None, 0.0
        self.lock = threading.Lock()

    def get(self):
        with self.lock:
            if self.token is None or time.time() - self.time > 480:
                out = subprocess.run(["curl", "-s", "--fail", *proxy_args(), "-d", "client_id=cdse-public",
                                      "-d", "grant_type=password", "--data-urlencode", f"username={self.user}",
                                      "--data-urlencode", f"password={self.password}", CDSE_TOKEN],
                                     capture_output=True, text=True, check=True).stdout
                self.token, self.time = json.loads(out)["access_token"], time.time()
            return self.token


def cdse_id(name):
    out = subprocess.run(["curl", "-s", "--fail", *proxy_args(), CDSE_CATALOGUE.format(name=name)],
                         capture_output=True, text=True, check=True).stdout
    values = json.loads(out)["value"]
    online = [v for v in values if v.get("Online", True)]
    return (online or values)[0]["Id"] if values else None


def verify(path):
    """ESA SAFE manifest MD5 of every data object, and the zip's own CRCs."""
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            return f"crc:{bad}"
        names = z.namelist()
        manifest = next((n for n in names if n.endswith("manifest.safe")), None)
        if manifest is None:
            return "no manifest.safe"
        root = Path(manifest).parent.as_posix()
        tree = ElementTree.fromstring(z.read(manifest))
        checked = 0
        for obj in tree.iter():
            if not obj.tag.endswith("byteStream"):
                continue
            loc = next((c for c in obj.iter() if c.tag.endswith("fileLocation")), None)
            md5 = next((c for c in obj.iter() if c.tag.endswith("checksum")), None)
            if loc is None or md5 is None:
                continue
            member = f"{root}/{loc.get('href').lstrip('./')}"
            digest = hashlib.md5()
            with z.open(member) as handle:
                for chunk in iter(lambda: handle.read(1 << 22), b""):
                    digest.update(chunk)
            if digest.hexdigest().lower() != md5.text.strip().lower():
                return f"md5:{member}"
            checked += 1
        return f"ok:{checked}"


def fetch(name, source, out_dir, token, keep, log, lock):
    out = Path(out_dir) / f"{name}.zip"
    t0 = time.time()
    rec = {"scene": name, "source": source, "host": os.uname().nodename, "start": t0}
    try:
        if source == "asf":
            url = ASF.format(sat=name[:3].replace("S1", "S"), name=name)
            cmd = ["curl", "-L", "--fail", "-sS", *proxy_args(), "--netrc-file", str(Path.home() / ".netrc"),
                   "-b", str(Path(out_dir) / ".cookies"), "-c", str(Path(out_dir) / ".cookies"),
                   "--retry", "3", "--retry-delay", "5", "-w", "%{http_code} %{size_download} %{time_total}",
                   "-o", str(out), url]
        else:
            pid = cdse_id(name)
            rec["lookup_s"] = time.time() - t0
            if pid is None:
                raise RuntimeError("not in CDSE catalogue")
            cmd = ["curl", "-L", "--fail", "-sS", *proxy_args(), "-H", f"Authorization: Bearer {token.get()}",
                   "--location-trusted", "--retry", "3", "--retry-delay", "5",
                   "-w", "%{http_code} %{size_download} %{time_total}", "-o", str(out), CDSE_DOWNLOAD.format(id=pid)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        rec["curl_exit"] = result.returncode
        rec["curl"] = result.stdout.strip()
        rec["stderr"] = result.stderr.strip()[-300:]
        rec["download_s"] = time.time() - t0
        rec["bytes"] = out.stat().st_size if out.exists() else 0
        if result.returncode == 0:
            t1 = time.time()
            rec["verify"] = verify(out)
            rec["verify_s"] = time.time() - t1
    except Exception as error:
        rec["error"] = f"{type(error).__name__}: {error}"[:300]
    finally:
        if out.exists() and not keep:
            out.unlink()
        rec["end"] = time.time()
        with lock:
            with open(log, "a") as handle:
                handle.write(json.dumps(rec) + "\n")
        ok = rec.get("verify", "").startswith("ok")
        mb = rec.get("bytes", 0) / 1e6
        print(f"{source} {name[:40]} {'OK' if ok else 'FAIL'} {mb:.0f} MB {rec.get('download_s', 0):.0f} s "
              f"{mb * 8 / max(rec.get('download_s', 1), 1e-3):.0f} Mbit/s {rec.get('error', rec.get('verify', ''))}",
              flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenes"); p.add_argument("out_dir"); p.add_argument("--source", required=True)
    p.add_argument("--asf-workers", type=int, default=8); p.add_argument("--cdse-workers", type=int, default=4)
    p.add_argument("--limit", type=int); p.add_argument("--keep", action="store_true")
    a = p.parse_args()
    names = [re.sub(r"\.zip$", "", Path(l.strip()).name) for l in Path(a.scenes).read_text().splitlines() if l.strip()]
    names = names[: a.limit] if a.limit else names
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    log, lock = Path(a.out_dir) / "log.jsonl", threading.Lock()
    split = {"asf": [], "cdse": []}
    for n in names:
        src = a.source if a.source != "both" else ("asf" if int(hashlib.sha1(n.encode()).hexdigest(), 16) % 2 else "cdse")
        split[src].append(n)
    token = CdseToken() if split["cdse"] else None
    t0 = time.time()
    pools = []
    if split["asf"]:
        pools.append(ThreadPoolExecutor(a.asf_workers))
        for n in split["asf"]:
            pools[-1].submit(fetch, n, "asf", a.out_dir, None, a.keep, log, lock)
    if split["cdse"]:
        pools.append(ThreadPoolExecutor(a.cdse_workers))
        for n in split["cdse"]:
            pools[-1].submit(fetch, n, "cdse", a.out_dir, token, a.keep, log, lock)
    for pool in pools:
        pool.shutdown(wait=True)
    print(f"{len(names)} scenes in {time.time() - t0:.0f} s ({a.source})")


if __name__ == "__main__":
    main()
