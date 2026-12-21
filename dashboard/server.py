#!/usr/bin/env python3
"""Duo-engine status dashboard. Stdlib only. Serves :8090 on the LAN."""
import json, os, re, time, glob, subprocess, threading, urllib.request
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPO   = Path(__file__).resolve().parent.parent          # the duo-engine folder
ENGINE = "http://127.0.0.1:8080"
SIDE   = "http://127.0.0.1:8081"
SW     = str(REPO / "gpu-switch-duo.sh")

def _json(url, timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            if r.status == 200:
                return json.loads(r.read())
    except Exception:
        return None
    return None

def sctl(unit):
    try:
        return subprocess.run(["systemctl","--user","is-active",unit],
            capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception:
        return "unknown"

def nvidia():
    out = []
    try:
        r = subprocess.run(["nvidia-smi",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4)
        for ln in r.stdout.strip().splitlines():
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 5:
                out.append({"name":p[0],"util":int(float(p[1])),
                    "mem_used":int(float(p[2])),"mem_total":int(float(p[3])),
                    "temp":int(float(p[4])),"bus":"CUDA"})
    except Exception:
        pass
    return out

def amd():
    d = "/sys/class/drm/card0/device"
    def rd(path, dflt="0"):
        try: return open(path).read().strip()
        except Exception: return dflt
    try:
        if not os.path.isfile(d+"/gpu_busy_percent"):
            return []
        temp = 0
        for t in glob.glob(d+"/hwmon/hwmon*/temp1_input"):
            try: temp = int(int(open(t).read().strip())/1000)
            except Exception: pass
            break
        return [{"name":"AMD Radeon RX 7800 XT","util":int(rd(d+"/gpu_busy_percent")),
            "mem_used":int(rd(d+"/mem_info_vram_used"))//1048576,
            "mem_total":int(rd(d+"/mem_info_vram_total"))//1048576,
            "temp":temp,"bus":"Vulkan"}]
    except Exception:
        return []

def _text(url, timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode(errors="replace") if r.status == 200 else None
    except Exception:
        return None


_prev = {}
_lock = threading.Lock()


def live():
    """speeds from llama-server's /metrics (start it with --metrics): totals, and the last ~10 s as a rate"""
    txt = _text(ENGINE + "/metrics")
    if txt is None:
        return {"metrics": False}
    m = {}
    for name, val in re.findall(r"^llamacpp:([a-z_]+)(?:\{[^}]*\})? ([0-9.eE+-]+)$", txt, re.M):
        m.setdefault(name, float(val))
    out = {"metrics": True}
    pt, ps = m.get("prompt_tokens_total", 0), m.get("prompt_seconds_total", 0)
    gt, gs = m.get("tokens_predicted_total", 0), m.get("tokens_predicted_seconds_total", 0)
    out["read_tps_avg"] = round(pt / ps, 1) if ps else None
    out["write_tps_avg"] = round(gt / gs, 1) if gs else None
    cached = m.get("prompt_tokens_cached_total", 0)
    out["cache_reuse_pct"] = round(100 * cached / (cached + pt)) if cached + pt else None
    dn, da = m.get("spec_decode_num_draft_tokens_total", 0), m.get("spec_decode_num_accepted_tokens_total", 0)
    out["draft_kept_pct"] = round(100 * da / dn) if dn else None
    out["prompt_tokens"], out["tokens_written"] = int(pt), int(gt)
    out["requests_processing"] = int(m.get("requests_processing", 0))
    now = time.time()
    with _lock:
        p = _prev.get("m")
        if p and now - p["t"] >= 1:
            dps, dpt = ps - p["ps"], pt - p["pt"]
            dgs, dgt = gs - p["gs"], gt - p["gt"]
            out["read_tps_now"] = round(dpt / dps, 1) if dps > 0 else None
            out["write_tps_now"] = round(dgt / dgs, 1) if dgs > 0 else None
        if not p or now - p["t"] >= 10:
            _prev["m"] = {"t": now, "ps": ps, "pt": pt, "gs": gs, "gt": gt}
    return out


def _best(rows, key):
    rows = [r for r in rows if r.get("ok") and r.get(key)]
    return min(rows, key=lambda r: r[key]) if rows else None


def benchmarks():
    """what start-engine.sh runs, and the latest numbers from the engine's tests in work/"""
    out = {"setup": None, "setup_desc": None, "tests": []}
    se = REPO / "start-engine.sh"
    if se.exists():
        m = re.search(r"^# ([^:\n]+): (.*)$", se.read_text(errors="replace"), re.M)
        if m:
            out["setup"], out["setup_desc"] = m.group(1), m.group(2)[:200]
        out["setup_changed"] = time.strftime("%b %d %H:%M", time.localtime(se.stat().st_mtime))
    work = REPO / "work"
    def add(label, path, rows, key):
        if not path.exists():
            return
        when = time.strftime("%b %d %H:%M", time.localtime(path.stat().st_mtime))
        now = next((r for r in rows if r.get("name") == "now" and r.get("ok")), None)
        best = _best(rows, key)
        for tag, r in (("now", now), ("best", best)):
            if not r or (tag == "best" and r is now):
                continue
            d, j = r.get("decode") or {}, r.get("json") or {}
            out["tests"].append({"test": label, "when": when, "setup": r.get("name"), "role": tag,
                                 "turn_s": r.get(key), "first_token_s": (r.get("replay") or {}).get("ttft_warm"),
                                 "prose_tps": d.get("tps"), "json_tps": j.get("tps"),
                                 "tools": f"{r['tools']['score']}/{r['tools']['of']}" if r.get("tools") else None})
    try:
        f = work / "turns-results.json"
        if f.exists():
            add("turns", f, json.loads(f.read_text()), "turn_s")
        f = work / "dflash-results.json"
        if f.exists():
            add("drafting", f, json.loads(f.read_text()), "turn_mix")
        f = work / "speed-results.json"
        if f.exists():
            add("speed", f, json.loads(f.read_text()).get("results", []), "turn_mix")
    except Exception as e:
        out["error"] = str(e)[:200]
    return out


def status():
    eh = _json(ENGINE+"/health"); sh = _json(SIDE+"/health")
    slots = _json(ENGINE+"/slots"); props = _json(ENGINE+"/props")
    model = os.path.basename(props["model_path"]) if props and props.get("model_path") else None
    busy = nctx = None
    if isinstance(slots, list) and slots:
        busy = bool(slots[0].get("is_processing")); nctx = slots[0].get("n_ctx")
    try:
        chk = subprocess.run([SW,"--check"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        chk = "?"
    units = {u: sctl(u) for u in ("duo-engine","duo-gaming","duo-side","gpu-switch")}
    mode = "gaming" if units["duo-gaming"]=="active" else ("normal" if units["duo-engine"]=="active" else "down")
    return {"ts": time.time(),
        "engine": {"up": bool(eh) and eh.get("status")=="ok", "model": model,
                   "busy": busy, "n_ctx": nctx, "port": 8080},
        "side":   {"up": bool(sh) and sh.get("status")=="ok", "port": 8081},
        "mode": mode, "game_detected": chk.upper().startswith("GAMING"),
        "units": units, "gpus": nvidia()+amd(), "live": live(), "bench": benchmarks()}

HTML = '<!doctype html><html lang="en"><head><meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1">\n<title>duo engine</title>\n<style>\n:root{\n  --bg:#0b0f16;--bg2:#0f1521;--card:#141b29;--card2:#182131;--bd:#232d40;\n  --fg:#e8edf6;--mut:#8a97ad;--ok:#3fb950;--okbg:#0f2a17;--down:#f85149;--downbg:#2d1113;\n  --warn:#e3b341;--warnbg:#2b2310;--accent:#5b9dff;--accent2:#8b5bff;\n}\n*{box-sizing:border-box}\nhtml,body{margin:0;background:\n  radial-gradient(900px 500px at 15% -10%,#15223b 0%,transparent 60%),\n  radial-gradient(800px 500px at 110% 10%,#1c1430 0%,transparent 55%),var(--bg);\n  color:var(--fg);font:14px/1.45 system-ui,"Segoe UI",Inter,Roboto,sans-serif;\n  -webkit-font-smoothing:antialiased}\n.wrap{max-width:1080px;margin:0 auto;padding:26px 22px 60px}\nheader{display:flex;align-items:center;justify-content:space-between;gap:16px;margin-bottom:22px;flex-wrap:wrap}\n.brand{display:flex;align-items:center;gap:13px}\n.logo{width:42px;height:42px;border-radius:12px;display:grid;place-items:center;font-size:22px;\n  background:linear-gradient(135deg,var(--accent),var(--accent2));box-shadow:0 6px 20px -6px var(--accent)}\n.brand h1{font-size:19px;margin:0;letter-spacing:.2px}\n.brand .sub{color:var(--mut);font-size:12.5px;margin-top:2px}\n.live{display:flex;align-items:center;gap:9px;color:var(--mut);font-size:12.5px;font-variant-numeric:tabular-nums}\n.dot{width:9px;height:9px;border-radius:50%;background:var(--ok);box-shadow:0 0 0 0 var(--ok);animation:pulse 2s infinite}\n.dot.red{background:var(--down);animation:none}\n@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(63,185,80,.5)}70%{box-shadow:0 0 0 7px rgba(63,185,80,0)}100%{box-shadow:0 0 0 0 rgba(63,185,80,0)}}\n.banner{border-radius:16px;padding:20px 22px;margin-bottom:20px;border:1px solid var(--bd);\n  display:flex;align-items:center;justify-content:space-between;gap:18px;flex-wrap:wrap;\n  background:linear-gradient(135deg,var(--card),var(--card2))}\n.banner .mode{display:flex;align-items:center;gap:15px}\n.pill{font-weight:700;letter-spacing:.5px;font-size:13px;padding:8px 15px;border-radius:999px;text-transform:uppercase}\n.pill.normal{color:var(--ok);background:var(--okbg);border:1px solid #1f6f33}\n.pill.gaming{color:var(--warn);background:var(--warnbg);border:1px solid #6b5518}\n.pill.down{color:var(--down);background:var(--downbg);border:1px solid #6e2122}\n.banner .big{font-size:22px;font-weight:650}\n.banner .meta{color:var(--mut);font-size:13px;margin-top:3px}\n.banner .model{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;color:var(--accent)}\n.grid{display:grid;gap:14px}\n.svc{grid-template-columns:repeat(auto-fit,minmax(220px,1fr));margin-bottom:16px}\n.gpu{grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}\n.card{background:linear-gradient(180deg,var(--card),var(--bg2));border:1px solid var(--bd);\n  border-radius:14px;padding:16px 17px}\n.card h3{margin:0 0 3px;font-size:11px;letter-spacing:1.2px;text-transform:uppercase;color:var(--mut);font-weight:600}\n.svc .row{display:flex;align-items:center;gap:10px;margin-top:9px}\n.svc .state{font-size:16px;font-weight:650}\n.svc .hint{color:var(--mut);font-size:12px;margin-top:5px;font-variant-numeric:tabular-nums}\n.sdot{width:11px;height:11px;border-radius:50%;flex:none}\n.sdot.ok{background:var(--ok);box-shadow:0 0 10px -1px var(--ok)}\n.sdot.bad{background:var(--down);box-shadow:0 0 10px -1px var(--down)}\n.sdot.warn{background:var(--warn);box-shadow:0 0 10px -1px var(--warn)}\n.gpucard .top{display:flex;align-items:flex-start;justify-content:space-between;gap:10px}\n.gpucard .nm{font-size:15px;font-weight:650;margin-top:2px}\n.gpucard .role{font-size:11px;color:var(--mut);margin-top:3px}\n.tag{font-size:10.5px;padding:3px 8px;border-radius:7px;background:#1b2740;color:var(--accent);\n  border:1px solid #273757;white-space:nowrap}\n.bar{margin-top:13px}\n.bar .lab{display:flex;justify-content:space-between;font-size:12px;color:var(--mut);margin-bottom:5px;font-variant-numeric:tabular-nums}\n.bar .lab b{color:var(--fg);font-weight:600}\n.track{height:9px;border-radius:6px;background:#0a0e16;overflow:hidden;border:1px solid #1d2638}\n.fill{height:100%;border-radius:6px;transition:width .6s cubic-bezier(.2,.8,.2,1)}\n.fill.u{background:linear-gradient(90deg,#2f80ed,#5b9dff)}\n.fill.m{background:linear-gradient(90deg,#8b5bff,#c07bff)}\n.fill.hot{background:linear-gradient(90deg,#e3b341,#f85149)}\n.temp{font-variant-numeric:tabular-nums}\nfooter{margin-top:26px;text-align:center;color:var(--mut);font-size:12px}\n.off{opacity:.45}\n.sec{font-size:12px;letter-spacing:1.2px;text-transform:uppercase;color:var(--mut);font-weight:600;margin:26px 2px 10px}\n.big2{font-size:22px;font-weight:650;font-variant-numeric:tabular-nums;margin-top:6px}\ntable.t{width:100%;border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums;margin-top:10px}\ntable.t th{color:var(--mut);font-weight:600;text-align:left;padding:6px 8px;border-bottom:1px solid var(--bd)}\ntable.t td{padding:6px 8px;border-bottom:1px solid #1a2233}\n.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--accent)}\n</style></head><body><div class="wrap">\n<header>\n  <div class="brand"><div class="logo">&#9881;</div>\n    <div><h1>duo engine</h1><div class="sub" id="host"></div></div></div>\n  <div class="live"><span class="dot" id="livedot"></span><span id="upd">connecting&hellip;</span></div>\n</header>\n<div class="banner">\n  <div class="mode"><span class="pill down" id="modepill">&mdash;</span>\n    <div><div class="big" id="modebig">&mdash;</div><div class="meta" id="modemeta"></div></div></div>\n  <div style="text-align:right"><div class="model" id="model">&mdash;</div>\n    <div class="meta" id="ctx"></div></div>\n</div>\n<div class="grid svc" id="svc"></div>\n<div class="grid gpu" id="gpu"></div>\n<h2 class="sec">Live speed</h2>\n<div class="grid svc" id="live"></div>\n<h2 class="sec">Engine setup and latest tests</h2>\n<div class="card" id="bench"></div>\n<footer>auto-refreshing every 2s &middot; <span id="age"></span></footer>\n</div>\n<script>\nconst $=s=>document.querySelector(s);\nfunction sdot(s){return \'<span class="sdot \'+s+\'"></span>\';}\nfunction role(name,mode){\n  if(/1080 Ti/.test(name)) return [\'Engine (CUDA split)\',\'CUDA\'];\n  if(/P620/.test(name))    return [\'Side model &middot; chat titles\',\'CUDA\'];\n  if(/7800 XT/.test(name)) return [mode===\'gaming\'?\'Free for games\':\'Engine (Vulkan)\',\'Vulkan\'];\n  return [\'&mdash;\',\'\'];\n}\nfunction bar(cls,label,val,max,unit){\n  const pct=max>0?Math.min(100,Math.round(val/max*100)):val;\n  const shown=unit===\'%\'?val+\'%\':(val.toLocaleString()+\' / \'+max.toLocaleString()+\' \'+unit);\n  return \'<div class="bar"><div class="lab"><span>\'+label+\'</span><b>\'+shown+\'</b></div>\'+\n    \'<div class="track"><div class="fill \'+cls+\'" style="width:\'+pct+\'%"></div></div></div>\';\n}\nlet last=0;\nasync function tick(){\n  let d;\n  try{ d=await (await fetch(\'/api/status\',{cache:\'no-store\'})).json(); }\n  catch(e){ $(\'#livedot\').className=\'dot red\'; $(\'#upd\').textContent=\'disconnected\'; return; }\n  last=Date.now();\n  $(\'#livedot\').className=\'dot\';\n  const mode=d.mode;\n  const pill=$(\'#modepill\');\n  pill.className=\'pill \'+(mode===\'gaming\'?\'gaming\':mode===\'normal\'?\'normal\':\'down\');\n  pill.textContent=mode===\'gaming\'?\'GAMING\':mode===\'normal\'?\'NORMAL\':\'DOWN\';\n  $(\'#modebig\').textContent=mode===\'gaming\'?\'Qwen3.5-9B · 1080 Ti\':mode===\'normal\'?(/glimmer/i.test(d.engine.model||\'\')?\'Glimmer 1.5 · both cards\':\'Qwen4-35B · both cards\'):\'engine offline\';\n  $(\'#modemeta\').innerHTML=d.game_detected?\'&#127918; game detected\':(mode===\'normal\'?\'idle &middot; Radeon free to switch\':\'&mdash;\');\n  $(\'#model\').textContent=d.engine.model||\'—\';\n  $(\'#ctx\').textContent=(d.engine.n_ctx?((d.engine.n_ctx/1024|0)+\'K context\'):\'\')+(d.engine.busy!=null?(d.engine.busy?\' · generating\':\' · idle\'):\'\');\n  // services\n  const eng=d.engine.up, side=d.side.up, sw=d.units[\'gpu-switch\']===\'active\';\n  $(\'#svc\').innerHTML=[\n    [\'Engine · :8080\', eng?\'ok\':\'bad\', eng?\'Online\':\'Offline\', eng?(d.engine.busy?\'generating…\':\'idle, ready\'):\'not responding\'],\n    [\'Side model · :8081\', side?\'ok\':\'bad\', side?\'Online\':\'Offline\', side?\'Quadro P620 · titles\':\'not responding\'],\n    [\'GPU switch\', sw?\'ok\':\'warn\', sw?\'Watching\':\'Stopped\', d.units[\'duo-engine\']+\' / \'+d.units[\'duo-gaming\']],\n  ].map(c=>\'<div class="card"><h3>\'+c[0]+\'</h3><div class="row">\'+sdot(c[1])+\n     \'<span class="state">\'+c[2]+\'</span></div><div class="hint">\'+c[3]+\'</div></div>\').join(\'\');\n  // gpus\n  $(\'#gpu\').innerHTML=(d.gpus||[]).map(g=>{\n    const [r,b]=role(g.name,mode);\n    const idle=/7800 XT/.test(g.name)&&mode===\'gaming\';\n    return \'<div class="card gpucard\'+(idle?\' off\':\'\')+\'"><div class="top"><div>\'+\n      \'<div class="nm">\'+g.name+\'</div><div class="role">\'+r+\'</div></div>\'+\n      \'<span class="tag">\'+b+\'</span></div>\'+\n      bar(\'u\',\'GPU load\',g.util,100,\'%\')+\n      bar(\'m\',\'VRAM\',g.mem_used,g.mem_total,\'MiB\')+\n      \'<div class="bar"><div class="lab"><span>Temp</span><b class="temp">\'+g.temp+\'°C</b></div>\'+\n      \'<div class="track"><div class="fill hot" style="width:\'+Math.min(100,g.temp)+\'%"></div></div></div>\'+\n      \'</div>\';\n  }).join(\'\');\n  // live speed\n  const L=d.live||{};\n  const v=(x,u)=>x==null?\'&mdash;\':(x+(u||\'\'));\n  $(\'#live\').innerHTML=L.metrics?[\n    [\'Reading prompts\', v(L.read_tps_now??L.read_tps_avg,\' tok/s\'), \'average \'+v(L.read_tps_avg,\' tok/s\')+\' · \'+(L.prompt_tokens||0).toLocaleString()+\' tokens\'],\n    [\'Writing replies\', v(L.write_tps_now??L.write_tps_avg,\' tok/s\'), \'average \'+v(L.write_tps_avg,\' tok/s\')+\' · \'+(L.tokens_written||0).toLocaleString()+\' tokens\'],\n    [\'Drafted tokens kept\', v(L.draft_kept_pct,\'%\'), \'DFlash-2 drafter\'],\n    [\'Prompt reused from cache\', v(L.cache_reuse_pct,\'%\'), (L.requests_processing||0)+\' request(s) running\'],\n  ].map(c=>\'<div class="card"><h3>\'+c[0]+\'</h3><div class="big2">\'+c[1]+\'</div><div class="hint">\'+c[2]+\'</div></div>\').join(\'\')\n  :\'<div class="card"><h3>Live speed</h3><div class="hint">Start the engine with --metrics (the systemd units in duo-engine/systemd do) to see live speeds here.</div></div>\';\n  // setup and tests\n  const B=d.bench||{};\n  let h=\'<h3>start-engine.sh runs</h3><div class="big2 mono" style="font-size:15px">\'+(B.setup||\'&mdash;\')+\'</div><div class="hint">\'+(B.setup_desc||\'\')+(B.setup_changed?\' · since \'+B.setup_changed:\'\')+\'</div>\';\n  if((B.tests||[]).length){\n    h+=\'<table class="t"><tr><th>Test</th><th>When</th><th>Setup</th><th>Turn</th><th>First token</th><th>Prose</th><th>JSON</th><th>Tools</th></tr>\'+\n      B.tests.map(t=>\'<tr><td>\'+t.test+\'</td><td>\'+t.when+\'</td><td class="mono">\'+t.setup+\'</td><td>\'+v(t.turn_s,\' s\')+\'</td><td>\'+v(t.first_token_s,\' s\')+\'</td><td>\'+v(t.prose_tps,\' tok/s\')+\'</td><td>\'+v(t.json_tps,\' tok/s\')+\'</td><td>\'+v(t.tools)+\'</td></tr>\').join(\'\')+\'</table>\';\n  } else h+=\'<div class="hint">No test results in duo-engine/work yet.</div>\';\n  $(\'#bench\').innerHTML=h;\n}\nsetInterval(()=>{ if(last){const s=((Date.now()-last)/1000|0);$(\'#upd\').textContent=\'updated \'+s+\'s ago\';$(\'#age\').textContent=\'last data \'+s+\'s ago\';} },1000);\n$(\'#host\').textContent=location.hostname;\ntick(); setInterval(tick,2000);\n</script></body></html>'

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store"); self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path.startswith("/api/status"):
            self._send(200, json.dumps(status()).encode(), "application/json")
        elif self.path in ("/", "/index.html"):
            self._send(200, HTML.encode(), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8090), H).serve_forever()
