"""The 3D map in the real page: simulated robot, real depth network, headless Chrome. usage: cloud_test.py OUTDIR"""
import asyncio, base64, json, math, pathlib, subprocess, sys, tempfile, time
import aiohttp, numpy as np
ROOT = pathlib.Path(__file__).parents[1]; OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); PORT = 8124
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import sim, test_dense
for f in ("depth_scale.json", "camera_front.json"): (OUT / f).unlink(missing_ok=True)
(OUT / "camera_mount.json").write_text('{"height_m": 0.15, "pitch_deg": 0.0}')
(OUT / "depth_scale.json").write_text("1.47")          # a wrong value learned from slipping wheels, as on the real robot
P = []
def start(*a, log): P.append(subprocess.Popen(a, stdout=open(OUT / log, "w"), stderr=subprocess.STDOUT))

async def main():
    start(sys.executable, str(ROOT / "tests/sim.py"), "--cmd", "6565", "--obs", "6566", "--start", "-0.6", "-0.6", "0", log="sim.log")
    start(sys.executable, str(ROOT / "server.py"), "--sim", "--data", str(OUT), "--robot", "127.0.0.1", "--cmd", "6565", "--obs", "6566", "--port", str(PORT), log="server.log")
    start("google-chrome", "--headless=new", "--remote-debugging-port=9334", f"--user-data-dir={tempfile.mkdtemp(dir=OUT)}", "--window-size=1500,1150", "--no-first-run", "--enable-unsafe-swiftshader", "about:blank", log="chrome.log")
    async with aiohttp.ClientSession() as h:
        for _ in range(80):
            try: tabs = await (await h.get("http://127.0.0.1:9334/json")).json(); await h.get(f"http://127.0.0.1:{PORT}/"); break
            except Exception: await asyncio.sleep(.3)
        ws = await h.ws_connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"], max_msg_size=0); n = 0; bad = []
        async def cdp(m, **p):
            nonlocal n; n += 1; await ws.send_json({"id": n, "method": m, "params": p})
            while True:
                r = await ws.receive_json()
                if r.get("method") == "Runtime.exceptionThrown": bad.append(r["params"]["exceptionDetails"])
                if r.get("id") == n: return r.get("result", r)
        async def js(e): return (await cdp("Runtime.evaluate", expression=e, returnByValue=True, awaitPromise=True))["result"].get("value")
        async def st(): return json.loads(await js("JSON.stringify(st)"))
        async def key(k, down): await cdp("Input.dispatchKeyEvent", type="keyDown" if down else "keyUp", key=k, code="Key" + k.upper())
        async def shot(f): (OUT / f).write_bytes(base64.b64decode((await cdp("Page.captureScreenshot", format="png"))["data"]))
        await cdp("Runtime.enable"); await cdp("Page.enable"); await cdp("Page.navigate", url=f"http://127.0.0.1:{PORT}/")
        while not ((s := await st()).get("connected") and s["yolo"]["device"]): await asyncio.sleep(.3)
        await js("document.getElementById('enable').click()"); await asyncio.sleep(.4); assert (await st())["mine"]
        origin, late = s["truth"], []
        async def go(k, ok):            # hold a key until the robot got there
            await key(k, 1); t = time.time()
            while time.time() - t < 14 and not ok(s := await st()): late.append(s["slam"]["ms"]); await asyncio.sleep(.05)
            await key(k, 0); await asyncio.sleep(.2)
        turn = 0.0; t1 = time.time()
        while not (await st())["cloud"]["n"] and time.time() - t1 < 25: await asyncio.sleep(.3)
        s = await st(); print("standing still:", s["cloud"]); assert s["cloud"]["n"] > 500, "no map before moving"
        for _ in range(4):
            a0 = (await st())["truth"][2]; await go("z", lambda s: s["truth"][2] - a0 > 1.62)
        await go("w", lambda s: s["truth"][0] > .5); t0 = time.time()
        while time.time() - t0 < 20:
            s = await st(); print(f"  {s['cloud']}") if s["cloud"]["id"] != turn else None; turn = s["cloud"]["id"]; await asyncio.sleep(.4)
            if time.time() - t0 > 6 and "agree" in s["cloud"]["text"]: break
        assert s["cloud"]["n"] > 8000 and not s["cloud"]["error"], s["cloud"]
        raw = await (await h.get(f"http://127.0.0.1:{PORT}/cloud")).read(); m = len(raw) // 9; X = np.frombuffer(raw[:6 * m], "<i2").reshape(-1, 3) / 1000
        c, q = math.cos(origin[2]), math.sin(origin[2]); X = X @ np.array([[c, q, 0], [-q, c, 0], [0, 0, 1]]) + [origin[0], origin[1], 0]
        e = test_dense.surface_distance(X); up = X[:, 2] > .05
        print(f"{m} points; walls and boxes: median {np.median(e[up])*100:.1f} cm off, 90% within {np.quantile(e[up],.9)*100:.1f} cm; VSLAM {np.median(late):.0f} ms, worst {max(late)} ms; depth scale file {(OUT/'depth_scale.json').read_text()}")
        assert np.median(e[up]) < .15 and float((OUT / "depth_scale.json").read_text()) <= 1.12
        await shot("top.png"); await js("document.querySelector('[data-view=cloud]').click()"); await asyncio.sleep(1); await shot("3d.png")
        box = json.loads(await js("JSON.stringify(document.getElementById('cloud').getBoundingClientRect())")); x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2; e0 = json.loads(await js("JSON.stringify(cam3)"))
        await cdp("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="left", clickCount=1); await cdp("Input.dispatchMouseEvent", type="mouseMoved", x=x + 120, y=y + 60, button="left"); await cdp("Input.dispatchMouseEvent", type="mouseReleased", x=x + 120, y=y + 60, button="left")
        await cdp("Input.dispatchMouseEvent", type="mouseWheel", x=x, y=y, deltaX=0, deltaY=-400); e1 = json.loads(await js("JSON.stringify(cam3)")); assert e1["a"] != e0["a"] and e1["d"] < e0["d"], (e0, e1); await shot("3d_turned.png")
        assert (await st())["auto"]["mode"] is None, "turning the view sent the robot somewhere"
        await js("document.getElementById('save').click()"); await asyncio.sleep(1); f = max((OUT / "maps").glob("*.ply"), key=lambda p: p.stat().st_mtime); d = f.read_bytes(); print("saved", d[:90], len(d)); assert b"uchar red" in d[:400]
        await js("document.getElementById('reset').click()"); await asyncio.sleep(1.2); s = await st(); assert s["cloud"]["n"] < m / 3, s["cloud"]      # a new map from the present view only
        assert not bad, bad; print("PASS")

try: asyncio.run(asyncio.wait_for(main(), 100))
finally:
    for p in P: p.terminate()
