"""Drives the real page in headless Chrome against the simulated robot. Never touches the real one."""
import asyncio, base64, json, pathlib, subprocess, sys, tempfile, time
import aiohttp, ultralytics
ROOT = pathlib.Path(__file__).parents[1]; OUT = pathlib.Path(sys.argv[1]); PORT = 8123
pic = pathlib.Path(ultralytics.__file__).parent / "assets/bus.jpg"
procs = []
(OUT / "camera_mount.json").write_text('{"height_m": 0.15, "pitch_deg": 0.0}')
def start(*a, log):
    p = subprocess.Popen(a, stdout=open(OUT / log, "w"), stderr=subprocess.STDOUT); procs.append(p); return p
sim_cmd = (sys.executable, str(ROOT / "tests/sim.py"), "--cmd", "6555", "--obs", "6556", "--picture", str(pic))


async def main():
    sim = start(*sim_cmd, log="sim.log")
    start(sys.executable, str(ROOT / "server.py"), "--sim", "--data", str(OUT), "--robot", "127.0.0.1", "--cmd", "6555", "--obs", "6556", "--port", str(PORT), log="server.log")
    prof = tempfile.mkdtemp(dir=OUT)
    start("google-chrome", "--headless=new", "--remote-debugging-port=9333", f"--user-data-dir={prof}", "--window-size=1500,1150", "--no-first-run", "about:blank", log="chrome.log")
    async with aiohttp.ClientSession() as h:
        for _ in range(60):
            try:
                tabs = await (await h.get("http://127.0.0.1:9333/json")).json(); await h.get(f"http://127.0.0.1:{PORT}/"); break
            except Exception: await asyncio.sleep(.3)
        for hdr in ({"Origin": "http://evil.example"}, {}, {"Host": "evil.example"}):
            r = await h.get(f"http://127.0.0.1:{PORT}/ws", headers=hdr); print("foreign request", hdr, r.status); assert r.status == 403
        ws = await h.ws_connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"], max_msg_size=0)
        n = 0; errors = []
        async def cdp(m, **p):
            nonlocal n; n += 1; await ws.send_json({"id": n, "method": m, "params": p})
            while True:
                r = await ws.receive_json()
                if r.get("method") in ("Runtime.exceptionThrown",): errors.append(r["params"]["exceptionDetails"])
                if r.get("id") == n: return r.get("result", r)
        async def js(e): return (await cdp("Runtime.evaluate", expression=e, returnByValue=True))["result"].get("value")
        async def st(): return json.loads(await js("JSON.stringify(st)"))
        async def key(k, down): await cdp("Input.dispatchKeyEvent", type="keyDown" if down else "keyUp", key=k, code="Space" if k == " " else "Key" + k.upper())
        async def hold(k, s): await key(k, 1); await asyncio.sleep(s); await key(k, 0)
        async def shot(f): (OUT / f).write_bytes(base64.b64decode((await cdp("Page.captureScreenshot", format="png"))["data"]))
        await cdp("Runtime.enable"); await cdp("Page.enable"); await cdp("Page.navigate", url=f"http://127.0.0.1:{PORT}/")
        for _ in range(60):
            await asyncio.sleep(.4); s = await st()
            if s.get("connected") and s["yolo"]["device"]: break
        await hold("w", .5); s = await st(); assert max(map(abs, s["truth"])) == 0, "moved before enabling"
        await js("document.getElementById('enable').click()"); await asyncio.sleep(.4); s = await st(); assert s["mine"], s
        a0 = dict(s["arm"])
        await hold("w", 3); await asyncio.sleep(.3); s = await st(); print("forward 3 s", s["truth"]); assert .2 < s["truth"][0] < .35
        await hold("z", 1.5); await asyncio.sleep(.3); s = await st(); print("rotate left", s["truth"]); assert s["truth"][2] > .4
        await hold("x", 1.5); await hold("a", 2.5); await asyncio.sleep(.3); s = await st(); print("left", s["truth"]); assert s["truth"][1] > .15
        await hold("i", 1); await asyncio.sleep(1); s = await st(); print("shoulder", a0["shoulder_lift"], "->", s["arm"]["shoulder_lift"]); assert s["arm"]["shoulder_lift"] > -90
        assert abs(s["arm"]["elbow_flex"] - a0["elbow_flex"]) < .1
        await hold("d", 4); await hold("w", 2); await hold("a", 3)
        await asyncio.sleep(1.2); s = await st(); await shot("page.png")
        p, t = s["slam"]["pose"], s["truth"]; print("VSLAM", p, "truth", [round(v, 3) for v in t], s["slam"]); print("YOLO", s["yolo"])
        assert max(abs(p[0]-t[0]), abs(p[1]-t[1])) < .1; assert s["yolo"]["found"]["front"]
        await key("w", 1); await asyncio.sleep(1); v = (await st())["vel"][0]; t0 = time.time(); await key(" ", 1)
        off = None
        while time.time() - t0 < 1.5:
            s = await st(); off = off or (not s["armed"] and time.time() - t0)
            if abs(s["vel"][0]) < .01: break
            await asyncio.sleep(.02)
        print(f"STOP: speed {v} -> {s['vel'][0]}, control off after {off:.2f} s, standing still after {time.time() - t0:.2f} s, robot at {s['hz']} Hz"); assert off < .3 and time.time() - t0 < .8; assert v > .05 and abs(s["vel"][0]) < .01 and not s["armed"]
        await key(" ", 0); await key("w", 0)
        await js("document.getElementById('save').click()"); await asyncio.sleep(.5); print("note:", await js("document.getElementById('note').textContent"))
        # autopilot buttons, map click, and taking over with a key
        await js("document.getElementById('enable').click()"); await asyncio.sleep(.4)
        await js("document.querySelector('[data-m=explore]').click()"); await asyncio.sleep(9); s = await st(); print("explore:", s["auto"]["mode"], s["auto"]["text"]); assert s["auto"]["mode"] == "explore"
        await shot("auto.png"); await key("s", 1); await asyncio.sleep(.4); await key("s", 0); await asyncio.sleep(.3); s = await st(); print("key pressed:", s["auto"]["mode"], s["auto"]["text"]); assert not s["auto"]["mode"] and s["armed"]
        await js("(()=>{const g=[1.0,0.3];$('map').onclick({offsetX:view.W/2-(g[1]-view.cy)*view.s,offsetY:view.H/2-(g[0]-view.cx)*view.s})})()"); await asyncio.sleep(.5); s = await st(); print("map click:", s["auto"]["mode"], s["auto"]["goal"]); assert s["auto"]["mode"] == "goto" and abs(s["auto"]["goal"][0] - 1) < .05 and abs(s["auto"]["goal"][1] - .3) < .05
        await key(" ", 1); await key(" ", 0); await asyncio.sleep(.4); s = await st(); assert not s["armed"] and not s["auto"]["mode"]
        # lost connection to the robot, then recovery without moving on its own
        await js("document.getElementById('enable').click()"); await asyncio.sleep(.3); await key("w", 1); await asyncio.sleep(.5)
        sim.kill(); await asyncio.sleep(2.2); s = await st(); assert not s["connected"] and not s["armed"]; await key("w", 0)
        start(*sim_cmd, log="sim2.log"); 
        for _ in range(40):
            await asyncio.sleep(.3); s = await st()
            if s["connected"]: break
        await asyncio.sleep(1); s = await st(); print("reconnected", s["connected"], "armed", s["armed"], "truth", s["truth"]); assert s["connected"] and not s["armed"] and max(map(abs, s["truth"])) == 0
        # page dies while driving
        await js("document.getElementById('enable').click()"); await asyncio.sleep(.3); await key("w", 1); await asyncio.sleep(1)
        await cdp("Page.navigate", url="about:blank"); await asyncio.sleep(.8)
        await cdp("Page.navigate", url=f"http://127.0.0.1:{PORT}/"); await asyncio.sleep(1); s = await st(); print("after closing page: speed", s["vel"][0], "armed", s["armed"]); assert not s["armed"] and abs(s["vel"][0]) < .01
        await cdp("Emulation.setDeviceMetricsOverride", width=420, height=900, deviceScaleFactor=1, mobile=True); await asyncio.sleep(.5)
        print("narrow page overflow px", await js("document.documentElement.scrollWidth-innerWidth")); print("page errors", [(e.get("text"), e.get("exception", {}).get("description"), e.get("url"), e.get("lineNumber")) for e in errors]); assert not errors
        print("ALL PASSED")

try: asyncio.run(asyncio.wait_for(main(), 90))
finally:
    for p in procs: p.terminate()
