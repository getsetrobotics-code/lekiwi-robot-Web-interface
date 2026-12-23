"""The pictures must come back by themselves after the server or the robot was away. Simulated robot. usage: video_test.py OUTDIR"""
import asyncio, pathlib, subprocess, sys, tempfile, time
import aiohttp
ROOT = pathlib.Path(__file__).parents[1]; OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); procs = []
def start(*a, log):
    p = subprocess.Popen(a, stdout=open(OUT / log, "w"), stderr=subprocess.STDOUT); procs.append(p); return p
sim = lambda: start(sys.executable, str(ROOT / "tests/sim.py"), "--cmd", "6565", "--obs", "6566", log="sim.log")
srv = lambda: start(sys.executable, str(ROOT / "server.py"), "--sim", "--data", str(OUT), "--robot", "127.0.0.1", "--cmd", "6565", "--obs", "6566", "--port", "8124", log="server.log")
def kill(p): p.kill(); p.wait()
async def main():
    a, b = sim(), srv()
    start("google-chrome", "--headless=new", "--remote-debugging-port=9334", f"--user-data-dir={tempfile.mkdtemp(dir=OUT)}", "--no-first-run", "about:blank", log="chrome.log")
    async with aiohttp.ClientSession() as h:
        for _ in range(80):
            try: tabs = await (await h.get("http://127.0.0.1:9334/json")).json(); await h.get("http://127.0.0.1:8124/"); break
            except aiohttp.ClientError: await asyncio.sleep(.3)
        ws = await h.ws_connect(next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"], max_msg_size=0); n = 0
        async def cdp(m, **p):
            nonlocal n; n += 1; await ws.send_json({"id": n, "method": m, "params": p})
            while True:
                r = await ws.receive_json()
                if r.get("id") == n: return r["result"]
        async def js(e): return (await cdp("Runtime.evaluate", expression=e, returnByValue=True))["result"].get("value")
        await cdp("Page.navigate", url="http://127.0.0.1:8124/")
        async def flowing(what, limit=30):
            t = time.time(); first = None
            while time.time() - t < limit:
                x = await js("typeof video=='undefined'?null:[video.front.n,video.wrist.n]")
                if x and min(x) > 0:
                    if first is None: first = x
                    elif all(q - p >= 5 for p, q in zip(first, x)): break
                await asyncio.sleep(.2)
            else: raise AssertionError(what)
            seen = []
            for _ in range(25):      # sampled over 2.5 s: never blank, and no "stopped" text once settled
                seen.append(await js("[document.querySelector('#front img').naturalWidth,document.querySelector('#front span').style.display]")); await asyncio.sleep(.1)
            blank = sum(w != 640 for w, _ in seen); assert seen[-1][1] == "none" and blank <= 2, seen
            print(f"{what}: both pictures moving, blank in {blank} of 25 looks")
        await flowing("page opened")
        await js("document.getElementById('lensgo').click()"); await asyncio.sleep(2)
        r = await js("[document.getElementById('board').hidden, document.getElementById('boardtext').textContent, document.querySelector('#board canvas').width]"); print("lens screen:", r); assert not r[0] and "pictures" in r[1] and r[2] > 300
        import base64; (OUT / "board.png").write_bytes(base64.b64decode((await cdp("Page.captureScreenshot", format="png"))["data"]))
        await js("document.getElementById('boardend').click()"); await asyncio.sleep(.5); assert await js("document.getElementById('board').hidden && !st.lens.on")
        kill(b); await asyncio.sleep(3); print("server gone, page says:", await js("document.querySelector('#front span').textContent")); assert "stopped" in await js("document.querySelector('#front span').textContent")
        await js("video.front.n=video.wrist.n=0"); b = srv(); await flowing("server restarted, page not reloaded")
        kill(a); await asyncio.sleep(3); await js("video.front.n=video.wrist.n=0"); a = sim(); await flowing("robot restarted, page not reloaded")
    print("video: passed")
try: asyncio.run(main())
finally:
    for p in procs: p.kill()
