"""Autonomous modes against the simulated robot. usage: auto_test.py explore|goto|follow|pick OUTDIR"""
import asyncio, base64, json, math, os, pathlib, subprocess, sys, time
import aiohttp, ultralytics
sys.stdout.reconfigure(line_buffering=True)
ROOT = pathlib.Path(__file__).parents[1]; mode = sys.argv[1]; OUT = pathlib.Path(sys.argv[2]) / mode; OUT.mkdir(parents=True, exist_ok=True)
n = ["explore", "goto", "follow", "pick", "calibrate"].index(mode); NAV = os.environ.get("NAV", "astar path").split(); CLOSE = "CLOSE" in os.environ
n += 10 * ["astar", "dijkstra", "theta", "rrt"].index(NAV[0]) + 5 * CLOSE; PORT, C, O = 8130 + n, 6600 + 2 * n, 6601 + 2 * n
OUT = OUT.with_name(f"{mode}_{'_'.join(NAV)}{'_close' * CLOSE}"); OUT.mkdir(exist_ok=True)
for f in ("cube.json", "depth_scale.json", "camera_front.json"): (OUT / f).unlink(missing_ok=True)
(OUT / "camera_mount.json").unlink(missing_ok=True)
if mode != "calibrate": (OUT / "camera_mount.json").write_text('{"height_m": 0.15, "pitch_deg": 0.0}')
extra = {"follow": ["--picture", str(pathlib.Path(ultralytics.__file__).parent / "assets/bus.jpg"), "--start", *(["2.4", "0", "0", "--small"] if CLOSE else ["0", "0", "0.5"])],
         "pick": ["--cube", "1.0", "0.45", "--forward", "0.12"], "calibrate": ["--height", "0.07", "--pitch", "-7", "--forward", "0.12", "--slippery", "--cube", "0.55", "0.0"], "explore": ["--start", "-1.0", "-1.5", "1.57"]}.get(mode, [])
P = [subprocess.Popen([sys.executable, str(ROOT / "tests/sim.py"), "--cmd", str(C), "--obs", str(O), *extra], stdout=open(OUT / "sim.log", "w"), stderr=subprocess.STDOUT),
     subprocess.Popen([sys.executable, str(ROOT / "server.py"), "--sim", "--robot", "127.0.0.1", "--cmd", str(C), "--obs", str(O), "--port", str(PORT), "--data", str(OUT)], stdout=open(OUT / "server.log", "w"), stderr=subprocess.STDOUT)]


async def main(limit):
    u = f"http://127.0.0.1:{PORT}"
    async with aiohttp.ClientSession() as h:
        for _ in range(60):
            try: ws = await h.ws_connect(u + "/ws", headers={"Origin": u}, max_msg_size=0); break
            except aiohttp.ClientError: await asyncio.sleep(.3)
        S, notes, grid = {}, [], {}
        async def rx():
            async for m in ws:
                m = m.json()
                if m["type"] == "state": S.clear(); S.update(m)
                elif m["type"] == "note": notes.append(m["text"])
                else: grid.update(m)
        async def beat():
            while True: await ws.send_json({"type": "drive", "x": 0, "y": 0, "theta": 0}); await asyncio.sleep(.066)
        tasks = [asyncio.create_task(rx())]
        while not (S.get("connected") and S["yolo"]["device"] and S["yolo"]["ms"] > 5 and (S["auto"]["ahead"] or mode == "calibrate")): await asyncio.sleep(.2)
        await ws.send_json({"type": "auto", "mode": "explore"}); await asyncio.sleep(.3); assert not S["auto"]["mode"] and notes, "ran without being enabled"
        await ws.send_json({"type": "enable"}); tasks.append(asyncio.create_task(beat())); await asyncio.sleep(.4)
        cmd = {"type": "auto", "mode": mode}
        if mode == "goto": cmd |= {"x": 2.3, "y": -1.05}   # straight line passes through a box
        if mode == "pick":
            await ws.send_json({"type": "teach", "what": "cube"}); await asyncio.sleep(.2); print("cube seen at", S["auto"]["cube"])
            arm = {"shoulder_pan": 0, "elbow_flex": 20, "wrist_flex": 30, "wrist_roll": 0, "gripper": 60}
            J = {"ready": arm | {"shoulder_lift": -60}, "above": arm | {"shoulder_lift": 20}, "grasp": arm | {"shoulder_lift": 40}}
            f = {**J, "cube": [0.46, 0.0], "colour": "red"}
            for what in ("grasp", "above", "ready"):
                for j, v in J[what].items(): await ws.send_json({"type": "arm", "joint": j, "value": v})
                while any(abs(S["arm"][j] - v) > 1 for j, v in J[what].items()): await asyncio.sleep(.1)
                await ws.send_json({"type": "teach", "what": what}); await asyncio.sleep(.2)
            print("taught", S["auto"]["taught"], notes[-3:])
        t0 = time.time()
        if mode == "calibrate":
            await ws.send_json({"type": "auto", "mode": "goto", "x": 1, "y": 0}); await asyncio.sleep(.4); assert not S["auto"]["mode"]; print("before:", notes[-1])
            await ws.send_json(cmd); await asyncio.sleep(.4); assert S["auto"]["mode"] == mode, notes; last = ""
            while S["auto"]["mode"]:
                if S["auto"]["text"] != last: last = S["auto"]["text"]; print(f"  {time.time()-t0:4.0f}s {last} truth {[round(v,3) for v in S['truth']]}")
                await asyncio.sleep(.05)
            assert "Calculating" in S["auto"]["text"], S["auto"]["text"]; stop0 = time.time()
            while "Calculating" in S["auto"]["text"]: await asyncio.sleep(.1)
            print(f"  {time.time()-t0:4.0f}s", S["auto"]["text"], "truth", [round(v, 3) for v in S["truth"]]); m = json.loads((OUT / "camera_mount.json").read_text()); print(m)
            assert abs(m["height_m"] - .07) < .007 and abs(m["turn_scale"] * 1.22 - 1) < .03 and .75 < (m["depth_ratio"] or 0) < 1.3 and S["slam"]["calibrated"] and math.hypot(*S["truth"][:2]) < .25 and S["armed"]
            await asyncio.sleep(2.5); assert S["slam"]["checked"] and abs(S["slam"]["pitch"] - m["pitch_deg"]) < 1; t1 = list(S["truth"])
            dx, dy, c, n = 2.3 - t1[0], -1.05 - t1[1], math.cos(t1[2]), math.sin(t1[2])  # the map starts where the robot stands now
            await ws.send_json({"type": "auto", "mode": "goto", "x": c * dx + n * dy, "y": c * dy - n * dx}); await asyncio.sleep(.6); assert S["auto"]["mode"] == "goto", notes
            t0 = time.time()
            while S["auto"]["mode"] and time.time() - t0 < 60:
                await asyncio.sleep(1); print("   ", round(time.time() - t0), S["auto"]["text"], "truth", [round(v, 2) for v in S["truth"]], "map", S["slam"]["pose"], S["slam"]["status"], "ahead", S["auto"]["ahead"])
            t = S["truth"]; print("then drove to a point behind a box:", S["auto"]["text"], [round(v, 2) for v in t], "closest", round(S["near"], 2)); assert math.hypot(t[0] - 2.3, t[1] + 1.05) < .3 and S["near"] > .17
            print("calibrate PASSED"); [x.cancel() for x in tasks]; return
        if mode == "pick":  # the cube position is taught by driving to it once in reality; here it is set directly
            assert S["auto"]["taught"] == ["above", "cube", "grasp", "ready"]
            taught = json.loads((OUT / "cube.json").read_text()); taught["cube"] = [0.46 - 0.02, 0.0]  # near edge of the cube
            (OUT / "cube.json").write_text(json.dumps(taught)); await ws.close(); return "restart"
        await ws.send_json({"type": "nav", "route": NAV[0], "drive": NAV[1]}); await asyncio.sleep(.3); assert [S["auto"]["route"], S["auto"]["drive"]] == NAV
        await ws.send_json(cmd); await asyncio.sleep(.5)
        assert S["auto"]["mode"] == mode, notes
        last = ""
        while time.time() - t0 < limit and S["auto"]["mode"]:
            if S["auto"]["text"][:18] != last: last = S["auto"]["text"][:18]; print(f"  {time.time()-t0:4.0f}s {S['auto']['text']} {S['auto']['route_info']} truth {[round(v,2) for v in S['truth']]}")
            if CLOSE and int((time.time() - t0) * 10) % 10 == 0: print("     yolo", round(S["yolo"]["ms"]), "ms", [(d["label"], d["box"]) for d in S["yolo"]["found"].get("front", [])][:3], S["auto"]["text"], "ahead", S["auto"]["ahead"], "x", round(S["truth"][0], 2))
            if mode == "follow" and time.time() - t0 > (12 if CLOSE else 34): break
            await asyncio.sleep(.1)
        a, t, p = S["auto"], S["truth"], S["slam"]["pose"]
        print(f"{mode}: '{a['text']}' {a['route_info']} after {time.time()-t0:.0f} s; truth {[round(v,2) for v in t]} VSLAM {p}; closest to anything {S['near']:.2f} m; mismatch {S['slam']['mismatch']}; depth scale {a['scale']}; notes {notes[1:]}; errors {a['error']} {S['slam']['error']}")
        if grid.get("grid"): (OUT / "grid.png").write_bytes(base64.b64decode(grid["grid"]["png"])); print("map size", grid["grid"]["h"], "x", grid["grid"]["w"], "m; loops", S["slam"]["loops"])
        off = 0 if mode != "follow" else None
        assert S["near"] > .17, "touched something"
        if mode == "goto": assert math.hypot(t[0] - 2.3, t[1] + 1.05) < .25
        if mode == "follow": assert .7 < 3.0 - t[0] < 1.6
        if mode == "explore":
            assert "explored" in a["text"] and math.hypot(t[0] + 1, t[1] + 1.5) < .3   # finished, and came back
            assert grid["grid"]["h"] > 4.2 and grid["grid"]["w"] > 3.7   # the room is 4.5 x 4 m
        if mode == "follow":   # any key takes over
            await ws.send_json({"type": "drive", "x": -.1, "y": 0, "theta": 0}); await asyncio.sleep(.4); assert not S["auto"]["mode"]; print("  take-over:", S["auto"]["text"])
        await ws.send_json({"type": "stop"}); await asyncio.sleep(.5); assert not S["armed"] and abs(S["vel"][0]) < .01
        print(mode, "PASSED"); [x.cancel() for x in tasks]


async def pick(limit):
    u = f"http://127.0.0.1:{PORT}"
    async with aiohttp.ClientSession() as h:
        for _ in range(60):
            try: ws = await h.ws_connect(u + "/ws", headers={"Origin": u}, max_msg_size=0); break
            except aiohttp.ClientError: await asyncio.sleep(.3)
        t0, sent, last, S = time.time(), False, "", {}
        while time.time() - t0 < limit:
            m = (await ws.receive()).json()
            await ws.send_json({"type": "drive", "x": 0, "y": 0, "theta": 0})
            if m["type"] == "note": print("  note", m["text"])
            if m["type"] != "state": continue
            S = m
            if not (S["connected"] and S["auto"]["ahead"]): continue
            if not S["armed"]: await ws.send_json({"type": "enable"}); continue
            if not sent: await ws.send_json({"type": "auto", "mode": "pick"}); sent = time.time(); continue
            if S["auto"]["text"] != last: last = S["auto"]["text"]; print(f"  {time.time()-sent:4.0f}s {last} cube {S['auto']['cube']} truth {[round(v,2) for v in S['truth']]}")
            if time.time() - sent > 1 and not S["auto"]["mode"]: break
        print(f"pick: '{S['auto']['text']}', cube held: {S['held']}, errors {S['auto']['error']}"); assert S["held"] and S["auto"]["text"] == "Cube picked up"; print("pick PASSED")

try:
    r = asyncio.run(asyncio.wait_for(main(float(sys.argv[3]) if len(sys.argv) > 3 else 70), 330))
    if r == "restart":
        P[1].terminate(); P[1].wait()
        P[1] = subprocess.Popen(P[1].args, stdout=open(OUT / "server2.log", "w"), stderr=subprocess.STDOUT)
        asyncio.run(asyncio.wait_for(pick(90), 100))
finally:
    for p in P: p.terminate()
