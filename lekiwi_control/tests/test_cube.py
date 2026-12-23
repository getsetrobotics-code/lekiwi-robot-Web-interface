"""The yellow cube must be found in real, dim pictures (tests/real/*.png) and not where there is none."""
import json, math, pathlib, sys
R0 = pathlib.Path(__file__).parents[1]; sys.path.insert(0, str(R0))
import cv2, numpy as np
from perception import find_cubes
from vslam import camera_mount
R, t = camera_mount(json.loads((R0 / "config.json").read_text())["front_camera"]); f = 320 / math.tan(math.radians(35)); K = np.array([[f, 0, 320], [0, f, 240], [0, 0, 1]])
for p in sorted((R0 / "tests/real").glob("*.png")):
    img = cv2.imread(str(p))
    for dim in (1, .7, .5):
        im = (img * dim).astype(np.uint8); c = find_cubes(im, K, R, t); print(p.name, dim, c)
        assert "yellow" in c and abs(c["yellow"][0][0] - 297) < 6 and abs(c["yellow"][0][3] - 421) < 6 and len(c) == 1
    im = img.copy(); im[335:430, 285:370] = im[335:430, 375:460]; c = find_cubes(im, K, R, t); assert not c, c
print("cube: passed")
