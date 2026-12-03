"""Contact sheet of a rendered scene: python sheet.py <id> [n] [cols] [width]   ->  out/tmp/sheet_<id>.jpg"""
import sys
import cv2
import numpy as np

sid = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 4
width = int(sys.argv[4]) if len(sys.argv) > 4 else 1840
path = sid if sid.endswith(".mp4") else f"out/scenes/{sid}.mp4"
cap = cv2.VideoCapture(path)
N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
tw = width // cols
th = tw * 9 // 16
tiles = []
for f in np.linspace(8, N - 6, n).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
    ok, im = cap.read()
    if not ok:
        continue
    sm = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.putText(sm, f"{f / 30:.1f}s", (tw - 70, th - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    tiles.append(sm)
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
out = f"out/tmp/sheet_{sid.split('/')[-1].replace('.mp4', '')}.jpg"
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 84])
print(out, N, "frames")
