"""Overlay the monitor's warnings on the existing PPO video (validation seed 802, density 0.20). Visualisation only."""
import json, subprocess, sys
thr = float(sys.argv[1]); src, sig, out = sys.argv[2], sys.argv[3], sys.argv[4]
r = json.loads(open(sig).readline())
ttc = [9e9 if v is None else v for v in r["ttc"]]; T = r["steps"]
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
start = 14.0
segs = []
for k, v in enumerate(ttc):
    t0, t1 = k * 0.1, (k + 1) * 0.1
    if t1 < start:
        continue
    if v <= thr:
        col, txt = "red", f"TAKE OVER\\: collision predicted in {v:.1f} s"
    elif v < 9e9:
        col, txt = "orange", f"CAUTION\\: conflict predicted in {v:.1f} s"
    else:
        col, txt = "0x15803d", "Monitor\\: no predicted conflict"
    segs.append((t0, t1, col, txt))
segs.append((T * 0.1, T * 0.1 + 3, "black", f"COLLISION at {T*0.1:.1f} s"))
f = []
for t0, t1, col, txt in segs:
    en = f"between(t,{t0:.2f},{t1:.2f})"
    f.append(f"drawbox=x=0:y=ih-52:w=iw:h=52:color={col}@0.85:t=fill:enable='{en}'")
    f.append(f"drawtext=fontfile={F}:text='{txt}':fontcolor=white:fontsize=24:x=(w-tw)/2:y=h-38:enable='{en}'")
vf = f"tpad=stop_mode=clone:stop_duration=3," + ",".join(f) + f",trim={start}:{T*0.1+3},setpts=PTS-STARTPTS"
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-vf", vf, "-r", "10", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-crf", "23", out], check=True)
print("ok", out)
