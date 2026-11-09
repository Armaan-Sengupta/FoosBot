"""Log the In-Sight job's TCP output (count,X,Y,found,blobs per frame) to a CSV.

The job's Write TCP/IP is a TCP server on port 3000 sending
"TotalCount,X,Y,Found,BlobCount\r\n" after every inspection (X,Y = -1 when no
ball). Run this, put the emulator Online, then play the filmstrip.
"""
import argparse
import csv
import os
import socket
import time

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=3000)
ap.add_argument("--out", default=os.path.join(HERE, "ball_xy.csv"))
ap.add_argument("--count", type=int, default=900, help="stop after this many results")
ap.add_argument("--idle", type=float, default=120, help="stop after this many seconds with no data")
args = ap.parse_args()

sock = None
deadline = time.time() + args.idle
while sock is None:
    try:
        sock = socket.create_connection((args.host, args.port), timeout=2)
    except OSError:
        if time.time() > deadline:
            raise SystemExit(f"could not connect to {args.host}:{args.port}")
        time.sleep(1)
sock.settimeout(args.idle)
print(f"connected to {args.host}:{args.port}, writing {args.out}", flush=True)

n = 0
buf = b""
with open(args.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["result", "count", "x", "y", "found", "blobs"])
    try:
        while n < args.count:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf and n < args.count:
                line, buf = buf.split(b"\n", 1)
                fields = line.decode(errors="replace").strip().split(",")
                if len(fields) != 5:
                    continue
                w.writerow([n] + [s.strip() for s in fields])
                n += 1
                if n % 50 == 0:
                    f.flush()
                    print(f"{n} results", flush=True)
    except socket.timeout:
        print(f"no data for {args.idle}s, stopping", flush=True)

print(f"done: {n} results in {args.out}", flush=True)
