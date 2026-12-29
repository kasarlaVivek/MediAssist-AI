"""Temporary college demo. Keep the token in the operator's desktop session."""
import hashlib
import os
from pathlib import Path
import queue
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
import webbrowser

root = Path(__file__).resolve().parents[1]
folder = root / "artifacts/reports"
client = folder / "cloudflared.exe"
smoke = "--smoke" in sys.argv
port = 8099 if smoke else 8000
status = folder / ("offline-check.txt" if smoke else "college-demo-status.txt")
stage = max((root / "railway-release").glob("build-*/serve.py"), key=lambda p:p.stat().st_mtime).parent
events = queue.Queue()
token = secrets.token_urlsafe(36)
stop = threading.Event()
local = f"http://127.0.0.1:{port}"
def notify(message):
    status.write_text(message, encoding="utf-8")
    events.put(message)

def run():
    tunnel = None
    try:
        notify("Checking the demo package...")

        os.environ.update(APP_ENV="hosted", PROFILES_DIR=str(root/"storage/results/profiles"), DEMO_SAMPLES_DIR=str(root/"MediAssist-Uploadables"), PHASE6_API_TOKEN=token)
        session = folder / "college-sessions" / secrets.token_hex(10)
        for n in ("6", "85", "95"):
            os.environ["PHASE"+n+"_STORAGE_DIR"] = str(session/n)
        sys.path.insert(0,str(stage))
        from serve import app, check_release
        import httpx
        import uvicorn
        check_release()
        del os.environ["PHASE6_API_TOKEN"]
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",port))
            server = uvicorn.Server(uvicorn.Config(app,access_log=False,log_level="error",proxy_headers=False))
            web_thread = threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
            web_thread.start()
            for _ in range(100):
                if stop.wait(.1): return
                if server.started: break
            with httpx.Client(base_url=local,trust_env=False,timeout=30) as test:
                test.get("/").raise_for_status()
                test.get("/api/v1/models",headers={"Authorization":"Bearer "+token}).raise_for_status()
            events.put(local)
            if smoke or "--local" in sys.argv or not client.is_file() or hashlib.sha256(client.read_bytes()).hexdigest() != "6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264":
                notify("Local demo ready at "+local+". Public sharing is off.")
                stop.wait()
                server.should_exit = True; web_thread.join(2)
                return
            notify("Local app ready. Connecting to Cloudflare...")
            for attempt in range(1, 4):
                if stop.is_set():
                    break
                notify(f"Checking public link (attempt {attempt}/3). Local app ready.")
                log_path = folder/"college-tunnel.log"
                with log_path.open("w", encoding="utf-8") as log:
                    tunnel = subprocess.Popen([str(client),"tunnel","--no-autoupdate","--protocol","http2","--url",local],
                        stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,
                        env={k:v for k,v in os.environ.items() if not k.startswith("PHASE")})
                    deadline = time.monotonic()+150
                    next_check = time.monotonic()+30
                    while not stop.wait(2) and tunnel.poll() is None and time.monotonic()<deadline:
                        lines = log_path.read_text(errors="replace")
                        match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com",lines)
                        if time.monotonic() < next_check or not match or "Registered tunnel connection" not in lines:
                            continue
                        public = match.group()
                        try:
                            with httpx.Client(base_url=public,timeout=6,trust_env=False) as check:
                                home = check.get("/")
                                if home.status_code != 200 or "MediAssist AI" not in home.text:
                                    continue
                                health = check.get("/api/health")
                                if health.status_code != 200 or health.json().get("status") != "ok":
                                    continue
                        except (httpx.HTTPError, ValueError):
                            next_check = time.monotonic()+10
                            continue
                        notify(public)
                        failures = 0
                        while not stop.wait(3) and tunnel.poll() is None:
                            if time.monotonic() < next_check:
                                continue
                            next_check = time.monotonic()+45
                            try:
                                response=httpx.get(public+"/api/health",timeout=6,trust_env=False)
                                if response.status_code!=200 or response.json().get("status")!="ok":
                                    raise ValueError("Health check failed")
                                failures=0
                            except (httpx.HTTPError,ValueError):
                                failures+=1
                                if failures>=2:
                                    notify("Public link disconnected. Local app still available.")
                                    break
                        break
                    if tunnel.poll() is None:
                        tunnel.terminate()
                        tunnel.wait(timeout=5)
                if stop.is_set():
                    break
            if not stop.is_set():
                notify("Cloudflare unavailable. Use Open on this computer or restart to retry.")
                stop.wait()
            server.should_exit = True; web_thread.join(2)
    except Exception as exc:
        notify("Startup error: "+type(exc).__name__+" "+str(exc).replace(token,"[hidden]")[:160])
    finally:
        if tunnel and tunnel.poll() is None: tunnel.terminate()

window=tk.Tk()
window.title("MediAssist AI | College demo")
panel=ttk.Frame(window,padding=22)
panel.pack()
message=tk.StringVar(value="Starting...")
ttk.Label(panel,text="MediAssist AI   /   College demo",font=("Segoe UI",15,"bold")).pack(anchor="w")
ttk.Label(panel,textvariable=message,wraplength=490,padding=(0,14)).pack(anchor="w")
def copy(value):
    window.clipboard_clear()
    window.clipboard_append(value)
def button(label, action):
    widget=ttk.Button(panel,text=label,command=action,state="disabled")
    widget.pack(fill="x",pady=3)
    return widget
urlbtn=button("Copy public link",lambda:copy(message.get()))
openbtn=button("Open public website",lambda:webbrowser.open(message.get()))
localbtn=button("Open local backup",lambda:webbrowser.open(local))
tokenbtn=button("Copy private operator token",lambda:copy(token))
ttk.Label(panel,text="Use synthetic data only. Keep this window open during the demo.").pack(pady=10)
def close():
    stop.set()
    try:
        if window.clipboard_get()==token: window.clipboard_clear()
    except tk.TclError: pass
    window.destroy()
ttk.Button(panel,text="Stop demo",command=close).pack(fill="x")
window.protocol("WM_DELETE_WINDOW",close)
def refresh():
    while not events.empty():
        item=events.get()
        if smoke and (item.startswith("Local demo ready") or item.startswith("Startup error")):
            print(item,flush=True)
            window.after(100, close)
        if item==local:
            localbtn.config(state="normal")
            tokenbtn.config(state="normal")
        else:
            message.set(item)
            for btn in (urlbtn,openbtn):btn.config(state="normal" if item.startswith("https://") else "disabled")
    window.after(250,refresh)
worker=threading.Thread(target=run,daemon=True)
if smoke: window.withdraw()
worker.start()
refresh()
window.mainloop()
worker.join(9)
if smoke:
    sys.exit(0 if status.read_text(encoding="utf-8").startswith("Local demo ready") else 1)
status.write_text("Stopped",encoding="utf-8")
