"""Start the local Windows demo on an available loopback port."""
import asyncio
import json
import os
import socket
import sys
from http.client import HTTPConnection
from pathlib import Path

import uvicorn


def check_demo(port):
    connection = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        for method, path in [("GET", "/"), ("GET", "/health"), ("POST", "/sample-predict/jazz")]:
            connection.request(method, path)
            response = connection.getresponse()
            body = response.read()
            if response.status != 200 or not body:
                raise RuntimeError((path, response.status, body[:200]))
            if path == "/" and b"Music DOMAIN AI" not in body:
                raise RuntimeError("Unexpected demo page")
            if path == "/health" and json.loads(body)["status"] != "ok":
                raise RuntimeError("Model unavailable")
            print(path, response.status, body[:120] if method == "POST" else "")
    finally:
        connection.close()


def configure_local_model():
    if os.getenv("MODEL_PATH"):
        return
    for name in ("efficientat_v26_rock", "efficientat_v24_focus", "efficientat_v23_refit"):
        local = Path("models/local") / name
        if all(local.with_suffix(s).is_file() for s in (".onnx", ".meta.json", ".filters.npz")):
            os.environ["MODEL_PATH"] = str(local.with_suffix(".onnx"))
            return
    for path in ("models/checkpoints/efficientat.onnx", "models/local/panns.onnx"):
        if os.path.isfile(path):
            os.environ["MODEL_PATH"] = path
            return


async def main():
    configure_local_model()
    os.environ.setdefault("ORT_THREADS", str(min(4, os.cpu_count() or 2)))
    server = uvicorn.Server(uvicorn.Config("app.main:app", log_level="warning"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Startup failed")
                await asyncio.sleep(0.1)
            url = f"http://127.0.0.1:{port}/"
            if "--check" in sys.argv:
                await asyncio.to_thread(check_demo, port)
                return
            print(f"Demo đang chạy tại {url}\nĐóng cửa sổ này để dừng demo.")
            try:
                os.startfile(url)
            except OSError:
                print("Hãy mở địa chỉ trên trong trình duyệt.")
            await task
        finally:
            server.should_exit = True
            await task


if __name__ == "__main__":
    asyncio.run(main())

