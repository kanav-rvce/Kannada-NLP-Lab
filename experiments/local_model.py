"""Start or stop the Kannada model demo on Windows."""

import ctypes
from ctypes import wintypes
from hashlib import sha256
import os
from pathlib import Path
import sys
from threading import Thread

PROJECT_PATH = os.path.normcase(str(Path(__file__).resolve().parent.parent))
PROJECT_ID = sha256(PROJECT_PATH.encode("utf8")).hexdigest()[:24]
EVENT_NAME = rf"Local\KannadaNLP-{PROJECT_ID}"
WEB_EVENT_NAME = EVENT_NAME + "-Web"
ERROR_FILE_NOT_FOUND = 2
ERROR_ALREADY_EXISTS = 183
EVENT_MODIFY_STATE = 0x0002
INFINITE = 0xFFFFFFFF

kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.CreateEventW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR)
kernel.CreateEventW.restype = wintypes.HANDLE
kernel.OpenEventW.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
kernel.OpenEventW.restype = wintypes.HANDLE
kernel.SetEvent.argtypes = (wintypes.HANDLE,)
kernel.SetEvent.restype = wintypes.BOOL
kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
kernel.WaitForSingleObject.restype = wintypes.DWORD
kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
kernel.CloseHandle.restype = wintypes.BOOL


def stop_when_signaled(event):
    if kernel.WaitForSingleObject(event, INFINITE) == 0:
        # Signal exits even when the console is blocked waiting for input.
        os._exit(0)


def start(web=False, open_browser=True):
    ctypes.set_last_error(0)
    event = kernel.CreateEventW(None, True, False, WEB_EVENT_NAME if web else EVENT_NAME)
    error = ctypes.get_last_error()
    if not event:
        raise ctypes.WinError(error)
    if error == ERROR_ALREADY_EXISTS:
        kernel.CloseHandle(event)
        print("The Kannada model is already running. Use stop.bat to close it.")
        return

    # Windows releases the process's event handle on exit, including Ctrl+C.
    Thread(target=stop_when_signaled, args=(event,), daemon=True).start()
    if web:
        from .demo_ui import serve
        serve(open_browser=open_browser)
        return

    print("Loading the saved Kannada model...", flush=True)
    import torch
    from .corpus import tokenize
    from .demo import best_neural, generate
    from .neural import load_model

    torch.set_num_threads(2)
    kind = best_neural()
    model, vocab = load_model(kind)
    print(f"{kind} is ready. Enter a Kannada prompt. Type exit to quit.")
    while True:
        try:
            prompt = input("Kannada prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if prompt.casefold() in {"quit", "exit"}:
            return
        if not tokenize(prompt):
            print("Enter text containing Kannada words.")
            continue
        result = generate(model, vocab, prompt, steps=20, seed=42)
        print(result["continuation"])


def request_stop(event_name):
    event = kernel.OpenEventW(EVENT_MODIFY_STATE, False, event_name)
    if not event:
        error = ctypes.get_last_error()
        if error == ERROR_FILE_NOT_FOUND:
            return False
        raise ctypes.WinError(error)
    try:
        if not kernel.SetEvent(event):
            raise ctypes.WinError(ctypes.get_last_error())
        return True
    finally:
        kernel.CloseHandle(event)


def stop():
    if request_stop(WEB_EVENT_NAME) or request_stop(EVENT_NAME):
        print("Stop signal sent to the Kannada model.")
    else:
        print("The Kannada model is already stopped.")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["stop"]:
        stop()
    elif args == ["start"]:
        start()
    elif args in (["web"], ["web", "--no-browser"]):
        start(web=True, open_browser="--no-browser" not in args)
    else:
        sys.exit("Usage: python -m experiments.local_model {start|web|stop}")
