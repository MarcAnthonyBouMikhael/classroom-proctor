from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from threading import Timer
import sys
import webbrowser

import uvicorn

from proctor.core import Thresholds
from proctor.storage import Store
from proctor.web import create_app
from proctor.workflow import Workflow


@contextmanager
def use_data_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "instance.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("Another monitor already opened this data folder.") from exc
        yield


def main():
    parser = ArgumentParser(description="Start the local classroom behavior monitor.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "ClassroomProctor")
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    address = f"http://127.0.0.1:{args.port}"
    with use_data_dir(args.data_dir):
        limits = Thresholds.load(args.thresholds)
        store = Store(args.data_dir)
        store.recover()
        workflow = Workflow(store, root / "models", limits)
        print(f"Open {address}. Saved reviews are in {args.data_dir}.", flush=True)
        if not args.no_browser:
            timer = Timer(1, webbrowser.open, args=(address,))
            timer.daemon = True
            timer.start()
        uvicorn.run(create_app(workflow, root / "web"), host="127.0.0.1", port=args.port,
                    access_log=False, proxy_headers=False, timeout_graceful_shutdown=4)


if __name__ == "__main__":
    main()
