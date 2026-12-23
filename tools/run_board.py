#!/usr/bin/env python3
"""Non-interactive firmware runner: upload main.bin, press a menu key, capture UART.

Usage: run_board.py <main.bin> [--key t (one key per menu prompt, e.g. ln)] [--until "Total for"] [--timeout 3600] [--log path]
"""
import argparse, socket, subprocess, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Platform" / "sw"))
import serial  # noqa: E402
import upload  # noqa: E402


def start_local_server():
    """The platform's JTAG server (hw/jtag_server.tcl), but listening on localhost only."""
    def up():
        try:
            socket.create_connection(("localhost", upload.SERVER_PORT), timeout=0.5).close()
            return True
        except OSError:
            return False

    if up():
        return
    tcl = (Path(upload.__file__).resolve().parents[1] / "hw" / "jtag_server.tcl").read_text()
    if "-myaddr" not in tcl:
        assert "socket -server handle_client " in tcl
        tcl = tcl.replace("socket -server handle_client ", "socket -server handle_client -myaddr 127.0.0.1 ")
    with tempfile.NamedTemporaryFile("w", suffix="_jtag.tcl", delete=False) as f:
        f.write(tcl)
    subprocess.Popen(["vivado", "-mode", "tcl", "-source", f.name, "-notrace", "-nolog", "-nojournal"],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                     start_new_session=True)
    t0 = time.time()
    while not up():
        if time.time() - t0 > 90:
            sys.exit("JTAG server did not start")
        time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("--key", default="t")
    ap.add_argument("--until", default="Total for")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()

    port = upload.find_port()
    if not port:
        sys.exit("no serial port")
    start_local_server()
    log = open(a.log, "wb") if a.log else None
    with serial.Serial(port, 115200, timeout=0.1) as ser:
        buf = ""
        t0 = opened = time.time()
        while "SYNC" not in buf:
            d = ser.read(ser.in_waiting or 1)
            if d:
                buf += d.decode("utf-8", "replace")
            if time.time() - t0 > 120:
                sys.exit("timeout waiting for SYNC (press reset?)")
            # The bootloader sends SYNC once per reset. Opening the port resets
            # the board, and SYNC can arrive before the input buffer is flushed.
            if not d and time.time() - opened > 2:
                ser.close()
                time.sleep(0.5)
                ser.open()
                opened = time.time()
        if not upload.do_upload(a.bin):
            sys.exit("upload failed")
        ser.write(upload.BOOT_DONE)
        ser.flush()
        buf = ""
        t0 = time.time()
        sent = False
        keys_sent = 0
        prompts = 0
        done_at = None
        while True:
            d = ser.read(ser.in_waiting or 1)
            if d:
                if log:
                    log.write(d)
                    log.flush()
                s = d.decode("utf-8", "replace")
                buf += s
                sys.stdout.write(s)
                sys.stdout.flush()
            # Send one key per new menu prompt ("main>", "lab0>", ...).
            if not sent and buf.count(">") > prompts:
                time.sleep(0.2)
                ser.write(a.key[keys_sent].encode())
                keys_sent += 1
                prompts = buf.count(">")
                sent = keys_sent == len(a.key)
            if sent and done_at is None and a.until in buf:
                done_at = time.time()
            if done_at and time.time() - done_at > 3:
                break
            if time.time() - t0 > a.timeout:
                print("\n[run_board] timeout")
                break


if __name__ == "__main__":
    main()
