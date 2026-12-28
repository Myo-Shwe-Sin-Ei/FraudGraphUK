"""
Make stdout and stderr UTF-8 on a Windows console.

    import console_utf8
    console_utf8.enable()

WHY. cp1252 is the default console encoding on this machine and cannot encode the warning
sign, the traffic light or the check mark that the project's scripts print, so a bare print()
can kill a run AFTER it has done all of its work. A matcher in the first build died exactly
that way on 1 Sep 2026: it finished its work, then raised UnicodeEncodeError on a summary
line before writing its output. Reconfiguring the streams costs nothing and is a no-op where it is unnecessary.

In the first build the same five-line block was pasted into eleven scripts. It lives here once. Any
script under scripts/ can import it by name, because Python puts the script's own directory
first on sys.path; scripts/cleaning/ adds the parent directory first.
"""
import sys


def enable():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
