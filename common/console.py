"""Windows terminals often can't print ₹, emojis or Hindi headlines and crash with
UnicodeEncodeError. Calling utf8_console() at the start of a script fixes that."""
import sys


def utf8_console():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):  # e.g. inside Jupyter, where it's already fine
            pass
