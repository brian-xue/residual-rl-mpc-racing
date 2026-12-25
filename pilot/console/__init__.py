"""The interactive control debugging console: a page in the browser, served from this computer (docs/console.md).

    uv run python -m pilot.console                    # starts the server and opens http://127.0.0.1:8230
    uv run python -m pilot.console --port 9000 --no-browser

    server.py   the runs of one server and what they look like as JSON; HTTP with nothing but the standard library
    static/     the page. It draws what it is given and asks for more. No physics, no control

Everything that drives a car is in ``pilot.session``, which does not know this package.
"""
