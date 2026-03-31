from graph.builder import build_app
from cli import run_cli


if __name__ == "__main__":
    app = build_app(force_tools=False)
    app_forced = build_app(force_tools=True)
    run_cli(app, app_forced)