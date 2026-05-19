from invoke import task


@task(help={"host": "Bind host.", "port": "Bind port.", "reload": "Enable auto-reload."})
def server(ctx, host="0.0.0.0", port=8000, reload=True):
    """Start the FastAPI development server."""
    reload_flag = " --reload" if reload else ""
    ctx.run(f"uvicorn app.main:app --host {host} --port {port}{reload_flag}", pty=True)


@task
def test(ctx):
    """Run the test suite."""
    ctx.run("pytest -q", pty=True)
