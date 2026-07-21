from modal import App, Image, Volume, asgi_app
from builder import download_models

app = App("chemstudio-api")

hf_cache = Volume.from_name(
    "huggingface-cache",
    create_if_missing=True,
)

image = (
    Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .run_function(download_models)
    .add_local_dir(".", remote_path="/app", copy=True)
    .workdir("/app")
)


@app.function(
    image=image,
    cpu=2,
    memory=8192,
    timeout=600,
    scaledown_window=300,
    volumes={"/root/.cache/huggingface": hf_cache},
)
@asgi_app()
def fastapi():
    from app import app
    return app