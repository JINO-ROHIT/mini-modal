# minimodal

run python functions on a remote AMD GPU from your laptop. minimodal sends your project over SSH, runs the function in a fresh docker container, and removes the container when the call finishes.

## Setup

currently im using the amd developer program, so i need to set these values in the .env file.

```dotenv
MINIMODAL_HOST=user@host
MINIMODAL_IMAGE=rocm/pytorch:YOUR_IMAGE_TAG
MINIMODAL_DEVICE=/dev/dri/renderD128
```
## Run the example

From the repo root, check the GPU and run the included matrix multiplication.

```sh
uv run minimodal check
uv run minimodal run examples/matmul.py::matmul
```

The CLI calls `matmul()` with its default arguments and prints the GPU name and result. The example requests an MI300X.