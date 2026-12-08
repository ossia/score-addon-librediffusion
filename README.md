# score-addon-librediffusion

Real-time diffusion for [ossia score](https://ossia.io) (and, through [Avendish](https://github.com/celtera/avendish),
Max/MSP, TouchDesigner, GStreamer, Godot, Python): SD1.5 / SD-turbo / SDXL / StreamV2V / FLUX.2-klein /
img2img-turbo, running on TensorRT through [librediffusion](https://github.com/jcelerier/librediffusion).

The object loads the librediffusion shared library at runtime through its C API, so it builds without CUDA
or TensorRT; it simply does nothing when the library is absent.

## The node

Every workflow goes through one frame pipeline: the inputs of a tick become a job (input frame, control map
or style image, embedding, interpolation factor), the job is rendered by the family's pipeline (SD /
klein / img2img-turbo), then optionally RIFE-interpolated. Two ways to run it:

* **Async off**: the frame is rendered on the render thread, one per tick.
* **Async on**: a worker thread owns the pipeline and renders jobs as they arrive; the render thread
  presents steady-clock-paced frames (and the RIFE sub-frames) so a slow model never stalls the host.
  `Async pacing` trades latency for continuity.

Both modes work for every workflow, including ControlNet, IP-Adapter and img2img-turbo.

Notable controls:

* `Interpolation exp` — RIFE frame interpolation (2^exp displayed frames per rendered frame). Needs
  `rife_ifnet_fp16.plan` in the engine folder or in its parent (one engine per GPU can serve many bundles);
  `train-lora.py --rife` builds it.
* `Manual mode` / `Trigger` — render only when `Trigger` fires, hold the last frame otherwise.
* `GPU` — CUDA device index. Every engine of the node is (re)loaded on that device.
* `Python cache`, `Build folder`, `Build options`, `Build` — the engine builder, below.

## Building engines from the node

The plugin embeds the exporter: a pinned [uv](https://github.com/astral-sh/uv) release plus
librediffusion's `train-lora.py` and its Python package. Pressing `Build` extracts them under
`Python cache` (default `C:\lrd` on Windows — keep it short, long venv paths break some wheels —
and `~/.cache/librediffusion` on Linux), then runs

    uv run --project <exporter> python train-lora.py <Build options> --output <Build folder>

with uv's cache, the managed Python 3.12 and the project venv all under `Python cache`, on the GPU
selected by `GPU`. The first build downloads the locked Python environment (torch, TensorRT, ... several
GB). Output goes to `<Build folder>/build.log`; the `Build status` outlet mirrors the state. When
`Build folder` is empty the bundle is built straight into the `Engines` folder, so it loads as soon as
it is complete.

`Build options` takes every `train-lora.py` argument except `--output`; see librediffusion's README for the
recipes (`--type sd15|sdxl|klein|img2img-turbo`, `--model`, `-l LORA`, `--controlnet`, `--ipadapter`,
`--rife`, ...).

The builder runs in its own process and belongs to the host process, not to the node: a build survives
the transport being stopped and restarted, and dies with the host.

## 360° panorama outpainting (FLUX.2 Klein base 9B)

The [Nomadoor adapter](https://huggingface.co/nomadoor/flux-2-klein-9B-360-erp-outpaint-lora)
is a **reference-image edit**, not masked inpainting. It was trained for
[Klein **base** 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B);
the author advises against the distilled checkpoint. Accept the base model's non-commercial
license and give the exporter Hugging Face access (e.g. `HF_TOKEN` in the host environment).

1. Generate the preset with `python presets/gen_presets.py --only '9B 360 ERP' --out <existing-preset-dir>`.
   Apply **FLUX2 Klein 9B 360 ERP outpaint**, choose a **new, empty Engines folder**, leave
   **Build folder** empty and press **Build**. Alternatively, from `3rdparty/librediffusion`:

   ```sh
   uv run python train-lora.py --type klein --model black-forest-labs/FLUX.2-klein-base-9B \
     --lora "nomadoor/flux-2-klein-9B-360-erp-outpaint-lora:0.9|flux-2-klein-9B-360-erp-outpaint-lora_V1.safetensors" \
     --opt-width 2048 --opt-height 1024 --klein-quality quality --output /path/to/erp-bundle
   ```

2. Feed **In** a 2048×1024 equirectangular canvas. Project the source views at their intended
   yaw, pitch and field of view, leaving uncovered pixels green (`#00ff00`).
   [Panorama Stickers](https://github.com/nomadoor/ComfyUI-Panorama-Stickers) prepares this input.
   Leave **Control / Style** disconnected: the green pixels are part of the reference, not a mask.
3. For manual configuration, select **FLUX2_KLEIN_IMG2IMG**, the built bundle, **Quality**,
   resolution **2048×1024**, **Timesteps** `20`, **Guidance type** `Full`, **Guidance** `5`.
   Start **Prompt +** with the following text, then append your scene description:

   > Fill the green spaces according to the image. Outpaint as a seamless 360 equirectangular panorama (2:1). Keep the horizon level. Match left and right edges.

   The [author's workflow](https://huggingface.co/nomadoor/flux-2-klein-9B-360-erp-outpaint-lora/blob/main/workflow/flux-2-klein-9B-360-erp-outpaint.json)
   uses `text, worst quality, blurry, ugly` for **Prompt −**. The node uses its native FlowMatch
   Euler schedule; Full guidance runs the transformer twice per step on the same reference.

Use the updated **librediffusion shared library** as well as the updated addon. The 0.9 adapter
strength is baked into the transformer; changing it requires a rebuild, not the live LoRA knob.
The BF16 transformer and Qwen encoder are resident together: their weights alone exceed 24 GB,
before TensorRT execution contexts and the 2K reference activations. This is not a two-step
real-time preset.

## Building the addon

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build

Requirements: a C++23 compiler, Boost >= 1.90 (`-DBOOST_ROOT=...`), network access for the first configure
(Avendish and uv are fetched). `-DLRD_EMBED_EXPORTER=OFF` builds without the embedded exporter.
Inside a score checkout the addon is picked up automatically from `src/addons`.

`presets/gen_presets.py` regenerates the score presets; port ids follow the order of `inputs_t`.
