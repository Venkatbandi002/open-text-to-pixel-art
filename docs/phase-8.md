# Phase 8 — PixelForge

The studio runs a single-user HTTP server bound to 127.0.0.1. It uses local files only and accepts one generation at a time. Use the README environment setup and download MiniLM with `python -m pixelart.text` in that environment. Checkpoints are local training results and are not committed to Git.

| Menu choice | Required checkpoint | Suggested prompt |
| --- | --- | --- |
| Inventory sprites 64×64 | [Phase 5](phase-5.md) under runs/phase5/latest.pt | a purple potion |
| Solid icons 64×64 | [Phase 6](phase-6.md) under runs/phase6/latest.pt | a yellow heart |
| Solid icons 128×128 | [Phase 9](phase-9.md) under runs/phase9/latest.pt | a blue star |

From the project root in PowerShell, optionally generate eight inventory examples once, then start the server.

```powershell
.\.phase0\Scripts\python.exe -m pixelart.studio --examples
.\.phase0\Scripts\python.exe -m pixelart.studio
```

Open [the studio](http://127.0.0.1:7861/). Stop the server with Ctrl+C. If the port is busy, specify another one with `--port`. Reload the page after upgrading the server.

1. Choose a model and describe one object in one color. The Guide lists example labels. Seeds reproduce starting noise. Guidance zero ignores the prompt.
2. Choose 1, 4, 9 or 16 variations. Sampling uses 50 DDIM steps. Model loading can take longer on the first request. The encoder and selected networks remain cached until shutdown.
3. Select a thumbnail to zoom and download that PNG at native size. Zoom never affects the download. With either 64×64 model, **2× PNG** offers a pixel-exact 128×128 export. Solid cleanup can make different variations identical.
4. Open History to restore a batch and its settings. Files remain under `runs/studio/<id>/` across restarts and have no automatic expiry. This is a shared history for anyone using the local server on this computer.

Timing covers sampling through conversion to pixels. GPU memory shows peak PyTorch allocated memory, including cached model weights. It excludes allocations outside PyTorch. GPU statistics are omitted on CPU.
