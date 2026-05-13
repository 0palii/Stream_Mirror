# Contributing to StreamMirror

Thank you for your interest. This project started as a solo undergraduate thesis prototype, so the codebase is intentionally compact — a single-file architecture with hardcoded paths. Contributions are welcome, especially those that make it easier for others to run and build on.

---

## What kind of contributions are useful

**High priority (known limitations):**
- Replace hardcoded `H:/streamproject2/...` paths with a config file or CLI arguments
- Linux / macOS compatibility fixes (camera backend, pyrender platform)
- ControlNet integration for the VRM face mask (currently pixel-blend only)
- Person segmentation to isolate background stylization
- Performance improvements: SDXL / SD 1.5 Turbo support, dynamic batch sizing

**Also welcome:**
- Bug reports with reproduction steps
- Documentation improvements or translations
- Additional gesture types (two-hand, multi-finger)
- Alternative display modes or UI layouts

**Out of scope for this repo:**
- Model weights — please distribute those through CivitAI / HuggingFace
- ComfyUI re-integration (deliberately removed for performance reasons)

---

## Before you start

1. **Open an issue first** for anything non-trivial — describe what you want to change and why. This avoids duplicate work and makes sure the change fits the project direction.
2. For simple bug fixes, a PR without a prior issue is fine.

---

## Development setup

```bash
git clone https://github.com/your-username/streamproject2.git
cd streamproject2

conda create -n streamproject python=3.10 -y
conda activate streamproject

pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

Then follow the **Download model files** section in [README.md](README.md) to place the required weights.

---

## Making a pull request

1. Fork the repo and create a branch from `main`:
   ```bash
   git checkout -b fix/your-description
   ```
2. Keep changes focused — one problem per PR.
3. If you add a new dependency, add it to `requirements.txt` with a pinned version.
4. Update `README.md` if your change affects setup steps or usage.
5. Open the PR and describe:
   - What the problem was
   - What you changed and why
   - How you tested it (GPU model, OS, Python version)

---

## Code style

- This is a prototype codebase — no strict formatter is enforced.
- Match the surrounding style (4-space indent, type hints where they already exist).
- Comments are welcome, especially around non-obvious logic.
- Do not add unrelated cleanups to a focused bug-fix PR.

---

## Reporting bugs

Open a GitHub issue and include:
- OS and GPU (e.g. Windows 11, RTX 3080)
- Python and CUDA version
- The full terminal output / traceback
- Steps to reproduce

---

## License

By contributing, you agree that your code will be licensed under the [MIT License](LICENSE).
