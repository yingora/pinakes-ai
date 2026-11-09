# Install Pinakes on Windows

Pinakes runs locally. You do not need to install Python, use Git, or type
technical commands.

Before starting, use Windows 10 22H2 or newer, keep roughly 12 GB free for a
fresh setup, and have internet access for the first installation. You also need
either an existing laboratory Vault folder or permission to use the bundled
fictional Demo Vault.

1. Extract the Pinakes release into a folder you can write to, such as
   `Documents\Pinakes`. Do not place it in `Program Files`.
2. Double-click `install-pinakes.bat`.
3. Wait while the private runtime and local AI models are prepared. If Windows
   already has compatible 64-bit Python 3.12, setup uses it only to create an
   isolated runtime inside Pinakes; it does not change that Python's packages or
   the global `PATH`. The window shows downloads and setup progress.
4. Choose **Existing laboratory Vault** and select that folder, or choose
   **Bundled Demo Vault**. Demo answers are fictional and are never presented as
   real laboratory knowledge.
5. Wait while Pinakes prepares the initial local knowledge index.
6. Pinakes runs one local Ask check with model downloads disabled, verifies
   offline readiness, and opens in your browser.

Ollama can take up to two minutes to expose its local API after Windows starts
it. Setup waits for an existing Ollama process instead of starting duplicate
servers. If another application is using Pinakes port 8501, setup leaves that
application untouched and explains what must be closed.

Next time, double-click `Pinakes.bat`. Pinakes checks local readiness, safely
indexes changed Vault documents, and opens the browser. It does not download
models during daily startup.

To stop the Pinakes web application, double-click `Stop-Pinakes.bat`. This does
not stop Ollama or unrelated applications because Ollama is shared user
software and process ownership is checked before shutdown.

Your Vault is read in place. Pinakes does not copy, upload, or send it to a
hosted service. Ask, retrieval, reranking, and generation work without internet
after setup completes.
