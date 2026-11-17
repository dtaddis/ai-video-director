#!/bin/sh
# AI Video Director: install what is needed, then start the app. Safe to run every time.
set -e
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo 'AI Video Director uses "uv", a small tool that fetches Python and the parts the app needs.'
  echo "It is not installed yet. Installing it from https://astral.sh/uv ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if ! command -v ollama >/dev/null 2>&1; then
  echo
  echo 'Ollama is not installed. The app will still open, but "Direct the film" needs it.'
  echo "Get it from https://ollama.com/download, then run this again."
  echo
elif ! ollama list 2>/dev/null | grep -q "qwen3-vl:8b-instruct"; then
  echo
  echo "The app uses one model to watch your clips and plan the film: about 6 GB, downloaded once."
  printf "Download it now? [Y/n] "
  read -r answer
  case "$answer" in [nN]*) ;; *) ollama pull qwen3-vl:8b-instruct ;; esac
fi

echo
echo "Getting ready. The first run downloads what the app needs; after that it starts at once."
uv sync --quiet
echo "Starting. Your browser will open; press Ctrl+C here to stop the app."
exec uv run avd app
