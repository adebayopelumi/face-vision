#!/bin/zsh
# Double-click this file (in Finder) to start Face Vision and open the app.
# It starts the server (python app.py) in this Terminal window, waits until it's ready, then opens
# the installed "Face Vision" app, or the browser if the app isn't installed yet.
# Keep the window open while you use the app. Close it, or press Ctrl+C, to stop the server.

cd "${0:A:h}" || exit 1
PORT="${FV_PORT:-8000}"
URL="http://127.0.0.1:${PORT}"

open_app() {
  open -a "Face Vision" 2>/dev/null || open "${URL}/#/live"
}

if curl -fs -o /dev/null "${URL}/health"; then
  echo "Face Vision is already running at ${URL}"
  open_app
  exit 0
fi

if [[ ! -f .venv/bin/activate ]]; then
  echo "No .venv folder here. Set the project up first (see README.md, Setup)."
  read -k1 "?Press any key to close."
  exit 1
fi
source .venv/bin/activate

python app.py &
SERVER=$!
trap 'kill ${SERVER} 2>/dev/null; wait ${SERVER} 2>/dev/null' INT TERM HUP EXIT

echo "Starting Face Vision (loading the models takes a few seconds)..."
for i in {1..90}; do
  curl -fs -o /dev/null "${URL}/health" && break
  if ! kill -0 ${SERVER} 2>/dev/null; then
    echo "The server stopped. Read the messages above."
    read -k1 "?Press any key to close."
    exit 1
  fi
  sleep 1
done

open_app
echo ""
echo "Face Vision is running at ${URL}. Keep this window open; press Ctrl+C or close it to stop."
wait ${SERVER}
