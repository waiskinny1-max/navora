#!/usr/bin/env bash
cd "$(dirname "$0")"
PIDFILE=".server.pid"

if [ -f "$PIDFILE" ]; then
  OLD_PID=$(cat "$PIDFILE")
  if kill -0 "$OLD_PID" 2>/dev/null; then
    echo "Server already running (PID $OLD_PID)"
    echo "Opening browser..."
    xdg-open "http://localhost:5000/pages/login.html" 2>/dev/null || open "http://localhost:5000/pages/login.html" 2>/dev/null
    exit 0
  fi
  rm -f "$PIDFILE"
fi

echo "Starting Navora server..."
cd backend
setsid node server.js > /tmp/navora-server.log 2>&1 < /dev/null &
PID=$!
echo $PID > ../.server.pid
echo "Server started (PID $PID)"

# Wait for server to be ready
for i in $(seq 1 10); do
  if curl -fsS "http://localhost:5000/pages/login.html" >/dev/null 2>&1; then
    echo "Ready!"
    break
  fi
  sleep 0.5
done

xdg-open "http://localhost:5000/pages/login.html" 2>/dev/null || open "http://localhost:5000/pages/login.html" 2>/dev/null
