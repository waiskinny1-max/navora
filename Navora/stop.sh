#!/usr/bin/env bash
cd "$(dirname "$0")"
PIDFILE=".server.pid"
if [ -f "$PIDFILE" ]; then
  PID=$(cat "$PIDFILE")
  kill "$PID" 2>/dev/null && echo "Server (PID $PID) stopped" || echo "No server running"
  rm -f "$PIDFILE"
else
  echo "No server running"
fi
