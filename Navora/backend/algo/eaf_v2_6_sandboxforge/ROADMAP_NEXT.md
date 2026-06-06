# Next Roadmap After v2.6

## v2.7 — ArenaForge / Evaluation Profiles

The next serious backend step is to separate evaluation profiles explicitly:

- planner arena
- proof arena
- hidden/probe arena
- adversarial arena
- regression arena
- stress arena

The current engine supports `mode`, cases, and CounterForge hooks, but the arena
model should become first-class so reports can explain *where* a candidate won or
failed.

## v2.8 — TraceForge

Add structured run traces suitable for a real backend/UI:

- event stream objects
- champion update events
- depth-complete events
- sandbox-failure events
- memory-promotion events
- countercase events

## v2.9 — API Server

Only after the event model is stable:

- FastAPI server
- run queue
- cancellation
- persisted run reports
- streaming endpoint
