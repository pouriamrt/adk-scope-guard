# Changelog

## 0.1.1

- Candidate records are now stored one key per fact (`user:_scope_guard.pending.memory.<name>`)
  instead of in a single dictionary. A slow session can no longer erase sightings that another
  session recorded for a different fact.
- A user can have at most 256 facts waiting for promotion. Further ones are rejected, and
  `remember` says so instead of replying "held".
- The plugin and the `remember` tool decide through one shared function, so the tool's reply
  matches what the plugin does.
- Everything under `user:_scope_guard` is reserved, including the 0.1.0 key
  `user:_scope_guard_pending`.

## 0.1.0

First release.
