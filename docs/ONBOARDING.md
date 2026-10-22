---
status: current
describes: [docs/ONBOARDING.md]
verified_commit: seed
owner_lane: nko-speech-ondevice-rebuild
---

# Landing a change through the Foundry gate

This file was the repo's first gated change (task `nko-speech-onboarding`).

1. Commit on a branch. Text only. Run `git commit --amend --no-edit --date=now` just before pushing: the gate rejects a HEAD authored more than 300 s earlier (`snapshot_too_stale`).
2. Open a task. Save the response to a 0600 file, because it holds the fork's write token. Never print it.
   ```
   umask 077
   curl -s -X POST https://foundry-orchestrator-staging.motionmix-participation.workers.dev/tasks \
     -H "authorization: Bearer $(cat ~/.config/foundry/staging-task-token)" -H 'content-type: application/json' \
     -d '{"baseRepo":"nko-speech","taskId":"<task-id>","agents":["claude-<session8>"],"allowedRoots":["<path or dir>", "..."]}' \
     > ~/.config/foundry/task-<task-id>.json
   ```
   The fork is `<task-id>--claude-<session8>`.
3. Subscribe the fork to the gate (from `~/Developer/foundry-integration/source`):
   `bash tools/subscribe-repo.sh staging '<task-id>--claude-<session8>'`
4. Push the branch to the fork's main: `~/.config/foundry/bin/foundry-push '<task-id>--claude-<session8>' <branch>:main`
5. Read the verdict:
   `cd ~/Developer/foundry-integration/source && npx wrangler d1 execute foundry-decisions-staging --remote --command "select id,task_id,decision,reason from decisions order by id desc limit 3"`
6. On MERGE, fast-forward and mirror:
   `~/.config/foundry/bin/foundry-fetch nko-speech main:refs/remotes/foundry/main && git checkout main && git merge --ff-only foundry/main && git push origin main`

Gate limits: text only, 8 MiB per merge. Edits outside `allowedRoots` are rejected. The gate squashes each task into one merge commit on the base.
