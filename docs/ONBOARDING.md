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
   `cd ~/Developer/foundry-integration/source && npx wrangler d1 execute foundry-decisions-staging --remote --json --command "select id,task_id,verdict,reason,merged_sha from decisions where task_id='<task-id>' order by id desc limit 1"`
   (columns are `verdict` and `merged_sha`; there is no `decision` column)
6. On MERGE, fast-forward and mirror:
   `~/.config/foundry/bin/foundry-fetch nko-speech main:refs/remotes/foundry/main && git checkout main && git merge --ff-only foundry/main && git push origin main`

7. After a confirmed MERGE (decision row says merge and gated main contains merged_sha), keep the unsquashed commits and delete the fork, which also kills its write token:
   `~/.config/foundry/bin/foundry-fetch '<fork>' '+main:refs/remotes/fork/main'` (the `+` forces the update: without it
   a second task reuses the previous fork's tip, which happened on 2026-10-22 and had to be repaired by hand), then
   check `git rev-parse --short fork/main` equals the `@<sha>` in the merge commit subject (`git log -1 --format=%s main`),
   then `git push origin refs/remotes/fork/main:refs/heads/history/<task-id>-<yyyymmdd>`
   `cd ~/Developer/foundry-integration/source && npx wrangler artifacts repos delete '<fork>' --namespace foundry-staging --force`
   Never delete the base repo `nko-speech`, or a fork whose decision is not MERGE.

Task files are read only through an explicit field allowlist (taskId, baseRepo, baseSha, allowedRoots, dispatches[].agentId, dispatches[].forkRepo). `dispatches[].token` is never printed, logged or copied.

Gate limits: text only, 8 MiB per merge. Edits outside `allowedRoots` are rejected. The gate squashes each task into one merge commit on the base.
