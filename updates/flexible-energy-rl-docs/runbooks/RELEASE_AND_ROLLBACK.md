# Release and Rollback Runbook

## 1. Release candidate checklist

- [ ] Candidate model artifact is immutable and identifiable.
- [ ] Model manifest validates.
- [ ] Git SHA, DVC revision, config, seeds and dependencies recorded.
- [ ] Evaluation and compatibility reports attached.
- [ ] Model card and supported asset declaration complete.
- [ ] Safety and fallback tests pass.
- [ ] API integration tests pass.
- [ ] Container build and smoke test pass.
- [ ] Prometheus metrics and Grafana dashboards verified.
- [ ] Rollback artifact/image available.
- [ ] Human reviewer approval recorded.

## 2. Promotion

1. Build release image from reviewed commit.
2. Pin image and model artifact versions.
3. Deploy to sandbox/staging.
4. Run readiness, smoke and replay checks.
5. Run shadow evaluation if applicable.
6. Review metrics and logs.
7. Record approval and release annotation.
8. Promote only to the approved simulation/sandbox target.

## 3. Rollback

1. Stop promotion or route requests away from candidate.
2. Restore last known-good image and model artifact.
3. Verify readiness and smoke behavior.
4. Confirm fallback and metrics.
5. Preserve candidate artifacts and incident evidence.
6. Open incident/root-cause record.
7. Require new review before retry.

## 4. Do not

- delete failed artifacts;
- overwrite a model artifact in place;
- promote on drift alert alone;
- bypass safety checks to restore service;
- connect to live equipment as an improvised rollback test.
