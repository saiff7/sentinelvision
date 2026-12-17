# Contributing

Thanks for helping. Please read [AGENTS.md](AGENTS.md) (rules that apply to humans and AI agents
alike) and [docs/development.md](docs/development.md).

1. `scripts/setup.sh --fixture`
2. Make a focused change with tests.
3. `scripts/test.sh` must pass (add `--docker` if you touched deployment files).
4. Update `BUILD_STATUS.md` / `ENGINEERING_DECISIONS.md` when behaviour or a decision changes.
5. Open a pull request describing what you changed, how you tested it, and any limitations.

Requirements for every contribution:

- No secrets, footage, datasets, or model weights in Git.
- New dependencies: verify the package on its official source, licence, Python/Node support and
  Apple Silicon support; pin the exact version; record it in `THIRD_PARTY_AUDIT.md` and regenerate
  `THIRD_PARTY_LICENSES.md`.
- No claims of detection accuracy without an evaluation report produced by `model/evaluation/evaluate.py`
  on authorized, representative data.
- Out of scope by policy: facial recognition, identity/demographic inference, person tracking,
  intent or action recognition, automatic accusations, emergency-service dispatch.

By contributing you agree your contribution is licensed under Apache-2.0.
