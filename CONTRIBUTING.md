# Contributing to `droid-llm-16k`

Thank you for your interest in contributing to `droid-llm-16k`!

## Guiding Principles

- **Zero third-party runtime dependencies**: Keep runtime code strictly within Python 3.11+ standard library.
- **Deterministic 3-state CLI contract**: Preserve exit codes `0` (`pass`), `1` (`fail`), and `2` (`unable`).
- **Offline & safe**: Never require network access, live `adb` connections, or destructive overwrites (`--out` must remain create-only).

## Local Setup & Testing

```bash
python -B -m unittest discover -s tests -v
```

## Pull Request Checklist

1. Add or update unit tests under `tests/` using synthetic fixtures (avoid committing large binary APKs or model weights).
2. Ensure all tests pass on Python 3.11+.
3. Update `README.md`, `README.zh-CN.md`, and `CHANGELOG.md` when user-facing CLI flags or JSON schema fields change.
