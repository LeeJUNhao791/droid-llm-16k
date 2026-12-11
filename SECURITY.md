# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

`droid-llm-16k` parses untrusted ZIP/APK/AAB/AAR archives, ELF64 headers, and logcat text files offline.

If you discover a security issue (for example, unbounded memory allocation, crash on crafted ELF/ZIP headers, or path traversal in `--out`), please report it privately via GitHub Security Advisories on `LeeJUNhao791/droid-llm-16k` rather than opening a public issue.

Please include:
- A minimal synthetic reproduction case or malformed header hex dump.
- The Python version and command-line flags used.
- Observed behavior vs. expected behavior.
