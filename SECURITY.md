# Security

This project has not undergone a third-party audit or a legal assessment of whether NIS 2 applies. We used the ten risk-management areas in Article 21(2) of Directive (EU) 2022/2555 as a practical checklist. The table below records what is implemented, what proves it, and where an area does not apply.

## Checklist against NIS 2 Article 21(2)

| Area | NIS 2 Art. 21(2) topic | What this project does (or why it does not apply) | Proof |
|---|---|---|---|
| (a) | Risk analysis and system security policies | Focuses on the main threats for a local legal Q&A app: fabricated quotes, prompt injection inside documents, unintended paid API calls, and private questions leaking into logs. | [SECURITY.md](SECURITY.md), [test_security.py](tests/test_security.py) |
| (b) | Incident handling | No hosted service runs in this phase, so there is no operational incident response team. Security defects in this repository follow the reporting process below. | Reporting section below |
| (c) | Business continuity (backups, disaster recovery, crisis management) | Does not apply, because this phase runs locally with no user accounts or stored user data. All passages and the local database can be rebuilt from git and the official source URLs. | [pack.toml](packs/eu-recht/pack.toml), [compose.yml](compose.yml) |
| (d) | Supply chain security | Python packages are locked with SHA-256 hashes in [uv.lock](uv.lock), exported as a CycloneDX 1.5 SBOM (`uv run python -m belegt.sbom`), checked for known CVEs with pinned `pip-audit`, and kept current via Dependabot. GitHub Actions are pinned to 40-character commit SHAs. | [uv.lock](uv.lock), [sbom.py](src/belegt/sbom.py), [check.yml](.github/workflows/check.yml), [dependabot.yml](.github/dependabot.yml), [test_security.py](tests/test_security.py) |
| (e) | Security in development and maintenance, vulnerability handling | Linting (`ruff`), automated tests (`pytest`), dependency vulnerability scanning (`pip-audit`), and responsible vulnerability disclosure. | [check.yml](.github/workflows/check.yml), [test_security.py](tests/test_security.py) |
| (f) | Assessing effectiveness of security measures | Automated tests verify five document prompt-injection cases, whole-word/whole-number quote checks, unproven-number rejection, no-question logging, loopback binding, SBOM completeness, and CI action pinning. | [test_security.py](tests/test_security.py), [test_quotes.py](tests/test_quotes.py), [test_answer.py](tests/test_answer.py) |
| (g) | Cyber hygiene and training | Does not apply, because this is a personal open-source project without employees to train. | N/A |
| (h) | Cryptography and encryption | Local database encryption does not apply in this phase because only public law texts are stored on `127.0.0.1` (out of scope). API keys for optional remote endpoints are read only from environment variables named in [models.toml](models.toml) and are never committed. | [models.py](src/belegt/models.py), [models.toml](models.toml), [test_models.py](tests/test_models.py) |
| (i) | HR security, access control, asset management | HR security does not apply (no staff or user accounts). For access control and assets: documents can be limited to groups, and the search leaves out what a person may not read (the person is named in a request header, without sign-in); Postgres and the API default to `127.0.0.1`, CI runs with `contents: read` and `persist-credentials: false`, paid models are blocked unless `BELEGT_ALLOW_PAID=1`, and user questions are never written to logs. | [compose.yml](compose.yml), [check.yml](.github/workflows/check.yml), [.env.example](.env.example), [test_security.py](tests/test_security.py), [test_access.py](tests/test_access.py) |
| (j) | Multi-factor authentication and secured communications | Does not apply, because this repository has no user sign-in, accounts, or internal communication channels (out of scope). | N/A |

## Known limits

- **Prompt injection inside retrieved passages:** Wrapping passages as JSON stops structural prompt breakout, and code checks that every quote exists verbatim and every number in the answer comes from a quote, the question, or the source label. A small local model can still draw a wrong conclusion (for example flipping yes/no) from a real quote or follow a non-numeric instruction embedded inside a retrieved passage.
- **No authentication or multi-tenant isolation:** The API is meant to run on `127.0.0.1` for local use. Do not bind it to `0.0.0.0` on an untrusted network without placing authentication, TLS, and rate limiting in front of it. Group rights on documents trust the `X-Belegt-User` header as sent, and the database holds every document, whoever may read it.

## Commands

- Generate a CycloneDX 1.5 SBOM from `uv.lock`:
  ```
  uv run python -m belegt.sbom --output sbom.cdx.json
  ```
- Scan locked packages for known vulnerabilities:
  ```
  uv export --frozen --no-emit-project --output-file /tmp/requirements.txt
  uvx pip-audit==2.10.1 --no-deps --disable-pip -r /tmp/requirements.txt
  ```

## Reporting a vulnerability

Use **Security → Advisories → Report a vulnerability** to send a private report. Include steps to reproduce the problem and remove personal data, credentials and private documents.

If the button is missing, open an issue asking for a private reporting channel. Keep all details of the suspected defect out of public issues and pull requests.
