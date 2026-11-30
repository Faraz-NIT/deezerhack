# Security Policy

## Reporting a vulnerability

Do not open a public issue for a suspected credential leak or security vulnerability.

- Privately report the repository, affected file or script, and reproduction steps to the repository maintainer.
- If credentials may be exposed, revoke or rotate them before sharing details.
- Include relevant timestamps and commit IDs when available.

## Secret handling

- Never commit AWS credentials, SSH private keys, API tokens, Deezer access codes, environment files, datasets, checkpoints, or submissions.
- Use environment variables or local ignored files for machine-specific configuration.
- `.env`, `.aws/`, `.ssh/`, `.ec2/`, private-key extensions, challenge datasets, model outputs, and archives are ignored by `.gitignore`.
- Run `gitleaks git --log-opts="--all" .` before publishing a repository history.

## Infrastructure

The EC2 launcher requires an explicit AWS account allowlist and creates SSH access only from the caller's public IPv4 address. Use a named AWS CLI profile and a least-privilege IAM role for local operations.
