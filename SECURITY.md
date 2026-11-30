# Security Policy

## Reporting a vulnerability

Privately report suspected leaks or vulnerabilities to the repository maintainer. Include the affected file or commit and relevant timestamps. Revoke or rotate exposed credentials before sharing details.

## Secret handling

Keep credentials, datasets, generated predictions, model checkpoints, and local environment files outside the checkout. Use environment variables or ignored local files for machine-specific settings.

Run `gitleaks git --log-opts="--all" .` before publishing repository history.
