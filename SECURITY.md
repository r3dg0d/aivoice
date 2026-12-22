# Security policy

Report vulnerabilities privately through GitHub's "Report a vulnerability"
(Security tab) on this repository. Please do not open public issues for
security problems.

The latest release is supported. aivoice opens no network port, contacts Hugging Face or GitHub
only for searches and downloads you start, and sends no telemetry.
API keys must never be committed; configuration holding secrets is read
from files with mode 0600 under `$XDG_CONFIG_HOME/aivoice/`.
