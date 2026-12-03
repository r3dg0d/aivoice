# Security policy

Report vulnerabilities privately through GitHub's "Report a vulnerability"
(Security tab) on this repository. Please do not open public issues for
security problems.

aivoice is in early development; there are no supported releases yet.
API keys must never be committed; configuration holding secrets is read
from files with mode 0600 under `$XDG_CONFIG_HOME/aivoice/`.
