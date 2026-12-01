# Project approval preferences

- Continue authorized local work without asking for routine confirmation. Keep the sandbox and its filesystem boundaries in place. Do not enable automatic approval review; use the standard user approval reviewer when the client requires approval.
- Before any external internet access, ask the user for explicit consent describing the purpose and destination. This includes web searches, downloads, dependency installation from registries, Git fetch/pull/push, and external API or app requests. An automatic approval-review decision is not user consent for internet access. Existing explicit consent covers only the purpose and scope the user approved.
- Local loopback traffic (localhost, 127.0.0.1, and ::1), local tests, and local browser checks do not count as external internet access.
- If a command combines local work with internet access, treat it as internet access and obtain consent before running it.
- Do not disable the sandbox or expand filesystem permissions just to avoid a prompt. Client and administrator requirements still apply.
