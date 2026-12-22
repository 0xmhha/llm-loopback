# Security Policy

## Supported versions

llm-loopback is in early development. Until the first release, only the latest commit on
`main` receives security fixes.

## Reporting a vulnerability

Please do not open a public issue. Report privately through GitHub instead: open the
repository's **Security** tab and choose **Report a vulnerability**. Include the steps to
reproduce and the impact you expect.

## Scope

Reports in these areas are especially welcome:

- the local endpoint accepting connections from outside the loopback interface;
- requests or responses reaching anything other than the agent CLI the user configured;
- API keys or other secrets appearing in logs, runtime files or tool output;
- MCP tool results that let notebook content run commands through the agent session.

Notebook code itself is out of scope. llm-loopback runs notebooks with the user's
permissions by design, so run only notebooks you trust.
