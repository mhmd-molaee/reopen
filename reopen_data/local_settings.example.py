"""Template for local credentials.

Copy this file to reopen_data/local_settings.py (gitignored) and fill in the
tokens, or set the GITHUB_TOKEN / JIRA_TOKEN environment variables instead.
"""

# GitHub personal access token; no scopes are needed for public repos.
# Without one, GitHub allows only 60 REST requests per hour, and GraphQL
# (the `submission` command) does not work.
GITHUB_TOKEN = ""

# Optional Apache Jira Personal Access Token (Jira profile -> Personal Access
# Tokens on issues.apache.org). Anonymous access works too.
JIRA_TOKEN = ""
