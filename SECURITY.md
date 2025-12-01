# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 6.0.x   | :white_check_mark: |
| 5.0.x   | :white_check_mark: |
| < 5.0   | :x:                |

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please report it responsibly.

### How to Report

1. **Do NOT** open a public GitHub issue for security vulnerabilities
2. Email the maintainer directly or use GitHub's private vulnerability reporting
3. Include detailed information about the vulnerability:
   - Description of the issue
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

### Response Timeline

- **Initial Response**: Within 48 hours
- **Status Update**: Within 7 days
- **Resolution Target**: Within 30 days (depending on severity)

## Security Best Practices for Contributors

### API Keys and Secrets

- **NEVER** commit API keys, tokens, or secrets to the repository
- Use `.env` files for local development (already in `.gitignore`)
- Reference `.env.example` for required environment variables
- Rotate any keys that may have been accidentally exposed

### Required Environment Variables

```bash
LANGSMITH_PROJECT=korra
LANGSMITH_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here
GITHUB_TOKEN=your_token_here
```

### Files That Should Never Be Committed

| File Type | Pattern | Reason |
|-----------|---------|--------|
| Environment files | `.env`, `**/.env` | Contains API keys |
| Database files | `*.db`, `*.sqlite`, `*.sqlite3` | Contains user data |
| Cache files | `__pycache__/`, `*.pckl` | May contain sensitive data |
| Executables | `*.exe` | Binary files |

### Database Security

- SQLite database files (`*.db`) are excluded from version control
- Conversation history and user data remain local
- Do not hardcode database credentials

### Dependency Security

- Regularly update dependencies to patch vulnerabilities
- Use `pip audit` or similar tools to check for known vulnerabilities
- Pin dependency versions in `pyproject.toml`

## Security Features

### Data Protection

- Conversation history stored locally only
- No external data transmission beyond LLM API calls
- Session-based data isolation

### API Security

- All API communications use HTTPS
- API keys stored in environment variables
- No plaintext credential storage

## Verification Checklist

Before committing code, verify:

- [ ] No API keys or secrets in code
- [ ] `.env` file is not staged for commit
- [ ] Database files are not staged for commit
- [ ] No hardcoded credentials
- [ ] Sensitive data is properly sanitized in logs

## Contact

For security concerns, contact the project maintainer through GitHub.
