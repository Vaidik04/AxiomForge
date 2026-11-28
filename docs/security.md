# Security Architecture

Key controls enforced across phases:
- **No `eval` or arbitrary Python execution**: Model equations use a strict whitelisted AST expression compiler.
- **Simulation Sandbox**: Numerical workers execute in isolated containers with no network, read-only root filesystem, CPU/memory/PID/wall-time limits, max trajectory length, and solver step caps.
- **Workspace Isolation & RBAC**: Server-side ownership and role checks (`Owner`, `Admin`, `Researcher`, `Reviewer`, `Viewer`) on every endpoint; Argon2id password hashing; audit logging; no secrets in source.
- **Safety Boundary**: Model repairs require explicit human approval and are never certified for safety-critical control.
