# Enterprise Security & Data Governance Policy

All production data at rest must be encrypted using AES-256 with keys managed in a centralized Key Management Service (KMS) and rotated every 90 days.
Data in transit across internal microservices and external APIs must use TLS 1.3 with mutual authentication (mTLS) enabled on service meshes.

Access to production databases requires role-based access control (RBAC) and short-lived credentials issued through single sign-on (SSO) with hardware MFA.
Audit logs for authentication, privilege escalation, and data export events must be retained in immutable append-only storage for 365 days.
