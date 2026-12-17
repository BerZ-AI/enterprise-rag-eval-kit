# Platform Architecture & SLA Runbook

The enterprise RAG platform operates across two active availability zones with an uptime SLA of 99.95% for the inference API.
Document ingestion runs asynchronously via an event queue, targeting a p95 indexing latency under 5 seconds per 100 KB document.

During an incident, the on-call engineer must acknowledge Sev-1 alerts within 15 minutes and publish an initial status update within 30 minutes.
Automated circuit breakers shed non-critical batch evaluation traffic if p99 query latency exceeds 1200 milliseconds for 3 consecutive minutes.
