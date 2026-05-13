# Lab 24 Blueprint

## Section 1: SLO Definition

| Metric                        | Target  | Alert Threshold   | Severity |
| ----------------------------- | ------- | ----------------- | -------- |
| Faithfulness                  | >= 0.85 | < 0.80 for 30 min | P2       |
| Answer Relevancy              | >= 0.80 | < 0.75 for 30 min | P2       |
| Context Precision             | >= 0.70 | < 0.65 for 1h     | P3       |
| Context Recall                | >= 0.75 | < 0.70 for 1h     | P3       |
| P95 Latency (with guardrails) | < 2.5s  | > 3s for 5 min    | P1       |
| Guardrail Detection Rate      | >= 90%  | < 85%             | P2       |
| False Positive Rate           | < 5%    | > 10%             | P2       |

## Section 2: Architecture Diagram

```mermaid
graph TD
A[User Input] --> B[L1: Input Guards]
B --> C{PII OK?}
C -->|Yes| D{Topic OK?}
C -->|No| Z[Refuse]
D -->|Yes| E[L2: RAG LLM]
D -->|No| Z
E --> F[L3: Llama Guard]
F -->|Safe| G[Response to User]
F -->|Unsafe| Z
G --> H[L4: Audit Log Async]
```

## Section 3: Alert Playbook

### Incident: Faithfulness drops < 0.80

- Severity: P2
- Detection: Continuous eval alert
- Likely causes:
  1. Retriever returning low quality chunks
  2. Prompt drift or regression
  3. Corpus updated without re-index
- Investigation steps:
  1. Check context precision trend
  2. Compare prompt version with last good run
  3. Validate indexing job logs
- Resolution:
  - Re-index or tune retriever
  - Roll back prompt
  - Roll back corpus snapshot

### Incident: Guardrail detection rate < 85%

- Severity: P2
- Detection: Adversarial test run alert
- Likely causes:
  1. New attack patterns not covered
  2. Topic guard threshold too high
  3. PII patterns missing
- Investigation steps:
  1. Review recent adversarial samples
  2. Audit topic similarity distribution
  3. Add missing regex patterns
- Resolution:
  - Update attack suite
  - Tune topic threshold
  - Expand regex patterns

### Incident: L3 latency P95 > 100ms

- Severity: P1
- Detection: Latency SLO alert
- Likely causes:
  1. Llama Guard API latency spike
  2. Local model on overloaded GPU
  3. Sequential execution path
- Investigation steps:
  1. Compare L3 vs L2 timings
  2. Check API status or GPU utilization
  3. Validate async execution
- Resolution:
  - Add caching or rate control
  - Scale GPU or switch to API
  - Fix parallelization

## Section 4: Cost Analysis

### Monthly Cost Estimate (assumption: 100k queries/month)

| Component                         | Unit Cost | Volume | Monthly Cost |
| --------------------------------- | --------- | ------ | ------------ |
| RAG generation (gpt-4o-mini)      | $0.001/q  | 100k   | $100         |
| RAGAS continuous eval (1% sample) | $0.01/q   | 1k     | $10          |
| LLM Judge (T2 tier)               | $0.001/q  | 10k    | $10          |
| LLM Judge (T3 tier, gpt-4)        | $0.05/q   | 1k     | $50          |
| Presidio (self-hosted)            | -         | 100k   | $0           |
| Llama Guard 3 (self-hosted GPU)   | $0.30/hr  | 720hr  | $216         |
| Total                             |           |        | $386         |

### Cost Optimization Opportunities

- Tier judge usage based on criticality
- Tune eval sample size
- Switch Llama Guard to API for low volume
