# Stage 6.1 verifier prompt proposal

Proposed wording for a later Stage 6.1 change only; this text is not applied to the verifier prompt in this patch:

> Add an entry to `conflicts` only when independent sources disagree about the same entity, time period, scope, and metric. Differences explained by different years, regions, definitions, or scopes belong in the claim's `note` and are not conflicts. A conflict should correspond to at least one claim with status `contradicted`.
