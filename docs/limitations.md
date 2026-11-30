# Limitations

1. WQI-derived target labels are deterministic, not independent ground truth.
2. A model may approximate the label rule instead of discovering environmental truth.
3. Exact WQI reconstruction is unavailable without source formula configuration and provenance.
4. Pollution-source outputs are qualitative rule-based hypotheses, not causal attribution.
5. Counterfactuals are model decision-boundary scenarios, not treatment predictions.
6. Recommendations support investigation and are not professional engineering plans.
7. Dataset size is limited (1,577 rows) and state metadata includes literal `NAN` markers.
8. Coverage may not represent all Indian water bodies.
9. Historical data from 2003–2014 may not represent current conditions.
10. Conformal coverage relies on exchangeability assumptions.
11. Repeated stations can create leakage under random splitting; station-aware validation is required for deployment claims.
12. Partial-sensor output is screening-level and must not replace lab tests.
13. Simulated replay is not real-time IoT monitoring.
14. OOD detection is a training-data distance heuristic, not a guarantee of reliability.
15. SHAP may be unavailable if the optional package cannot be installed; the fallback is explicitly labeled and is not SHAP.
