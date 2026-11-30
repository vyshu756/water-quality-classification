def assess_trust(*, uncertainty_level, prediction_set_width, explanation_stability, input_in_distribution, config=None):
    cfg=config or {"max_set_width":2,"min_stability":.5,"allow_uncertainty":"moderate"}
    reasons=[]
    if uncertainty_level=="high": reasons.append("Prediction uncertainty is high.")
    if prediction_set_width>cfg["max_set_width"]: reasons.append("Prediction set is too broad.")
    if prediction_set_width==0: reasons.append("Conformal prediction set is empty.")
    if explanation_stability is None: reasons.append("Explanation stability has not been validated.")
    elif explanation_stability<cfg["min_stability"]: reasons.append("Explanation stability is below the configured threshold.")
    if not input_in_distribution: reasons.append("Input is outside the training distribution.")
    return {"allowed":not reasons,"reasons":reasons,"message":"AI result requires additional verification." if reasons else "Downstream decision support is available with stated limitations."}
