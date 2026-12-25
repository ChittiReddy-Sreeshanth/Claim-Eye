def calculate_claim_confidence(damage_conf, severity_conf, fraud_score):
    claim_conf = (damage_conf * 0.4 + severity_conf * 0.4 + (1 - fraud_score) * 0.2)
    return round(claim_conf, 2)

def generate_final_report(damage_type, severity, cost_band, fraud_score, confidence):
    return {
        "Damage Type": damage_type,
        "Severity": severity,
        "Estimated Cost Band": cost_band,
        "Fraud Probability": fraud_score,
        "Final Claim Confidence": confidence
    }
def generate_reasoning_text(damage_type, severity, fraud_score, cost_band):
    """
    Generates a short, human-readable reasoning summary for display in UI.
    """
    # Assess fraud risk level
    if fraud_score < 0.3:
        fraud_label = "Low"
        fraud_msg = "Claim appears genuine."
    elif fraud_score < 0.7:
        fraud_label = "Moderate"
        fraud_msg = "Minor inconsistencies detected — may need manual review."
    else:
        fraud_label = "High"
        fraud_msg = "Possible image tampering or mismatch detected."

    # Base message
    reasoning = f"Detected {severity.lower()} {damage_type.lower()}."
    reasoning += f" Estimated repair cost range: {cost_band}. "
    reasoning += f"Fraud risk: {fraud_label}. {fraud_msg}"

    return reasoning
