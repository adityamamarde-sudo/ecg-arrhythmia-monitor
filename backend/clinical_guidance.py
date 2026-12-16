"""Condition-specific educational guidance and medically reviewed urgency rules.

Never prescribes medicines, doses, or individualized treatment.
Urgency levels are derived strictly from medically reviewed class/rate rules,
NOT from model confidence alone.
"""

from typing import Any, Dict, List, Optional

EMERGENCY_DISCLAIMER = (
    "Chest pain, severe breathlessness, fainting, dizziness, or collapse require "
    "immediate emergency medical attention regardless of the prototype output."
)

URGENCY_DEFINITIONS: Dict[str, Dict[str, str]] = {
    "routine_followup": {
        "level": "routine_followup",
        "label": "Routine Follow-Up",
        "summary": "Non-urgent pattern requiring appropriate routine review; does not rule out all cardiac conditions.",
    },
    "prompt_assessment": {
        "level": "prompt_assessment",
        "label": "Prompt Medical Assessment",
        "summary": "Potentially significant rhythm finding requiring timely clinical evaluation with a 12-lead ECG.",
    },
    "emergency_warning": {
        "level": "emergency_warning",
        "label": "Emergency Warning",
        "summary": "Potentially life-threatening pattern or extreme rate requiring immediate emergency medical care.",
    },
    "reacquire": {
        "level": "routine_followup",
        "label": "Reacquire Signal / Review",
        "summary": "Signal quality is unreliable or pattern is uncertain; check electrodes and obtain clinical review if symptomatic.",
    },
}

SOURCES_AHA_AF = {"title": "AHA — Atrial Fibrillation", "url": "https://www.heart.org/en/health-topics/atrial-fibrillation"}
SOURCES_AHA_ARRHYTHMIA = {"title": "AHA — About Arrhythmia", "url": "https://www.heart.org/en/health-topics/arrhythmia"}
SOURCES_NHS_ARRHYTHMIA = {"title": "NHS — Arrhythmia Overview", "url": "https://www.nhs.uk/conditions/arrhythmia/"}
SOURCES_AHA_ECG = {"title": "AHA — Electrocardiogram (ECG)", "url": "https://www.heart.org/en/health-topics/heart-attack/diagnosing-a-heart-attack/electrocardiogram-ecg-or-ekg"}
SOURCES_NHS_HEART_BLOCK = {"title": "NHS — Heart Block & Slow Rhythms", "url": "https://www.nhs.uk/conditions/heart-block/"}

CONDITION_GUIDANCE: Dict[str, Dict[str, Any]] = {
    "normal_rhythm": {
        "title": "Pattern consistent with normal sinus rhythm",
        "what_it_is": "Heartbeats originate regularly from the sinoatrial (SA) node within a typical resting rhythm pattern.",
        "electrical_mechanism": "Regular SA-node depolarization followed by AV-node conduction and ventricular depolarization.",
        "common_ecg_characteristics": "Consistent RR intervals, upright/consistent QRS complexes, and visible P waves before QRS when lead SNR is adequate.",
        "possible_symptoms": "Usually none at rest; a normal single-lead tracing does NOT rule out intermittent arrhythmias or structural heart disease.",
        "possible_causes": "Normal resting cardiac conduction.",
        "clinical_evaluation": "If symptoms (palpitations, chest pain, syncope) are present, a clinician performs a standard 12-lead ECG and clinical history.",
        "treatment_approaches": "No arrhythmia treatment is indicated by a normal screening tracing alone; follow standard preventive care.",
        "default_urgency": "routine_followup",
        "sources": [SOURCES_AHA_ECG, SOURCES_AHA_ARRHYTHMIA],
    },
    "atrial_fibrillation": {
        "title": "Possible Atrial Fibrillation (AF)",
        "what_it_is": "A supraventricular tachyarrhythmia characterized by uncoordinated atrial electrical activation.",
        "electrical_mechanism": "Multiple rapid, disorganized electrical wavelets in the atria replace coordinated SA-node contraction, causing irregular AV-node conduction.",
        "common_ecg_characteristics": "Irregularly irregular RR intervals and absence of distinct, consistent P waves (often replaced by fine baseline fibrillatory activity).",
        "possible_symptoms": "Palpitations, fatigue, shortness of breath, dizziness, reduced exercise tolerance, or sometimes no symptoms at all.",
        "possible_causes": "Hypertension, valvular or coronary heart disease, thyroid imbalance, sleep apnea, alcohol, or age-related atrial remodeling.",
        "clinical_evaluation": "Clinical confirmation with a 12-lead ECG or ambulatory Holter/patch monitor, thyroid/electrolyte labs, echocardiogram, and stroke-risk assessment.",
        "treatment_approaches": "A clinician may consider rate control, rhythm control (cardioversion/ablation/antiarrhythmics), and stroke-prevention anticoagulation based on clinical risk scores.",
        "default_urgency": "prompt_assessment",
        "sources": [SOURCES_AHA_AF, SOURCES_NHS_ARRHYTHMIA],
    },
    "pvc": {
        "title": "Possible PVC – Premature Ventricular Contraction",
        "what_it_is": "An early extra heartbeat originating in the lower chambers (ventricles) before the next expected sinus beat.",
        "electrical_mechanism": "Ectopic ventricular focus fires prematurely, bypassing normal His-Purkinje activation and producing a slower cell-to-cell depolarization.",
        "common_ecg_characteristics": "Premature QRS complex with altered, typically wider morphology compared with baseline sinus beats, often followed by a compensatory pause.",
        "possible_symptoms": "Skipped beat or fluttering sensation in the chest, thumping pulse, or asymptomatic incidental finding.",
        "possible_causes": "Stress, caffeine, stimulants, sleep deprivation, electrolyte shifts, or underlying myocardial/ischemic heart conditions.",
        "clinical_evaluation": "Clinical review if frequent, symptomatic, or concerning; 12-lead ECG, 24–48 hr Holter burden assessment, electrolytes, and echocardiogram if indicated.",
        "treatment_approaches": "Clinician assesses underlying triggers and PVC burden; management ranges from reassurance/trigger reduction to medication or catheter ablation when frequent or symptomatic.",
        "default_urgency": "prompt_assessment",
        "sources": [SOURCES_AHA_ARRHYTHMIA, SOURCES_NHS_ARRHYTHMIA],
    },
    "sv_ectopic": {
        "title": "Possible PAC / Supraventricular Ectopic Beats",
        "what_it_is": "Early extra heartbeats originating above the ventricles (in the atria or AV junction).",
        "electrical_mechanism": "An ectopic atrial/junctional focus depolarizes early and conducts down the normal ventricular pathway.",
        "common_ecg_characteristics": "Premature beat with shortened RR interval, typically narrow QRS similar to baseline sinus beats, and altered P-wave timing/shape if P is visible.",
        "possible_symptoms": "Mild fluttering, skipped beat feeling, or often asymptomatic.",
        "possible_causes": "Fatigue, caffeine, stress, dehydration, alcohol, respiratory illness, or atrial stretch.",
        "clinical_evaluation": "Clinical review if frequent, symptomatic, or persistent; 12-lead ECG and ambulatory monitoring to distinguish isolated PACs from sustained SVT.",
        "treatment_approaches": "Clinician evaluates reversible triggers and overall burden; lifestyle modification or targeted rate/rhythm therapy if symptomatic.",
        "default_urgency": "routine_followup",
        "sources": [SOURCES_AHA_ARRHYTHMIA, SOURCES_NHS_ARRHYTHMIA],
    },
    "atrial_flutter": {
        "title": "Possible Atrial Flutter",
        "what_it_is": "An organized macro-reentrant atrial rhythm producing rapid, repetitive atrial activation.",
        "electrical_mechanism": "A stable electrical reentry circuit in the right or left atrium fires rapidly (~240–340 bpm), conducting to the ventricles in fixed or variable ratios (e.g., 2:1, 4:1).",
        "common_ecg_characteristics": "Repetitive sawtooth atrial flutter waves and regular or regularly irregular ventricular intervals (visibility can be limited in a single lead).",
        "possible_symptoms": "Rapid heartbeat, palpitations, fatigue, lightheadedness, or shortness of breath.",
        "possible_causes": "Hypertension, prior cardiac surgery, heart failure, lung disease, or atrial enlargement.",
        "clinical_evaluation": "12-lead ECG confirmation, echocardiography, and stroke-risk assessment similar to atrial fibrillation.",
        "treatment_approaches": "Clinician-guided rate/rhythm management, anticoagulation assessment, and potentially catheter ablation (often highly effective for typical flutter).",
        "default_urgency": "prompt_assessment",
        "sources": [SOURCES_AHA_AF, SOURCES_AHA_ARRHYTHMIA],
    },
    "ventricular_tachycardia": {
        "title": "Possible Ventricular Tachycardia (VT)",
        "what_it_is": "A rapid rhythm originating in the ventricles (typically >= 3 consecutive ventricular beats at > 100 bpm).",
        "electrical_mechanism": "Ventricular reentry or triggered automaticity drives rapid, inefficient ventricular contractions.",
        "common_ecg_characteristics": "Rapid series of wide, abnormal QRS complexes with altered morphology compared to sinus rhythm.",
        "possible_symptoms": "Palpitations, chest discomfort, lightheadedness, breathlessness, fainting, or hemodynamic collapse.",
        "possible_causes": "Prior myocardial scar, cardiomyopathy, ischemia, severe electrolyte abnormalities, or inherited channelopathies.",
        "clinical_evaluation": "Urgent medical evaluation and 12-lead ECG; sustained or symptomatic VT requires immediate emergency assessment.",
        "treatment_approaches": "Management depends on rhythm type and clinical stability and may include emergency stabilization, antiarrhythmic therapy, ablation, or ICD evaluation by a cardiologist.",
        "default_urgency": "emergency_warning",
        "sources": [SOURCES_AHA_ARRHYTHMIA, SOURCES_NHS_ARRHYTHMIA],
    },
    "ventricular_fibrillation": {
        "title": "Possible Ventricular Fibrillation (VF)",
        "what_it_is": "A life-threatening, chaotic ventricular electrical rhythm with loss of coordinated cardiac pumping.",
        "electrical_mechanism": "Disorganized, fragmented electrical wavefronts across the ventricles prevent effective mechanical contraction.",
        "common_ecg_characteristics": "Disorganized, irregular undulating waveform without identifiable QRS complexes. Single-lead screening detection is limited and must NEVER delay emergency response.",
        "possible_symptoms": "Sudden collapse, unresponsiveness, and cardiac arrest.",
        "possible_causes": "Acute myocardial ischemia, severe structural heart disease, electrolyte derangements, or electrical injury.",
        "clinical_evaluation": "Medical emergency requiring immediate emergency medical services (EMS), CPR, and defibrillation/resuscitation.",
        "treatment_approaches": "Immediate emergency resuscitation and defibrillation. Ordinary pacing is NOT a substitute for defibrillation.",
        "default_urgency": "emergency_warning",
        "sources": [SOURCES_AHA_ARRHYTHMIA, SOURCES_NHS_ARRHYTHMIA],
    },
    "bradycardia_tachycardia": {
        "title": "Possible Bradycardia / Tachycardia Rate Pattern",
        "what_it_is": "An unusually slow (< 50–60 bpm) or fast (> 100–110 bpm) heart rate pattern; rate alone does not establish the underlying cause.",
        "electrical_mechanism": "May reflect sinus node slowing/acceleration, conduction block (in slow rhythms), or supraventricular/sinus tachycardia.",
        "common_ecg_characteristics": "Prolonged RR intervals (slow rate) or shortened RR intervals (fast rate); P-to-QRS relationship helps clinicians distinguish sinus vs. conduction/SVT causes.",
        "possible_symptoms": "Slow rates: fatigue, dizziness, fainting. Fast rates: palpitations, anxiety, shortness of breath.",
        "possible_causes": "Bradycardia: athletic conditioning, sleep, medications (beta-blockers), hypothyroidism, or SA/AV node conduction disease. Tachycardia: exercise, fever, anemia, anxiety, thyroid excess, or arrhythmia.",
        "clinical_evaluation": "Clinical review of symptoms, medications, reversible metabolic causes, and 12-lead ECG.",
        "treatment_approaches": "Depends on cause and symptoms: treating reversible factors, adjusting medications, or for persistent symptomatic slow conduction/blocks, clinician evaluation for a medical pacemaker.",
        "default_urgency": "prompt_assessment",
        "sources": [SOURCES_NHS_HEART_BLOCK, SOURCES_AHA_ARRHYTHMIA],
    },
    "other_abnormal": {
        "title": "Abnormal rhythm detected – specific type uncertain",
        "what_it_is": "An atypical ECG pattern outside normal sinus rhythm that cannot be uniquely narrowed to a single rhythm subtype from this single-lead window.",
        "electrical_mechanism": "May represent paced rhythm, bundle-branch conduction variation, mixed ectopy, junctional/supraventricular rhythm, or other rate/conduction abnormality.",
        "common_ecg_characteristics": "Deviations in RR regularity, QRS width/morphology, or baseline patterns compared with normal sinus rhythm.",
        "possible_symptoms": "Varies widely depending on the underlying rhythm; evaluate alongside symptoms.",
        "possible_causes": "Multiple cardiac or extracardiac causes require 12-lead clinical correlation.",
        "clinical_evaluation": "Timely clinical review with a 12-lead ECG to confirm whether a clinically significant arrhythmia or conduction variant is present.",
        "treatment_approaches": "Management is determined only after clinician confirmation of the exact rhythm.",
        "default_urgency": "prompt_assessment",
        "sources": [SOURCES_AHA_ECG, SOURCES_AHA_ARRHYTHMIA],
    },
    "noisy_signal": {
        "title": "Motion / Signal Artifact — Unreliable ECG (reacquire signal)",
        "what_it_is": "The captured ECG window contains excessive noise, motion artifact, saturation, or lead-off interference.",
        "electrical_mechanism": "Non-cardiac electrical interference or poor electrode contact masks the underlying cardiac waveform.",
        "common_ecg_characteristics": "Baseline drift, high-frequency muscle/EMG noise, flatline, or rail clipping.",
        "possible_symptoms": "Not a cardiac rhythm finding — reflects signal acquisition quality.",
        "possible_causes": "Loose chest pads, dry gel, subject movement, or mains 50/60 Hz interference.",
        "clinical_evaluation": "Re-seat RA/LA/LL chest electrodes, sit still for 5–10 seconds, and reacquire; seek medical attention immediately if experiencing symptoms.",
        "treatment_approaches": "No rhythm interpretation should be made from an unreliable signal.",
        "default_urgency": "reacquire",
        "sources": [SOURCES_AHA_ECG],
    },
    "uncertain": {
        "title": "Unclassified – clinical review required",
        "what_it_is": "The signal quality was acceptable, or borderline, but the model's certainty thresholds were not met.",
        "electrical_mechanism": "Mixed or borderline waveform features do not match one supported class cleanly enough for automated assignment.",
        "common_ecg_characteristics": "Overlapping RR or QRS morphology features across multiple classes.",
        "possible_symptoms": "Evaluate based on how the person feels, not on automated uncertainty alone.",
        "possible_causes": "Single-lead morphology variation, mixed beats, or edge-case patterns outside the training distribution.",
        "clinical_evaluation": "Clinical review of the full recorded waveform and, if symptomatic or persistent, a 12-lead ECG.",
        "treatment_approaches": "Do not force an uncertain tracing into a disease label; defer to clinician interpretation.",
        "default_urgency": "reacquire",
        "sources": [SOURCES_AHA_ECG, SOURCES_AHA_ARRHYTHMIA],
    },
}


def build_educational_guidance(
    predicted_class: str,
    raw_top_class: Optional[str] = None,
    stage2_findings: Optional[List[Dict[str, Any]]] = None,
    hr_bpm: Optional[float] = None,
    sqi_acceptable: bool = True,
) -> Dict[str, Any]:
    """Select condition-specific educational guidance and rule-based urgency (never from confidence alone)."""
    stage2_targets = [f.get("target") for f in (stage2_findings or []) if f.get("target")]

    # Prioritize verified Stage 2 high-acuity findings if present
    key = predicted_class
    if not sqi_acceptable or predicted_class == "noisy_signal":
        key = "noisy_signal"
    elif "ventricular_fibrillation" in stage2_targets:
        key = "ventricular_fibrillation"
    elif "ventricular_tachycardia" in stage2_targets:
        key = "ventricular_tachycardia"
    elif "atrial_flutter" in stage2_targets:
        key = "atrial_flutter"
    elif "bradycardia_tachycardia" in stage2_targets and predicted_class in ("normal_rhythm", "other_abnormal"):
        key = "bradycardia_tachycardia"
    elif predicted_class not in CONDITION_GUIDANCE:
        key = "uncertain"

    guide = CONDITION_GUIDANCE[key]
    urgency_key = guide["default_urgency"]

    # Rule-based rate escalation (medically reviewed extreme rate threshold, independent of model confidence)
    if sqi_acceptable and hr_bpm and hr_bpm > 0:
        if hr_bpm >= 150.0 or hr_bpm < 38.0:
            urgency_key = "emergency_warning"
        elif (hr_bpm > 120.0 or hr_bpm < 45.0) and urgency_key == "routine_followup":
            urgency_key = "prompt_assessment"

    urgency = URGENCY_DEFINITIONS[urgency_key]

    return {
        "guidance_key": key,
        "title": guide["title"],
        "what_it_is": guide["what_it_is"],
        "electrical_mechanism": guide["electrical_mechanism"],
        "common_ecg_characteristics": guide["common_ecg_characteristics"],
        "possible_symptoms": guide["possible_symptoms"],
        "possible_causes": guide["possible_causes"],
        "clinical_evaluation": guide["clinical_evaluation"],
        "treatment_approaches": guide["treatment_approaches"],
        "urgency": urgency,
        "emergency_red_flags": EMERGENCY_DISCLAIMER,
        "sources": guide["sources"],
        "not_a_prescription": "Educational information only — not a medical diagnosis or prescription.",
    }
