/**
 * AI Disease Screening Service Abstraction
 *
 * Interfaces cleanly with the FastAPI PyTorch Vision Model (/predict)
 * and the Scikit-Learn Tabular Symptom Model (/predict-tabular).
 * Avoids fake/random fallback predictions to ensure clinical safety.
 */

const REQUEST_TIMEOUT_MS = 15000;
const DISCLAIMER_TEXT =
  'AI result is an initial screening and should be confirmed by a qualified veterinarian.';

export const analyzeCattleImage = async ({
  imageUrl,
  animalType = 'cow',
  animalIdTag = 'Cattle Tag',
  symptoms = ''
}) => {
  const aiApiUrl =
    process.env.AI_DISEASE_MODEL_URL || 'http://127.0.0.1:8000/predict';
  const port = process.env.PORT || 5000;
  const resolvedImageUrl =
    imageUrl && imageUrl.startsWith('/api/')
      ? `http://127.0.0.1:${port}${imageUrl}`
      : imageUrl;

  if (!resolvedImageUrl) {
    return {
      detectedCondition: 'Inconclusive — Veterinary Examination Recommended',
      confidence: 0,
      symptoms: symptoms || 'No valid image URL provided for screening.',
      recommendations:
        'Please upload a clear image of the affected area or consult a licensed veterinarian.',
      veterinarianRecommended: true,
      isInconclusive: true,
      modelVersion: 'gauseva-mobilenetv3-v2.0',
      datasetVersion: '1.0.0',
      inferenceSource: 'service_validation',
      disclaimer: DISCLAIMER_TEXT
    };
  }

  try {
    const response = await fetch(aiApiUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        imageUrl: resolvedImageUrl,
        animalType,
        animalIdTag,
        symptoms
      }),
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS)
    });

    if (!response.ok) {
      const errorText = await response.text().catch(() => '');
      console.warn(
        `[AI Vision Service] HTTP ${response.status}: ${errorText || response.statusText}`
      );
      throw new Error(`AI Vision API returned status ${response.status}`);
    }

    const aiData = await response.json();
    return {
      detectedCondition:
        aiData.condition || 'Inconclusive — Veterinary Examination Recommended',
      confidence: typeof aiData.confidence === 'number' ? aiData.confidence : 0,
      symptoms:
        aiData.symptoms ||
        symptoms ||
        'Visual indicators require veterinary review.',
      recommendations:
        aiData.recommendations ||
        'Preliminary AI screening completed. Please consult a licensed veterinarian for confirmation.',
      veterinarianRecommended: aiData.veterinarianRecommended !== false,
      isInconclusive: Boolean(aiData.isInconclusive),
      modelVersion: aiData.modelVersion || 'gauseva-mobilenetv3-v2.0',
      datasetVersion: aiData.datasetVersion || '1.0.0',
      inferenceSource: aiData.inferenceSource || 'pytorch_model',
      disclaimer: DISCLAIMER_TEXT
    };
  } catch (error) {
    console.error('[AI Vision Service] Inference failed:', error.message);
    return {
      detectedCondition: 'Inconclusive — Veterinary Examination Recommended',
      confidence: 0,
      symptoms: symptoms || 'Automated image analysis could not be completed.',
      recommendations:
        'Automated image screening service is temporarily unavailable or timed out. Please retry shortly or consult a licensed veterinarian.',
      veterinarianRecommended: true,
      isInconclusive: true,
      modelVersion: 'gauseva-mobilenetv3-v2.0',
      datasetVersion: '1.0.0',
      inferenceSource: 'service_unavailable',
      disclaimer: DISCLAIMER_TEXT
    };
  }
};

/**
 * Symptom-Based Tabular Screening via FastAPI Logistic Regression Model (/predict-tabular)
 */
export const analyzeCattleSymptoms = async (symptomPayload = {}) => {
  const tabularApiUrl =
    process.env.AI_TABULAR_MODEL_URL || 'http://127.0.0.1:8000/predict-tabular';

  try {
    const response = await fetch(tabularApiUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(symptomPayload),
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS)
    });

    if (!response.ok) {
      const errorText = await response.text().catch(() => '');
      console.warn(
        `[AI Tabular Service] HTTP ${response.status}: ${errorText || response.statusText}`
      );
      throw new Error(`AI Tabular API returned status ${response.status}`);
    }

    const data = await response.json();
    return {
      detectedCondition:
        data.condition || 'Inconclusive — Veterinary Examination Recommended',
      confidence: typeof data.confidence === 'number' ? data.confidence : 0,
      symptoms: data.symptoms || 'Structured symptom observations recorded.',
      recommendations:
        data.recommendations ||
        'Preliminary screening completed. Please consult a licensed veterinarian for physical examination.',
      veterinarianRecommended: data.veterinarianRecommended !== false,
      isInconclusive: Boolean(data.isInconclusive),
      isAmbiguous: Boolean(data.isAmbiguous),
      overlappingConditions: Array.isArray(data.overlappingConditions)
        ? data.overlappingConditions
        : [],
      modelVersion: data.modelVersion || 'gauseva-tabular-logreg-v3.0',
      datasetVersion: data.datasetVersion || '1.0.0',
      inferenceSource: data.inferenceSource || 'tabular_csv_model',
      disclaimer: DISCLAIMER_TEXT
    };
  } catch (err) {
    console.warn('[AI Tabular Service] Inference unavailable:', err.message);
    return {
      detectedCondition: 'Inconclusive — Veterinary Examination Recommended',
      confidence: 0,
      symptoms: 'Structured symptom observations recorded.',
      recommendations:
        'Automated symptom screening service is currently unavailable or timed out. Please consult a licensed veterinarian for clinical examination.',
      veterinarianRecommended: true,
      isInconclusive: true,
      isAmbiguous: false,
      overlappingConditions: [],
      modelVersion: 'gauseva-tabular-logreg-v3.0',
      datasetVersion: '1.0.0',
      inferenceSource: 'service_unavailable',
      disclaimer: DISCLAIMER_TEXT
    };
  }
};