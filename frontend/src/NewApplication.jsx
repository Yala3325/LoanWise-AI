
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { explainLoan, getValidationConfig } from './api';
import { useAuth } from './context/AuthContext';
import DownloadReport from './components/DownloadReport';
import PersonalizedSuggestionsSection from './components/PersonalizedSuggestionsSection';
import {
  LOAN_VALIDATION_CONFIG,
  NUMERIC_FIELD_ORDER,
  buildLoanPayload,
  evaluateFormWarnings,
  formatIndianCurrency,
  getFieldHint,
  getInitialLoanForm,
  isValidPredictionResponse,
  normalizeCurrencyTypingInput,
  parseApiError,
  validateField,
  validateLoanForm,
} from './utils/loanValidation';

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Cell,
} from 'recharts';

import {
  FileText,
  Loader2,
  CheckCircle2,
  XCircle,
  BrainCircuit,
  ShieldCheck,
  AlertCircle,
  AlertTriangle,
  RotateCcw,
} from 'lucide-react';

import './ExplainableAI.css';

// ==========================================
// INITIAL FORM DATA
// ==========================================

const initialForm = getInitialLoanForm(LOAN_VALIDATION_CONFIG);

// ==========================================
// FEATURE HELPERS
// ==========================================

const normalizeFeature = (feature = '') =>
  feature
    .toLowerCase()
    .replace(/^numeric__/, '')
    .replace(/^categorical__/, '')
    .replace(/\s+/g, '_')
    .replace(/[^a-z0-9_]/g, '');

const formatFeatureName = (name = '') =>
  name
    .replace(/^numeric__/, '')
    .replace(/^categorical__/, '')
    .replaceAll('_', ' ')
    .replace(/\b\w/g, (letter) => letter.toUpperCase());

const formatContribution = (value) => {
  const number = Number(value);

  if (!Number.isFinite(number)) return '0.0000';

  return `${number > 0 ? '+' : ''}${number.toFixed(4)}`;
};

const getImpactClass = (value) =>
  Number(value) >= 0 ? 'approval' : 'rejection';

const isEducationFeature = (feature) =>
  normalizeFeature(feature).startsWith('education');

const isEmploymentFeature = (feature) =>
  normalizeFeature(feature).startsWith('self_employed');

// ==========================================
// LIME LABEL WRAPPING
// ==========================================

const wrapLimeLabel = (label = '', maxCharacters = 30) => {
  const words = String(label)
    .replaceAll('_', ' ')
    .split(/\s+/)
    .filter(Boolean);

  const lines = [];
  let currentLine = '';

  words.forEach((word) => {
    if (word.length > maxCharacters) {
      if (currentLine) {
        lines.push(currentLine);
        currentLine = '';
      }

      for (let i = 0; i < word.length; i += maxCharacters) {
        lines.push(word.slice(i, i + maxCharacters));
      }

      return;
    }

    const candidate = currentLine
      ? `${currentLine} ${word}`
      : word;

    if (candidate.length > maxCharacters && currentLine) {
      lines.push(currentLine);
      currentLine = word;
    } else {
      currentLine = candidate;
    }
  });

  if (currentLine) {
    lines.push(currentLine);
  }

  return lines.length ? lines : [''];
};

// ==========================================
// CUSTOM LIME Y-AXIS TICK
// ==========================================

const LimeAxisTick = ({ x, y, payload }) => {
  const lines = wrapLimeLabel(payload?.value || '', 30);

  const lineHeight = 13;
  const firstLineOffset =
    -((lines.length - 1) * lineHeight) / 2;

  return (
    <g>
      <title>{payload?.value || ''}</title>

      <text
        x={x - 8}
        y={y}
        textAnchor="end"
        dominantBaseline="middle"
        fill="#777777"
        fontSize={10}
        fontFamily="Inter, sans-serif"
      >
        {lines.map((line, index) => (
          <tspan
            key={`${index}-${line}`}
            x={x - 8}
            dy={
              index === 0
                ? firstLineOffset
                : lineHeight
            }
          >
            {line}
          </tspan>
        ))}
      </text>
    </g>
  );
};

// ==========================================
// GROUP MUTUALLY EXCLUSIVE SHAP FEATURES
// ==========================================

const groupShapFeatures = (shapData = [], formData = {}) => {
  const grouped = [];

  let educationContribution = 0;
  let employmentContribution = 0;

  let hasEducation = false;
  let hasEmployment = false;

  shapData.forEach((item) => {
    const feature = item.feature || '';
    const value = Number(item.shap_value) || 0;

    if (isEducationFeature(feature)) {
      educationContribution += value;
      hasEducation = true;
      return;
    }

    if (isEmploymentFeature(feature)) {
      employmentContribution += value;
      hasEmployment = true;
      return;
    }

    grouped.push({
      ...item,
      displayName: formatFeatureName(feature),
      displayValue: item.feature_value,
      value,
      shap_value: value,
    });
  });

  if (hasEducation) {
    grouped.push({
      feature: 'education',
      displayName: 'Education',
      displayValue: formData.education,
      value: educationContribution,
      shap_value: educationContribution,
    });
  }

  if (hasEmployment) {
    grouped.push({
      feature: 'self_employed',
      displayName: 'Employment Status',
      displayValue: formData.self_employed,
      value: employmentContribution,
      shap_value: employmentContribution,
    });
  }

  return grouped.sort(
    (a, b) => Math.abs(b.value) - Math.abs(a.value)
  );
};

// ==========================================
// DECISION REASON GENERATOR
// ==========================================

const getFeatureReason = (feature, impact) => {
  const name = normalizeFeature(feature);
  const positive = Number(impact) > 0;

  const reasons = {
    cibil_score: positive
      ? 'The applicant credit score contributed positively to the model prediction.'
      : 'The applicant credit score contributed negatively to the model prediction.',

    income_annum: positive
      ? 'The reported annual income contributed positively to the model prediction.'
      : 'The reported annual income contributed negatively to the model prediction.',

    loan_amount: positive
      ? 'The requested loan amount contributed positively to the prediction.'
      : 'The requested loan amount contributed negatively to the prediction.',

    loan_term: positive
      ? 'The selected repayment term contributed positively to the model prediction.'
      : 'The selected repayment term contributed negatively to the model prediction.',

    residential_assets_value: positive
      ? 'The declared residential asset value contributed positively to the prediction.'
      : 'The declared residential asset value contributed negatively to the prediction.',

    commercial_assets_value: positive
      ? 'The declared commercial asset value contributed positively to the prediction.'
      : 'The declared commercial asset value contributed negatively to the prediction.',

    bank_asset_value: positive
      ? 'The declared bank asset value contributed positively to the prediction.'
      : 'The declared bank asset value contributed negatively to the prediction.',

    total_assets: positive
      ? 'Combined eligible collateral (residential, commercial, and bank assets) contributed positively to the prediction.'
      : 'Combined eligible collateral (residential, commercial, and bank assets) contributed negatively to the prediction.',

    loan_to_income: positive
      ? 'The requested loan-to-annual-income ratio contributed positively to the prediction.'
      : 'The requested loan-to-annual-income ratio contributed negatively to the prediction.',

    loan_to_asset_ratio: positive
      ? 'The loan-to-eligible-asset coverage ratio contributed positively to the prediction.'
      : 'The loan-to-eligible-asset coverage ratio contributed negatively to the prediction.',

    income_per_person: positive
      ? 'The household income per person contributed positively to the prediction.'
      : 'The household income per person contributed negatively to the prediction.',

    emi_to_income: positive
      ? 'The estimated EMI-to-income affordability ratio contributed positively to the prediction.'
      : 'The estimated EMI-to-income affordability ratio contributed negatively to the prediction.',

    liquid_assets_to_loan: positive
      ? 'The liquid bank-assets-to-loan ratio contributed positively to the prediction.'
      : 'The liquid bank-assets-to-loan ratio contributed negatively to the prediction.',

    no_of_dependents: positive
      ? 'This applicant information contributed positively to the model prediction.'
      : 'This applicant information contributed negatively to the model prediction.',

    education:
      'The applicant education category was considered by the model as part of the overall profile.',

    self_employed:
      'The applicant employment category was considered by the model as part of the overall profile.',
  };

  return reasons[name] ||
    'This feature contributed to the model prediction.';
};

// ==========================================
// IMPROVEMENT SUGGESTIONS
// ==========================================

const getImprovementSuggestion = (feature) => {
  const name = normalizeFeature(feature);

  const suggestions = {
    cibil_score:
      'Review your credit report for errors. Pay existing EMIs and credit card dues on time, and discuss any incorrect entries with the credit bureau or lender.',

    income_annum:
      'Check that your annual income is reported accurately. Keep supporting documents such as salary slips, bank statements or valid business income records.',

    loan_amount:
      'Review whether the requested loan amount is affordable for your income and existing obligations. Discuss a suitable borrowing amount with your lender.',

    loan_term:
      'Discuss alternative repayment periods with your lender. Compare the monthly EMI and total interest before selecting a repayment term.',

    residential_assets_value:
      'Verify that residential asset information is accurate and keep relevant ownership and valuation documents ready.',

    commercial_assets_value:
      'Check that commercial asset information is accurate and supported by valid ownership and valuation documents.',

    bank_asset_value:
      'Check that bank asset declarations match your records and keep recent bank statements available for verification.',

    total_assets:
      'Ensure your residential, commercial, and bank asset records are accurately documented to support collateral coverage.',

    loan_to_income:
      'Consider adjusting the requested loan amount so it remains well-aligned with your annual income.',

    loan_to_asset_ratio:
      'Ensure declared residential, commercial, or bank collateral values are accurate or consider a smaller loan amount.',

    emi_to_income:
      'Compare repayment tenures or loan amounts with your lender so estimated monthly EMIs remain comfortably within your income.',
  };

  return suggestions[name] || null;
};

// ==========================================
// RECOMMENDATION ENGINE
// ==========================================

const generateRecommendations = (shapData = [], prediction) => {
  const negativeFactors = shapData
    .filter((item) => Number(item.shap_value) < 0)
    .sort(
      (a, b) =>
        Math.abs(Number(b.shap_value)) -
        Math.abs(Number(a.shap_value))
    );

  const positiveFactors = shapData
    .filter((item) => Number(item.shap_value) > 0)
    .sort(
      (a, b) =>
        Number(b.shap_value) - Number(a.shap_value)
    );

  const selectedReasons =
    prediction === 'Rejected'
      ? negativeFactors.slice(0, 5)
      : positiveFactors.slice(0, 5);

  const reasons = selectedReasons.map((item) => ({
    feature: item.feature,
    title: item.displayName || formatFeatureName(item.feature),
    description: getFeatureReason(item.feature, item.shap_value),
    impact: Number(item.shap_value),
  }));

  let suggestions = [];

  if (prediction === 'Rejected') {
    const actionableFactors = negativeFactors.filter((item) => {
      const name = normalizeFeature(item.feature);

      return ![
        'education',
        'self_employed',
        'no_of_dependents',
      ].includes(name);
    });

    suggestions = actionableFactors
      .map((item) => ({
        feature: item.feature,
        title: item.displayName || formatFeatureName(item.feature),
        suggestion: getImprovementSuggestion(item.feature),
        impact: Number(item.shap_value),
      }))
      .filter((item) => item.suggestion)
      .slice(0, 5);

    if (suggestions.length === 0) {
      suggestions.push({
        feature: 'financial_profile',
        title: 'Review your financial profile',
        suggestion:
          'Review your credit report, income records, existing financial obligations and application documents with your lender. Ask the lender which eligibility requirements were not met.',
        impact: 0,
      });
    }
  } else {
    suggestions = [
      {
        feature: 'financial_profile',
        title: 'Maintain your financial profile',
        suggestion:
          'Continue making repayments on time, monitor your credit report and maintain accurate financial records.',
        impact: 0,
      },
      {
        feature: 'documents',
        title: 'Keep documents updated',
        suggestion:
          'Keep your income, employment, bank and asset documents accurate and ready for lender verification.',
        impact: 0,
      },
    ];
  }

  return { reasons, suggestions };
};

// ==========================================
// MAIN COMPONENT
// ==========================================

function NewApplication() {
  const { user } = useAuth();
  const [activeConfig, setActiveConfig] = useState(LOAN_VALIDATION_CONFIG);
  const [trainingRanges, setTrainingRanges] = useState({});
  const [formData, setFormData] = useState(initialForm);
  const [fieldErrors, setFieldErrors] = useState({});
  const [touchedFields, setTouchedFields] = useState({});
  const [focusedField, setFocusedField] = useState(null);
  const [result, setResult] = useState(null);
  const [submittedPayload, setSubmittedPayload] = useState(null);
  const [simulationResult, setSimulationResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [errorInfo, setErrorInfo] = useState(null);

  const isSubmittingRef = useRef(false);
  const fieldRefs = useRef({});
  const shapChartRef = useRef(null);
  const simChartRef = useRef(null);

  // Synchronize runtime validation limits and training distribution ranges from backend
  useEffect(() => {
    let active = true;
    const syncConfig = async () => {
      try {
        const remote = await getValidationConfig();
        if (!active || !remote || typeof remote !== 'object') return;
        if (remote.fields && typeof remote.fields === 'object') {
          setActiveConfig((prev) => ({
            ...prev,
            ...remote,
            fields: { ...prev.fields, ...remote.fields },
            consistency_thresholds: {
              ...prev.consistency_thresholds,
              ...(remote.consistency_thresholds || {}),
            },
          }));
        }
        if (remote.training_ranges && typeof remote.training_ranges === 'object') {
          setTrainingRanges(remote.training_ranges);
        }
      } catch {
        // Keep bundled centralized validation config when offline
      }
    };
    syncConfig();
    return () => {
      active = false;
    };
  }, []);

  const liveWarnings = useMemo(
    () => evaluateFormWarnings(formData, trainingRanges, activeConfig),
    [formData, trainingRanges, activeConfig]
  );

  const focusAndScrollToField = useCallback((fieldName) => {
    if (!fieldName) return;
    const el = fieldRefs.current[fieldName];
    if (el) {
      if (typeof el.scrollIntoView === 'function') {
        el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
      if (typeof el.focus === 'function') {
        el.focus({ preventScroll: true });
      }
    }
  }, []);

  // ========================================
  // FORM HANDLERS
  // ========================================

  const handleChange = (event) => {
    const { name, value } = event.target;
    const rule = activeConfig.fields[name];
    const nextValue = rule?.is_currency
      ? normalizeCurrencyTypingInput(value)
      : value;

    setFormData((previous) => ({
      ...previous,
      [name]: nextValue,
    }));

    setTouchedFields((previous) => ({
      ...previous,
      [name]: true,
    }));

    const validationMsg = validateField(name, nextValue, activeConfig);
    setFieldErrors((previous) => {
      if (!validationMsg) {
        if (!(name in previous)) return previous;
        const copy = { ...previous };
        delete copy[name];
        return copy;
      }
      return {
        ...previous,
        [name]: validationMsg,
      };
    });

    if (errorInfo) {
      setErrorInfo(null);
    }
  };

  const handleBlur = (event) => {
    const { name } = event.target;
    setFocusedField((prev) => (prev === name ? null : prev));
    setTouchedFields((previous) => ({
      ...previous,
      [name]: true,
    }));

    const validationMsg = validateField(name, formData[name], activeConfig);
    setFieldErrors((previous) => {
      if (!validationMsg) {
        if (!(name in previous)) return previous;
        const copy = { ...previous };
        delete copy[name];
        return copy;
      }
      return {
        ...previous,
        [name]: validationMsg,
      };
    });
  };

  const handleFocus = (name) => {
    setFocusedField(name);
  };

  // ========================================
  // PREDICTION + SHAP + LIME
  // ========================================

  const submitApplication = async () => {
    if (isSubmittingRef.current || loading) {
      return;
    }

    const validation = validateLoanForm(formData, activeConfig);
    if (!validation.isValid) {
      const allTouched = {};
      Object.keys(activeConfig.fields).forEach((key) => {
        allTouched[key] = true;
      });
      setTouchedFields(allTouched);
      setFieldErrors(validation.errors);
      setErrorInfo({
        bannerTitle: 'Please Fix Highlighted Fields',
        bannerMessage:
          validation.errors[validation.firstInvalidField] ||
          'One or more required fields contain invalid values.',
        retryable: false,
      });
      focusAndScrollToField(validation.firstInvalidField);
      return;
    }

    isSubmittingRef.current = true;
    setLoading(true);
    setErrorInfo(null);

    try {
      const loanData = buildLoanPayload(formData, activeConfig);
      const response = await explainLoan(loanData);

      if (!isValidPredictionResponse(response)) {
        setErrorInfo({
          bannerTitle: 'Invalid Server Response',
          bannerMessage:
            'The server returned an unexpected response format. Your inputs are preserved—please retry.',
          retryable: true,
        });
        return;
      }

      setSubmittedPayload(loanData);
      setSimulationResult(null);
      setResult(response);
    } catch (err) {
      const parsed = parseApiError(err);
      if (Object.keys(parsed.fieldErrors).length > 0) {
        setFieldErrors((prev) => ({ ...prev, ...parsed.fieldErrors }));
        setTouchedFields((prev) => {
          const updated = { ...prev };
          Object.keys(parsed.fieldErrors).forEach((key) => {
            updated[key] = true;
          });
          return updated;
        });
        const firstBackendField = Object.keys(parsed.fieldErrors)[0];
        focusAndScrollToField(firstBackendField);
      }
      setErrorInfo({
        bannerTitle: parsed.bannerTitle,
        bannerMessage: parsed.bannerMessage,
        retryable: parsed.retryable,
      });
    } finally {
      isSubmittingRef.current = false;
      setLoading(false);
    }
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    await submitApplication();
  };

  const handleReset = () => {
    setFormData(getInitialLoanForm(activeConfig));
    setFieldErrors({});
    setTouchedFields({});
    setFocusedField(null);
    setResult(null);
    setSubmittedPayload(null);
    setSimulationResult(null);
    setErrorInfo(null);
  };

  // ========================================
  // EXPLANATION DATA
  // ========================================

  const rawShapData =
    result?.explanation?.shap_explanation || [];

  const limeData =
    result?.explanation?.lime_explanation || [];

  const shapData = groupShapFeatures(rawShapData, formData);

  const approvalFactors = shapData.filter(
    (item) => Number(item.shap_value) > 0
  );

  const rejectionFactors = shapData.filter(
    (item) => Number(item.shap_value) < 0
  );

  const recommendationData = generateRecommendations(
    shapData,
    result?.prediction
  );

  // ========================================
  // SHAP CHART DATA
  // ========================================

  const shapChartData = [...shapData]
    .sort(
      (a, b) =>
        Math.abs(Number(b.shap_value)) -
        Math.abs(Number(a.shap_value))
    )
    .map((item) => ({
      ...item,
      chartLabel: item.displayName,
      value: Number(item.shap_value),
    }));

  // ========================================
  // LIME CHART DATA
  // ========================================

  const limeChartData = [...limeData]
    .sort(
      (a, b) =>
        Math.abs(Number(b.lime_weight)) -
        Math.abs(Number(a.lime_weight))
    )
    .map((item) => ({
      ...item,
      // Preserve original condition for tooltip and table.
      chartLabel: item.feature_condition || '',
      value: Number(item.lime_weight),
    }));

  // ========================================
  // DYNAMIC CHART HEIGHTS
  // ========================================

  const shapChartHeight = Math.max(
    350,
    shapChartData.length * 48 + 70
  );

  // Calculate row height separately for every LIME label.
  const limeChartHeight = Math.max(
    440,
    limeChartData.reduce((total, item) => {
      const lineCount = wrapLimeLabel(
        item.chartLabel,
        30
      ).length;

      const rowHeight = Math.max(
        48,
        lineCount * 15 + 20
      );

      return total + rowHeight;
    }, 70)
  );

  // ========================================
  // RENDER
  // ========================================

  return (
    <div className="space-y-6">

      {/* PAGE HEADER */}

      <div className="flex items-center gap-3.5">
        <div className="rounded-xl bg-[#FCE8D5] border border-[#F3E4D5] p-3">
          <FileText className="h-6 w-6 text-[#F4A261]" />
        </div>

        <div>
          <h1 className="text-2xl font-bold text-[#333333]">
            New Loan Application
          </h1>
          <p className="text-sm text-[#777777]">
            Enter applicant details to predict loan approval and inspect SHAP &amp; LIME explanations.
          </p>
        </div>
      </div>

      {/* APPLICATION FORM */}

      <form
        onSubmit={handleSubmit}
        noValidate
        className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-6 shadow-sm"
      >
        <div className="mb-6 flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold text-[#333333]">
              Applicant Information
            </h2>
            <p className="mt-1 text-sm text-[#777777]">
              Provide the applicant's financial and personal details. Fields marked with{' '}
              <span className="font-semibold text-red-600">*</span> are required.
            </p>
          </div>
          <span className="rounded-full border border-[#F3E4D5] bg-[#FFF5EB] px-3 py-1 text-xs font-medium text-[#777777]">
            Indian Rupee Formatting (₹)
          </span>
        </div>

        <div className="grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">

          {/* EDUCATION */}
          <div>
            <label
              htmlFor="field-education"
              className="mb-2 block text-xs font-semibold text-[#333333]"
            >
              {activeConfig.fields.education.label}{' '}
              <span className="text-red-600" aria-hidden="true">*</span>
            </label>

            <select
              id="field-education"
              ref={(el) => {
                fieldRefs.current.education = el;
              }}
              name="education"
              value={formData.education}
              onChange={handleChange}
              onBlur={handleBlur}
              aria-required="true"
              aria-invalid={Boolean(touchedFields.education && fieldErrors.education)}
              aria-describedby={
                touchedFields.education && fieldErrors.education
                  ? 'error-education'
                  : 'hint-education'
              }
              className={`w-full rounded-xl border bg-[#FFFFFF] px-3.5 py-3 text-sm text-[#333333] outline-none transition ${
                touchedFields.education && fieldErrors.education
                  ? 'border-red-500 ring-3 ring-red-100 focus:border-red-500 focus:ring-red-100'
                  : 'border-[#F3E4D5] focus:border-[#F4A261] focus:ring-3 focus:ring-[#FCE8D5]'
              }`}
            >
              <option value="">Select education status</option>
              {activeConfig.fields.education.accepted_values.map((optionValue) => (
                <option key={optionValue} value={optionValue}>
                  {optionValue}
                </option>
              ))}
            </select>

            <p id="hint-education" className="mt-1.5 text-[11px] text-[#777777]">
              Accepted: Graduate or Not Graduate
            </p>

            {touchedFields.education && fieldErrors.education && (
              <p
                id="error-education"
                role="alert"
                className="mt-1 text-xs font-medium text-red-600"
              >
                {fieldErrors.education}
              </p>
            )}
          </div>

          {/* SELF EMPLOYED */}
          <div>
            <label
              htmlFor="field-self_employed"
              className="mb-2 block text-xs font-semibold text-[#333333]"
            >
              {activeConfig.fields.self_employed.label}{' '}
              <span className="text-red-600" aria-hidden="true">*</span>
            </label>

            <select
              id="field-self_employed"
              ref={(el) => {
                fieldRefs.current.self_employed = el;
              }}
              name="self_employed"
              value={formData.self_employed}
              onChange={handleChange}
              onBlur={handleBlur}
              aria-required="true"
              aria-invalid={Boolean(touchedFields.self_employed && fieldErrors.self_employed)}
              aria-describedby={
                touchedFields.self_employed && fieldErrors.self_employed
                  ? 'error-self_employed'
                  : 'hint-self_employed'
              }
              className={`w-full rounded-xl border bg-[#FFFFFF] px-3.5 py-3 text-sm text-[#333333] outline-none transition ${
                touchedFields.self_employed && fieldErrors.self_employed
                  ? 'border-red-500 ring-3 ring-red-100 focus:border-red-500 focus:ring-red-100'
                  : 'border-[#F3E4D5] focus:border-[#F4A261] focus:ring-3 focus:ring-[#FCE8D5]'
              }`}
            >
              <option value="">Select employment status</option>
              {activeConfig.fields.self_employed.accepted_values.map((optionValue) => (
                <option key={optionValue} value={optionValue}>
                  {optionValue}
                </option>
              ))}
            </select>

            <p id="hint-self_employed" className="mt-1.5 text-[11px] text-[#777777]">
              Accepted: Yes or No
            </p>

            {touchedFields.self_employed && fieldErrors.self_employed && (
              <p
                id="error-self_employed"
                role="alert"
                className="mt-1 text-xs font-medium text-red-600"
              >
                {fieldErrors.self_employed}
              </p>
            )}
          </div>

          {/* NUMERICAL & CURRENCY FIELDS */}
          {NUMERIC_FIELD_ORDER.map((fieldName) => {
            const rule = activeConfig.fields[fieldName];
            const rawVal = formData[fieldName] ?? '';
            const fieldError = touchedFields[fieldName] ? fieldErrors[fieldName] : '';
            const fieldWarning = !fieldError ? liveWarnings.fieldWarnings[fieldName] : '';
            const isFocused = focusedField === fieldName;
            const isCurrency = Boolean(rule.is_currency);
            const hasValidInteger =
              !validateField(fieldName, rawVal, activeConfig) && /^-?\d+$/.test(rawVal.trim());

            const displayValue =
              isCurrency && !isFocused && hasValidInteger
                ? formatIndianCurrency(rawVal)
                : rawVal;

            const hintText = getFieldHint(fieldName, activeConfig);
            const describedBy = [
              `hint-${fieldName}`,
              fieldError ? `error-${fieldName}` : null,
              fieldWarning ? `warning-${fieldName}` : null,
            ]
              .filter(Boolean)
              .join(' ');

            return (
              <div key={fieldName}>
                <div className="mb-2 flex items-center justify-between gap-2">
                  <label
                    htmlFor={`field-${fieldName}`}
                    className="block text-xs font-semibold text-[#333333]"
                  >
                    {rule.label}{' '}
                    <span className="text-red-600" aria-hidden="true">*</span>
                  </label>

                  {isCurrency && isFocused && hasValidInteger && (
                    <span className="text-[11px] font-semibold text-[#F4A261]">
                      {formatIndianCurrency(rawVal)}
                    </span>
                  )}
                </div>

                <input
                  id={`field-${fieldName}`}
                  ref={(el) => {
                    fieldRefs.current[fieldName] = el;
                  }}
                  type="text"
                  inputMode="numeric"
                  autoComplete="off"
                  name={fieldName}
                  value={displayValue}
                  onFocus={() => handleFocus(fieldName)}
                  onChange={handleChange}
                  onBlur={handleBlur}
                  aria-required="true"
                  aria-invalid={Boolean(fieldError)}
                  aria-describedby={describedBy}
                  className={`w-full rounded-xl border bg-[#FFFFFF] px-3.5 py-3 text-sm text-[#333333] outline-none transition ${
                    fieldError
                      ? 'border-red-500 ring-3 ring-red-100 focus:border-red-500 focus:ring-red-100'
                      : fieldWarning
                        ? 'border-amber-500 focus:border-amber-500 focus:ring-3 focus:ring-amber-100'
                        : 'border-[#F3E4D5] focus:border-[#F4A261] focus:ring-3 focus:ring-[#FCE8D5]'
                  }`}
                />

                {hintText && (
                  <p id={`hint-${fieldName}`} className="mt-1.5 text-[11px] text-[#777777]">
                    {hintText}
                  </p>
                )}

                {fieldError && (
                  <p
                    id={`error-${fieldName}`}
                    role="alert"
                    className="mt-1 text-xs font-medium text-red-600"
                  >
                    {fieldError}
                  </p>
                )}

                {!fieldError && fieldWarning && (
                  <p
                    id={`warning-${fieldName}`}
                    role="status"
                    className="mt-1 flex items-start gap-1 text-xs font-medium text-amber-700"
                  >
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                    <span>{fieldWarning}</span>
                  </p>
                )}
              </div>
            );
          })}

        </div>

        {/* LIVE NON-BLOCKING CONSISTENCY & OOD ADVISORIES */}
        {(liveWarnings.financialWarnings.length > 0 ||
          liveWarnings.modelReliabilityWarnings.length > 0) && (
          <div
            role="status"
            aria-live="polite"
            className="mt-6 rounded-xl border border-amber-300 bg-amber-50/80 p-4 text-xs text-[#333333]"
          >
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
              <div className="space-y-2">
                <p className="font-semibold text-amber-900">
                  Pre-Submission Financial &amp; Model Range Advisories (Non-Blocking)
                </p>
                {liveWarnings.financialWarnings.length > 0 && (
                  <ul className="list-disc space-y-1 pl-4 text-amber-900/90">
                    {liveWarnings.financialWarnings.map((msg, idx) => (
                      <li key={`fin-warn-${idx}`}>{msg}</li>
                    ))}
                  </ul>
                )}
                {liveWarnings.modelReliabilityWarnings.length > 0 && (
                  <ul className="list-disc space-y-1 pl-4 text-amber-900/90">
                    {liveWarnings.modelReliabilityWarnings.map((msg, idx) => (
                      <li key={`ood-warn-${idx}`}>{msg}</li>
                    ))}
                  </ul>
                )}
                <p className="text-[11px] text-amber-800">
                  These notices do not block submission or override the ML prediction.
                </p>
              </div>
            </div>
          </div>
        )}

        <div className="mt-8 flex flex-wrap items-center gap-3">

          <button
            type="submit"
            disabled={loading}
            aria-busy={loading}
            className="flex items-center justify-center gap-2 rounded-xl bg-[#F4A261] px-6 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-[#EE944D] disabled:cursor-not-allowed disabled:opacity-60"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Analyzing Application...
              </>
            ) : (
              <>
                <BrainCircuit className="h-4 w-4" />
                Predict Loan Approval
              </>
            )}
          </button>

          <button
            type="button"
            onClick={handleReset}
            disabled={loading}
            className="rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] px-6 py-3 text-sm font-medium text-[#333333] transition hover:bg-[#FFF5EB] hover:border-[#F4A261]"
          >
            Reset Form
          </button>

        </div>
      </form>

      {/* ERROR MESSAGE */}

      {errorInfo && (
        <div
          role="alert"
          aria-live="assertive"
          className="flex flex-wrap items-start justify-between gap-4 rounded-xl border border-red-300 bg-red-50 p-4 text-[#333333]"
        >
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-600" />
            <div>
              <p className="font-semibold text-red-800">{errorInfo.bannerTitle}</p>
              <p className="mt-1 text-sm text-red-700">{errorInfo.bannerMessage}</p>
            </div>
          </div>

          {errorInfo.retryable && (
            <button
              type="button"
              onClick={submitApplication}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-red-300 bg-white px-3.5 py-2 text-xs font-semibold text-red-700 transition hover:bg-red-100"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Retry Prediction
            </button>
          )}
        </div>
      )}

      {/* PREDICTION RESULT */}

      {result && (
        <div className="space-y-6">

          <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-6 shadow-sm">

            <div className="mb-5 flex items-center gap-3">
              <div className="rounded-xl bg-[#FCE8D5] p-2.5">
                <ShieldCheck className="h-6 w-6 text-[#F4A261]" />
              </div>
              <div>
                <h2 className="text-xl font-bold text-[#333333]">
                  Loan Prediction Result
                </h2>
                <p className="text-sm text-[#777777]">
                  AI model evaluation completed successfully.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">

              <div className="rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] p-5">
                <p className="text-sm font-medium text-[#777777]">
                  Prediction
                </p>

                <div className="mt-3 flex items-center gap-2">
                  {result.prediction === 'Approved' ? (
                    <CheckCircle2 className="h-6 w-6 text-[#F4A261]" />
                  ) : (
                    <XCircle className="h-6 w-6 text-[#777777]" />
                  )}

                  <span
                    className={`text-2xl font-bold ${
                      result.prediction === 'Approved'
                        ? 'text-[#333333]'
                        : 'text-[#777777]'
                    }`}
                  >
                    {result.prediction}
                  </span>
                </div>
              </div>

              <div className="rounded-xl border border-[#F4A261]/50 bg-[#FCE8D5] p-5">
                <p className="text-sm font-medium text-[#333333]">
                  Approval Probability
                </p>
                <p className="mt-3 text-2xl font-bold text-[#333333]">
                  {Number(result.approval_probability).toFixed(2)}%
                </p>
              </div>

              <div className="rounded-xl border border-[#F3E4D5] bg-[#FFF5EB] p-5">
                <p className="text-sm font-medium text-[#777777]">
                  Rejection Probability
                </p>
                <p className="mt-3 text-2xl font-bold text-[#333333]">
                  {Number(result.rejection_probability).toFixed(2)}%
                </p>
              </div>

            </div>

            <div className="mt-5 flex flex-wrap gap-4 border-t border-[#F3E4D5] pt-4 text-sm text-[#777777]">
              <span>
                Model: <strong className="text-[#333333]">{result.model}</strong>
                {result.model_version ? ` (${result.model_version})` : ''}
              </span>
              {result.confidence_level && (
                <span>
                  Confidence: <strong className="text-[#333333]">{result.confidence_level}</strong>
                </span>
              )}
              <span>
                History ID: <strong className="text-[#333333]">#{result.history_id}</strong>
              </span>
            </div>

            {result.affordability_metrics && (
              <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <div className="rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] p-3.5">
                  <p className="text-[11px] font-medium text-[#777777]">Loan-to-Income Ratio</p>
                  <p className="mt-1 text-base font-bold text-[#333333]">
                    {result.affordability_metrics.loan_to_income ?? '—'}x
                  </p>
                </div>
                <div className="rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] p-3.5">
                  <p className="text-[11px] font-medium text-[#777777]">Total Declared Assets</p>
                  <p className="mt-1 text-base font-bold text-[#333333]">
                    {result.affordability_metrics.total_assets !== undefined
                      ? formatIndianCurrency(Math.round(result.affordability_metrics.total_assets))
                      : '—'}
                  </p>
                </div>
                <div className="rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] p-3.5">
                  <p className="text-[11px] font-medium text-[#777777]">Loan-to-Assets Ratio</p>
                  <p className="mt-1 text-base font-bold text-[#333333]">
                    {result.affordability_metrics.loan_to_assets !== null &&
                    result.affordability_metrics.loan_to_assets !== undefined
                      ? `${result.affordability_metrics.loan_to_assets}x`
                      : 'N/A (₹0 assets)'}
                  </p>
                </div>
                <div className="rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] p-3.5">
                  <p className="text-[11px] font-medium text-[#777777]">Est. EMI / Income</p>
                  <p className="mt-1 text-base font-bold text-[#333333]">
                    {result.affordability_metrics.emi_to_income !== undefined
                      ? `${(Number(result.affordability_metrics.emi_to_income) * 100).toFixed(1)}%`
                      : '—'}
                  </p>
                </div>
              </div>
            )}

            {result.financial_warnings?.length > 0 && (
              <div className="mt-4 rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-[#333333]">
                <p className="flex items-center gap-2 font-bold text-amber-900">
                  <AlertTriangle className="h-4 w-4 text-amber-600" />
                  Financial Consistency Warnings (Non-Blocking)
                </p>
                <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-amber-900/90">
                  {result.financial_warnings.map((warning, idx) => (
                    <li key={`fin-res-${idx}`}>{warning}</li>
                  ))}
                </ul>
              </div>
            )}

            {result.model_reliability_warnings?.length > 0 && (
              <div className="mt-4 rounded-xl border border-[#F4A261] bg-[#FFF5EB] p-4 text-sm text-[#333333]">
                <p className="flex items-center gap-2 font-bold text-[#333333]">
                  <AlertCircle className="h-4 w-4 text-[#F4A261]" />
                  Model Reliability Warning (Out-of-Training-Range Input)
                </p>
                <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-[#777777]">
                  {result.model_reliability_warnings.map((warning, idx) => (
                    <li key={`rel-res-${idx}`}>{warning}</li>
                  ))}
                </ul>
              </div>
            )}

            {(result.requires_manual_review || (result.review_reasons && result.review_reasons.length > 0)) && (
              <div className="mt-4 rounded-xl border border-[#F4A261] bg-[#FFF5EB] p-4 text-sm text-[#333333]">
                <p className="font-bold">
                  {result.requires_manual_review
                    ? 'Manual Underwriter Review Recommended'
                    : 'Model Advisory Notes'}
                </p>
                {result.review_reasons?.length > 0 && (
                  <ul className="mt-2 list-disc pl-5 space-y-1 text-xs text-[#777777]">
                    {result.review_reasons.map((reason, idx) => (
                      <li key={idx}>{reason}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>

          {result.explanation_error && (
            <div
              role="status"
              className="flex items-start gap-3 rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900"
            >
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
              <div>
                <p className="font-semibold">Explainable AI Partial / Unavailable Notice</p>
                <p className="mt-1 text-xs text-amber-800">{result.explanation_error}</p>
              </div>
            </div>
          )}

          {/* PERSONALIZED SUGGESTIONS & IMPROVEMENT ANALYSIS */}

          {submittedPayload && (
            <>
              <PersonalizedSuggestionsSection
                key={`${result.history_id ?? 'sim'}-${submittedPayload.cibil_score}-${submittedPayload.loan_amount}-${submittedPayload.loan_term}`}
                result={result}
                originalPayload={submittedPayload}
                activeConfig={activeConfig}
                simChartRef={simChartRef}
                onSimulationChange={setSimulationResult}
              />

              <DownloadReport
                result={result}
                applicationData={submittedPayload}
                user={user}
                simulationResult={simulationResult}
                shapChartRef={shapChartRef}
                simChartRef={simChartRef}
              />
            </>
          )}

          {/* EXPLAINABLE AI */}

          <div className="xai-container">

            <div className="xai-card">
              <div className="xai-heading flex items-center gap-3">
                <div className="rounded-xl bg-[#FCE8D5] p-2.5">
                  <BrainCircuit className="h-6 w-6 text-[#F4A261]" />
                </div>
                <div>
                  <h2 className="text-xl font-bold text-[#333333]">
                    Explainable AI Analysis
                  </h2>
                  <p className="xai-description">
                    Understand how the {result.model || 'active'} model evaluated this
                    application using SHAP and LIME.
                  </p>
                </div>
              </div>
            </div>

            {/* APPROVAL AND REJECTION FACTORS */}

            <div className="xai-factor-grid">

              <div className="xai-factor-card approval">
                <h3 className="xai-factor-title approval">
                  <CheckCircle2 className="inline h-5 w-5" />
                  Factors Supporting Approval
                </h3>

                {approvalFactors.length > 0 ? (
                  <div className="space-y-3">
                    {approvalFactors.map((item, index) => (
                      <div
                        className="xai-factor-item"
                        key={`${item.feature}-${index}`}
                      >
                        <span className="xai-factor-name">
                          {item.displayName}
                        </span>
                        <span className="xai-factor-value approval">
                          {formatContribution(item.shap_value)}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-slate-500">
                    No positive SHAP contributions found.
                  </p>
                )}
              </div>

              <div className="xai-factor-card rejection">
                <h3 className="xai-factor-title rejection">
                  <XCircle className="inline h-5 w-5" />
                  Factors Supporting Rejection
                </h3>

                {rejectionFactors.length > 0 ? (
                  <div className="space-y-3">
                    {rejectionFactors.map((item, index) => (
                      <div
                        className="xai-factor-item"
                        key={`${item.feature}-${index}`}
                      >
                        <span className="xai-factor-name">
                          {item.displayName}
                        </span>
                        <span className="xai-factor-value rejection">
                          {formatContribution(item.shap_value)}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-slate-500">
                    No negative SHAP contributions found.
                  </p>
                )}
              </div>

            </div>

            {/* SHAP ANALYSIS */}

            <div className="xai-chart-card">

              <div className="mb-5">
                <h3 className="text-lg font-bold text-slate-800">
                  SHAP Feature Contribution Analysis
                </h3>
                <p className="mt-1 text-sm text-slate-500">
                  Positive values support the Approved class; negative values
                  support the Rejected class.
                </p>
              </div>

              {shapChartData.length > 0 ? (
                <>
                  <div
                    ref={shapChartRef}
                    className="xai-chart-container"
                    style={{ height: `${shapChartHeight}px` }}
                  >
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={shapChartData}
                        layout="vertical"
                        margin={{
                          top: 10,
                          right: 35,
                          left: 10,
                          bottom: 10,
                        }}
                      >
                        <CartesianGrid
                          strokeDasharray="3 3"
                          horizontal={false}
                        />

                        <XAxis
                          type="number"
                          tick={{ fontSize: 11 }}
                          tickLine={false}
                        />

                        <YAxis
                          type="category"
                          dataKey="chartLabel"
                          width={155}
                          interval={0}
                          tick={{ fontSize: 12 }}
                          tickLine={false}
                          axisLine={false}
                        />

                        <Tooltip
                          formatter={(value) => [
                            Number(value).toFixed(5),
                            'SHAP Value',
                          ]}
                        />

                        <ReferenceLine x={0} stroke="#A89484" />

                        <Bar
                          dataKey="value"
                          name="SHAP Contribution"
                          barSize={23}
                          radius={[0, 5, 5, 0]}
                        >
                          {shapChartData.map((item, index) => (
                            <Cell
                              key={`shap-${index}`}
                              fill={item.value >= 0 ? '#F4A261' : '#A89484'}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="xai-legend">
                    <div className="xai-legend-item">
                      <span className="xai-legend-dot approval" />
                      Positive contribution toward approval
                    </div>
                    <div className="xai-legend-item">
                      <span className="xai-legend-dot rejection" />
                      Negative contribution toward rejection
                    </div>
                  </div>

                  <div className="mt-6">
                    <h4 className="mb-3 font-semibold text-slate-800">
                      SHAP Explanation Details
                    </h4>

                    <div className="xai-table-wrapper">
                      <table className="xai-table">
                        <thead>
                          <tr>
                            <th>Feature</th>
                            <th>Feature Value</th>
                            <th>SHAP Value</th>
                            <th>Impact</th>
                          </tr>
                        </thead>

                        <tbody>
                          {shapData.map((item, index) => {
                            const impactClass = getImpactClass(item.shap_value);

                            return (
                              <tr key={`${item.feature}-${index}`}>
                                <td>{item.displayName}</td>
                                <td>{String(item.displayValue)}</td>
                                <td>{formatContribution(item.shap_value)}</td>
                                <td>
                                  <span className={`xai-impact ${impactClass}`}>
                                    {impactClass === 'approval'
                                      ? 'Supports Approval'
                                      : 'Supports Rejection'}
                                  </span>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </>
              ) : (
                <p className="text-sm text-slate-500">
                  SHAP explanation data is not available.
                </p>
              )}
            </div>

            {/* LIME ANALYSIS */}

            <div className="xai-chart-card">

              <div className="mb-5">
                <h3 className="text-lg font-bold text-slate-800">
                  LIME Local Explanation Analysis
                </h3>
                <p className="mt-1 text-sm text-slate-500">
                  Explains which feature conditions influenced this individual prediction.
                </p>
              </div>

              {limeChartData.length > 0 ? (
                <>
                  <div
                    className="xai-chart-container lime"
                    style={{ height: `${limeChartHeight}px` }}
                  >
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={limeChartData}
                        layout="vertical"
                        margin={{
                          top: 10,
                          right: 35,
                          left: 10,
                          bottom: 10,
                        }}
                      >
                        <CartesianGrid
                          strokeDasharray="3 3"
                          horizontal={false}
                        />

                        <XAxis
                          type="number"
                          tick={{ fontSize: 11 }}
                          tickLine={false}
                        />

                        <YAxis
                          type="category"
                          dataKey="chartLabel"
                          width={300}
                          interval={0}
                          tick={<LimeAxisTick />}
                          tickLine={false}
                          axisLine={false}
                        />

                        <Tooltip
                          labelFormatter={(label) => `Condition: ${label}`}
                          formatter={(value) => [
                            Number(value).toFixed(5),
                            'LIME Weight',
                          ]}
                        />

                        <ReferenceLine x={0} stroke="#A89484" />

                        <Bar
                          dataKey="value"
                          name="LIME Weight"
                          barSize={21}
                          radius={[0, 5, 5, 0]}
                        >
                          {limeChartData.map((item, index) => (
                            <Cell
                              key={`lime-${index}`}
                              fill={item.value >= 0 ? '#F4A261' : '#A89484'}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="xai-legend">
                    <div className="xai-legend-item">
                      <span className="xai-legend-dot approval" />
                      Positive LIME weight
                    </div>
                    <div className="xai-legend-item">
                      <span className="xai-legend-dot rejection" />
                      Negative LIME weight
                    </div>
                  </div>

                  <div className="mt-6">
                    <h4 className="mb-3 font-semibold text-slate-800">
                      LIME Explanation Details
                    </h4>

                    <div className="xai-table-wrapper">
                      <table className="xai-table">
                        <thead>
                          <tr>
                            <th>Feature Condition</th>
                            <th>LIME Weight</th>
                            <th>Impact</th>
                          </tr>
                        </thead>

                        <tbody>
                          {limeData.map((item, index) => {
                            const impactClass = getImpactClass(item.lime_weight);

                            return (
                              <tr key={`${item.feature_condition}-${index}`}>
                                <td>{item.feature_condition}</td>
                                <td>{formatContribution(item.lime_weight)}</td>
                                <td>
                                  <span className={`xai-impact ${impactClass}`}>
                                    {impactClass === 'approval'
                                      ? 'Supports Approval'
                                      : 'Supports Rejection'}
                                  </span>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </>
              ) : (
                <p className="text-sm text-slate-500">
                  LIME explanation data is not available.
                </p>
              )}
            </div>

            {/* EXPLANATION SUMMARY */}

            <div className="xai-summary">
              <div className="flex items-start gap-3">
                <BrainCircuit className="mt-1 h-6 w-6 shrink-0 text-[#F4A261]" />

                <div>
                  <h3 className="font-bold text-[#333333]">
                    Explanation Summary
                  </h3>

                  <p className="mt-2 text-sm leading-6 text-[#777777]">
                    Positive SHAP values indicate contributions toward the
                    Approved class, while negative values indicate contributions
                    toward the Rejected class. LIME weights show local
                    contributions to the Approved class. Education and
                    employment category contributions are grouped to avoid
                    presenting mutually exclusive encoded categories as
                    separate applicant characteristics. These explanations
                    describe model behavior, not cause and effect.
                  </p>
                </div>
              </div>
            </div>

            {/* AI DECISION REASONING */}

            <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFFFF] p-6 shadow-sm">

              <div className="mb-5 flex items-center gap-3">
                <div className="rounded-xl bg-[#FCE8D5] p-2.5">
                  <BrainCircuit className="h-5 w-5 text-[#F4A261]" />
                </div>

                <div>
                  <h3 className="text-xl font-bold text-[#333333]">
                    AI Decision Reasoning
                  </h3>
                  <p className="text-sm text-[#777777]">
                    Important grouped factors that influenced this prediction.
                  </p>
                </div>
              </div>

              {recommendationData.reasons.length > 0 ? (
                <div className="space-y-3">
                  {recommendationData.reasons.map((item, index) => (
                    <div
                      key={`${item.feature}-${index}`}
                      className="rounded-xl border border-[#F3E4D5] bg-[#FFFCF8] p-4"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h4 className="font-semibold text-[#333333]">
                          {index + 1}. {item.title}
                        </h4>

                        <span
                          className={`rounded-full px-3 py-1 text-xs font-semibold border ${
                            item.impact >= 0
                              ? 'border-[#F4A261] bg-[#FCE8D5] text-[#333333]'
                              : 'border-[#F3E4D5] bg-[#FFF5EB] text-[#777777]'
                          }`}
                        >
                          {item.impact >= 0
                            ? 'Positive contribution'
                            : 'Negative contribution'}
                        </span>
                      </div>

                      <p className="mt-2 text-sm leading-6 text-[#777777]">
                        {item.description}
                      </p>

                      <p className="mt-2 text-xs text-[#777777]">
                        SHAP contribution: {formatContribution(item.impact)}
                      </p>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-sm text-[#777777]">
                  No significant feature contributions are available.
                </p>
              )}
            </div>

            {/* DISCLAIMER */}

            <div className="xai-disclaimer">
              <div className="flex items-start gap-2">
                <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" />

                <p className="text-sm leading-6">
                  <strong>Important:</strong> These explanations describe
                  the model's behavior and feature contributions. They do
                  not establish cause and effect, guarantee loan approval,
                  or replace a bank's actual lending decision.
                </p>
              </div>
            </div>

          </div>
        </div>
      )}

    </div>
  );
}

export default NewApplication;
