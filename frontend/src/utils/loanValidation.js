import validationConfig from '../config/loanValidationConfig.json' with { type: 'json' };

export const LOAN_VALIDATION_CONFIG = validationConfig;
export const FIELD_RULES = validationConfig.fields;
export const CONSISTENCY_THRESHOLDS = validationConfig.consistency_thresholds;

export const ASSET_FIELD_NAMES = [
  'residential_assets_value',
  'commercial_assets_value',
  'bank_asset_value',
];

export const CATEGORICAL_FIELD_ORDER = ['education', 'self_employed'];

export const NUMERIC_FIELD_ORDER = [
  'no_of_dependents',
  'income_annum',
  'loan_amount',
  'loan_term',
  'cibil_score',
  'residential_assets_value',
  'commercial_assets_value',
  'bank_asset_value',
];

/**
 * Format a whole number string or integer using the Indian numbering system
 * without floating-point rounding or precision loss.
 */
export function formatIndianNumber(value) {
  if (value === null || value === undefined || value === '') return '';
  const raw = String(value).trim();
  if (!/^-?\d+$/.test(raw)) return '';

  const isNegative = raw.startsWith('-');
  const digits = isNegative ? raw.slice(1) : raw;
  if (digits.length <= 3) {
    return `${isNegative ? '-' : ''}${digits}`;
  }

  const lastThree = digits.slice(-3);
  const rest = digits.slice(0, -3);
  const groupedRest = rest.replace(/\B(?=(\d{2})+(?!\d))/g, ',');
  return `${isNegative ? '-' : ''}${groupedRest},${lastThree}`;
}

/**
 * Format a whole number as Indian Rupees (e.g. 100000 -> ₹1,00,000).
 */
export function formatIndianCurrency(value) {
  const formatted = formatIndianNumber(value);
  return formatted ? `₹${formatted}` : '';
}

/**
 * Normalize pasted or edited Indian currency strings ONLY when they contain
 * valid digits alongside currency symbols/commas/spaces. Any invalid characters,
 * decimals, scientific notation, or signs are preserved verbatim so validation
 * reports them instead of silently altering user input.
 */
export function normalizeCurrencyTypingInput(rawInput) {
  if (typeof rawInput !== 'string') return String(rawInput ?? '');
  const trimmed = rawInput.trim();
  if (trimmed === '') return '';
  if (/^[₹,\s\d]+$/.test(trimmed)) {
    const digitsOnly = trimmed.replace(/[₹,\s]/g, '');
    return digitsOnly;
  }
  return rawInput;
}

/**
 * Build initial form state from the centralized configuration defaults.
 */
export function getInitialLoanForm(config = LOAN_VALIDATION_CONFIG) {
  const form = {};
  for (const [fieldName, rule] of Object.entries(config.fields)) {
    form[fieldName] = String(rule.default ?? '');
  }
  return form;
}

/**
 * Dynamically render a message template with min/max placeholders from config.
 */
export function formatRuleMessage(fieldName, key, config = LOAN_VALIDATION_CONFIG) {
  const rule = config.fields[fieldName];
  if (!rule) return 'Invalid value.';

  const template = rule.messages?.[key] || '';
  if (rule.type !== 'integer') {
    return template;
  }

  const minFormatted = rule.is_currency
    ? formatIndianCurrency(rule.min)
    : formatIndianNumber(rule.min);
  const maxFormatted = rule.is_currency
    ? formatIndianCurrency(rule.max)
    : formatIndianNumber(rule.max);

  return template
    .replaceAll('{min}', String(rule.min))
    .replaceAll('{max}', String(rule.max))
    .replaceAll('{min_formatted}', minFormatted)
    .replaceAll('{max_formatted}', maxFormatted);
}

/**
 * Dynamically render the min/max hint text for a numeric field.
 */
export function getFieldHint(fieldName, config = LOAN_VALIDATION_CONFIG) {
  const rule = config.fields[fieldName];
  if (!rule || rule.type !== 'integer' || !rule.hint) return '';

  const minFormatted = rule.is_currency
    ? formatIndianCurrency(rule.min)
    : formatIndianNumber(rule.min);
  const maxFormatted = rule.is_currency
    ? formatIndianCurrency(rule.max)
    : formatIndianNumber(rule.max);

  return rule.hint
    .replaceAll('{min}', String(rule.min))
    .replaceAll('{max}', String(rule.max))
    .replaceAll('{min_formatted}', minFormatted)
    .replaceAll('{max_formatted}', maxFormatted);
}

/**
 * Validate a single form field strictly without mutating, clamping, or coercing invalid input.
 */
export function validateField(fieldName, rawValue, config = LOAN_VALIDATION_CONFIG) {
  const rule = config.fields[fieldName];
  if (!rule) return '';

  if (rule.type === 'categorical') {
    if (
      rawValue === null ||
      rawValue === undefined ||
      typeof rawValue !== 'string' ||
      rawValue.trim() === ''
    ) {
      return formatRuleMessage(fieldName, 'required', config);
    }
    if (!rule.accepted_values.includes(rawValue)) {
      return formatRuleMessage(fieldName, 'invalid_choice', config);
    }
    return '';
  }

  // Integer field validation
  if (rawValue === null || rawValue === undefined || typeof rawValue === 'boolean') {
    return formatRuleMessage(fieldName, 'required', config);
  }

  if (typeof rawValue === 'number') {
    if (!Number.isFinite(rawValue)) {
      return formatRuleMessage(fieldName, 'type', config);
    }
    if (!Number.isInteger(rawValue)) {
      return formatRuleMessage(fieldName, 'integer', config);
    }
    if (rawValue < rule.min || rawValue > rule.max) {
      return formatRuleMessage(fieldName, 'range', config);
    }
    return '';
  }

  if (typeof rawValue !== 'string') {
    return formatRuleMessage(fieldName, 'type', config);
  }

  const trimmed = rawValue.trim();
  if (trimmed === '') {
    return formatRuleMessage(fieldName, 'required', config);
  }

  const lower = trimmed.toLowerCase();
  if (
    lower === 'nan' ||
    lower === 'inf' ||
    lower === '+inf' ||
    lower === '-inf' ||
    lower === 'infinity' ||
    lower === '+infinity' ||
    lower === '-infinity'
  ) {
    return formatRuleMessage(fieldName, 'type', config);
  }

  // Reject decimals or scientific notation explicitly
  if (trimmed.includes('.') || lower.includes('e')) {
    return formatRuleMessage(fieldName, 'integer', config);
  }

  // Reject alphabetic or special characters (only optional leading '-' + digits allowed)
  if (!/^-?\d+$/.test(trimmed)) {
    return formatRuleMessage(fieldName, 'type', config);
  }

  // Compare arbitrarily large integers safely using BigInt before Number conversion
  let bigVal;
  try {
    bigVal = BigInt(trimmed);
  } catch {
    return formatRuleMessage(fieldName, 'type', config);
  }

  const bigMin = BigInt(rule.min);
  const bigMax = BigInt(rule.max);
  if (bigVal < bigMin || bigVal > bigMax) {
    return formatRuleMessage(fieldName, 'range', config);
  }

  const numVal = Number(trimmed);
  if (!Number.isSafeInteger(numVal)) {
    return formatRuleMessage(fieldName, 'range', config);
  }

  return '';
}

/**
 * Validate the entire loan form and return { isValid, errors, firstInvalidField }.
 */
export function validateLoanForm(formData, config = LOAN_VALIDATION_CONFIG) {
  const errors = {};
  const orderedFields = [...CATEGORICAL_FIELD_ORDER, ...NUMERIC_FIELD_ORDER];

  for (const fieldName of orderedFields) {
    const msg = validateField(fieldName, formData?.[fieldName], config);
    if (msg) {
      errors[fieldName] = msg;
    }
  }

  const firstInvalidField = orderedFields.find((f) => Boolean(errors[f])) || null;
  return {
    isValid: Object.keys(errors).length === 0,
    errors,
    firstInvalidField,
  };
}

/**
 * Build a clean API payload containing raw numeric integers and valid categorical strings.
 * Throws if validation fails so invalid inputs can never reach the API.
 */
export function buildLoanPayload(formData, config = LOAN_VALIDATION_CONFIG) {
  const validation = validateLoanForm(formData, config);
  if (!validation.isValid) {
    throw new Error('Cannot build loan payload from invalid form inputs.');
  }

  const payload = {};
  for (const [fieldName, rule] of Object.entries(config.fields)) {
    const value = formData[fieldName];
    if (rule.type === 'integer') {
      payload[fieldName] = Number.parseInt(String(value).trim(), 10);
    } else {
      payload[fieldName] = value;
    }
  }
  return payload;
}

/**
 * Evaluate non-blocking financial consistency and dataset-range warnings
 * for valid (or partially valid) inputs in the UI.
 */
export function evaluateFormWarnings(
  formData,
  trainingRanges = {},
  config = LOAN_VALIDATION_CONFIG
) {
  const fieldWarnings = {};
  const financialWarnings = [];
  const modelReliabilityWarnings = [];

  // Check per-field training distribution bounds when field itself is valid
  for (const fieldName of NUMERIC_FIELD_ORDER) {
    const err = validateField(fieldName, formData?.[fieldName], config);
    if (err) continue;

    const stat = trainingRanges?.[fieldName];
    if (!stat || stat.min === undefined || stat.max === undefined) continue;

    const numVal = Number.parseInt(String(formData[fieldName]).trim(), 10);
    const rule = config.fields[fieldName];
    const fmt = rule.is_currency ? formatIndianCurrency : formatIndianNumber;

    if (numVal < stat.min) {
      const msg = `Below training dataset min (${fmt(stat.min)}). Prediction reliability may be reduced.`;
      fieldWarnings[fieldName] = msg;
      modelReliabilityWarnings.push(`${rule.label}: ${msg}`);
    } else if (numVal > stat.max) {
      const msg = `Above training dataset max (${fmt(stat.max)}). Prediction reliability may be reduced.`;
      fieldWarnings[fieldName] = msg;
      modelReliabilityWarnings.push(`${rule.label}: ${msg}`);
    }
  }

  // Financial consistency ratios (only when relevant fields are valid)
  const incomeValid = !validateField('income_annum', formData?.income_annum, config);
  const loanValid = !validateField('loan_amount', formData?.loan_amount, config);
  const termValid = !validateField('loan_term', formData?.loan_term, config);

  const assetsValid = ASSET_FIELD_NAMES.every(
    (name) => !validateField(name, formData?.[name], config)
  );

  if (incomeValid && loanValid) {
    const income = Number.parseInt(String(formData.income_annum).trim(), 10);
    const loanAmount = Number.parseInt(String(formData.loan_amount).trim(), 10);
    const thresholds = config.consistency_thresholds;
    const loanToIncome = loanAmount / income;

    if (loanToIncome > thresholds.high_loan_to_income_ratio) {
      financialWarnings.push(
        `Loan-to-annual-income ratio is ${loanToIncome.toFixed(2)}x, which is unusually high.`
      );
    } else if (loanToIncome > thresholds.elevated_loan_to_income_ratio) {
      financialWarnings.push(
        `Loan-to-annual-income ratio is ${loanToIncome.toFixed(2)}x (elevated leverage).`
      );
    }

    if (termValid) {
      const term = Number.parseInt(String(formData.loan_term).trim(), 10);
      const r = thresholds.assumed_annual_interest_rate / 12;
      const n = term * 12;
      const factor = (1 + r) ** n;
      const annualEmi = ((loanAmount * r * factor) / Math.max(factor - 1, 1e-6)) * 12;
      const emiRatio = annualEmi / income;
      if (emiRatio > thresholds.high_emi_to_income_ratio) {
        financialWarnings.push(
          `Estimated annual EMI consumes ${(emiRatio * 100).toFixed(0)}% of annual income.`
        );
      }
    }

    if (assetsValid) {
      const totalAssets = ASSET_FIELD_NAMES.reduce(
        (sum, name) => sum + Number.parseInt(String(formData[name]).trim(), 10),
        0
      );
      if (totalAssets === 0 && loanAmount > income) {
        financialWarnings.push(
          'Zero declared assets while requested loan exceeds annual income.'
        );
      } else if (totalAssets > 0 && loanAmount / totalAssets > thresholds.high_loan_to_assets_ratio) {
        financialWarnings.push(
          `Requested loan (${formatIndianCurrency(loanAmount)}) exceeds ${thresholds.high_loan_to_assets_ratio}x total declared assets (${formatIndianCurrency(totalAssets)}).`
        );
      }
    }

    if (loanAmount >= thresholds.high_loan_amount_threshold) {
      financialWarnings.push(
        `Loan amount (${formatIndianCurrency(loanAmount)}) falls in the high-value lending bracket.`
      );
    }
  }

  return {
    fieldWarnings,
    financialWarnings,
    modelReliabilityWarnings,
  };
}

/**
 * Map backend API errors (422 field validation, network, timeout, 503, 500, malformed response)
 * into user-friendly UI messages and field-level error mappings without exposing internals.
 */
export function parseApiError(err) {
  if (!err) {
    return {
      bannerTitle: 'Request Failed',
      bannerMessage: 'An unexpected error occurred. Please try again.',
      fieldErrors: {},
      retryable: true,
    };
  }

  // Timeout
  if (err.code === 'ECONNABORTED' || String(err.message || '').toLowerCase().includes('timeout')) {
    return {
      bannerTitle: 'Request Timed Out',
      bannerMessage:
        'The prediction request took too long to respond. Your entries are preserved—please retry.',
      fieldErrors: {},
      retryable: true,
    };
  }

  // Network / backend unreachable
  if (!err.response) {
    return {
      bannerTitle: 'Backend Unavailable',
      bannerMessage:
        'Unable to reach the LoanWise API server. Please ensure the backend service is running and try again.',
      fieldErrors: {},
      retryable: true,
    };
  }

  const { status, data } = err.response;

  // Standardized 422 validation error mapping
  if (status === 422) {
    const fieldErrors = {};
    if (Array.isArray(data?.errors)) {
      for (const item of data.errors) {
        if (item?.field && item?.field !== 'request' && item?.message) {
          fieldErrors[item.field] = item.message;
        }
      }
    } else if (Array.isArray(data?.detail)) {
      for (const item of data.detail) {
        const loc = Array.isArray(item?.loc) ? item.loc : [];
        const field = loc[loc.length - 1];
        if (field && item?.msg) {
          fieldErrors[field] = String(item.msg).replace(/^Value error,\s*/i, '');
        }
      }
    }

    const firstMsg =
      (typeof data?.message === 'string' && data.message) ||
      (typeof data?.detail === 'string' && data.detail) ||
      Object.values(fieldErrors)[0] ||
      'Please correct the highlighted application fields.';

    return {
      bannerTitle: 'Input Validation Error',
      bannerMessage: firstMsg,
      fieldErrors,
      retryable: false,
    };
  }

  if (status === 401 || status === 403) {
    return {
      bannerTitle: 'Session or Permission Error',
      bannerMessage:
        (typeof data?.detail === 'string' && data.detail) ||
        'Your session could not be verified. Please refresh or sign in again.',
      fieldErrors: {},
      retryable: true,
    };
  }

  if (status === 503) {
    return {
      bannerTitle: 'Service Temporarily Unavailable',
      bannerMessage:
        (typeof data?.detail === 'string' && data.detail) ||
        'The prediction or database service is temporarily unavailable. Please try again shortly.',
      fieldErrors: {},
      retryable: true,
    };
  }

  if (status >= 500) {
    return {
      bannerTitle: 'System Error',
      bannerMessage:
        'A server error prevented evaluating your application. Your inputs have been preserved—please retry.',
      fieldErrors: {},
      retryable: true,
    };
  }

  return {
    bannerTitle: 'Request Error',
    bannerMessage:
      (typeof data?.message === 'string' && data.message) ||
      (typeof data?.detail === 'string' && data.detail) ||
      'Unable to process your application. Please review your entries and try again.',
    fieldErrors: {},
    retryable: true,
  };
}

/**
 * Validate that an API response from /explain or /predict has the expected structure.
 */
export function isValidPredictionResponse(data) {
  return (
    Boolean(data) &&
    typeof data === 'object' &&
    (data.prediction === 'Approved' || data.prediction === 'Rejected') &&
    Number.isFinite(Number(data.approval_probability)) &&
    Number.isFinite(Number(data.rejection_probability))
  );
}
