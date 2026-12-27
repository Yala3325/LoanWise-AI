import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  LOAN_VALIDATION_CONFIG,
  NUMERIC_FIELD_ORDER,
  buildLoanPayload,
  evaluateFormWarnings,
  formatIndianCurrency,
  formatIndianNumber,
  getFieldHint,
  getInitialLoanForm,
  isValidPredictionResponse,
  normalizeCurrencyTypingInput,
  parseApiError,
  validateField,
  validateLoanForm,
} from '../src/utils/loanValidation.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FRONTEND_ROOT = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(FRONTEND_ROOT, '..');

test('frontend and shared validation configs remain strictly synchronized', () => {
  const shared = JSON.parse(
    fs.readFileSync(path.join(REPO_ROOT, 'shared', 'loan_validation_config.json'), 'utf8')
  );
  const frontend = JSON.parse(
    fs.readFileSync(
      path.join(FRONTEND_ROOT, 'src', 'config', 'loanValidationConfig.json'),
      'utf8'
    )
  );
  assert.deepEqual(frontend, shared);
  assert.deepEqual(LOAN_VALIDATION_CONFIG, shared);
});

test('Indian currency formatting formats numbers without rounding or loss', () => {
  assert.equal(formatIndianNumber('0'), '0');
  assert.equal(formatIndianCurrency('60000'), '₹60,000');
  assert.equal(formatIndianCurrency('100000'), '₹1,00,000');
  assert.equal(formatIndianCurrency('1000000'), '₹10,00,000');
  assert.equal(formatIndianCurrency('10000000'), '₹1,00,00,000');
  assert.equal(formatIndianCurrency('100000000'), '₹10,00,00,000');
  assert.equal(formatIndianCurrency('999999999999999999'), '₹9,99,99,99,99,99,99,99,999');
});

test('normalizeCurrencyTypingInput strips formatting on valid digits but preserves invalid input', () => {
  assert.equal(normalizeCurrencyTypingInput('₹1,00,000'), '100000');
  assert.equal(normalizeCurrencyTypingInput('50,00,000'), '5000000');
  assert.equal(normalizeCurrencyTypingInput('1e6'), '1e6');
  assert.equal(normalizeCurrencyTypingInput('60000.5'), '60000.5');
  assert.equal(normalizeCurrencyTypingInput('-500'), '-500');
  assert.equal(normalizeCurrencyTypingInput('abc123'), 'abc123');
});

test('boundary value validation covers min-1, min, mid, max, max+1 for all numeric fields', () => {
  const cases = [
    ['no_of_dependents', -1, 0, 3, 10, 11],
    ['income_annum', 59999, 60000, 500000, 10000000, 10000001],
    ['loan_amount', 9999, 10000, 5000000, 50000000, 50000001],
    ['loan_term', 0, 1, 15, 30, 31],
    ['cibil_score', 299, 300, 650, 900, 901],
    ['residential_assets_value', -1, 0, 5000000, 100000000, 100000001],
    ['commercial_assets_value', -1, 0, 2500000, 100000000, 100000001],
    ['bank_asset_value', -1, 0, 3000000, 100000000, 100000001],
  ];

  assert.equal(cases.length, NUMERIC_FIELD_ORDER.length);

  for (const [field, lowBad, minOk, midOk, maxOk, highBad] of cases) {
    assert.notEqual(validateField(field, String(lowBad)), '', `${field} min-1 should fail`);
    assert.equal(validateField(field, String(minOk)), '', `${field} min should pass`);
    assert.equal(validateField(field, String(midOk)), '', `${field} mid should pass`);
    assert.equal(validateField(field, String(maxOk)), '', `${field} max should pass`);
    assert.notEqual(validateField(field, String(highBad)), '', `${field} max+1 should fail`);
  }
});

test('rejects empty, invalid categorical, alphabetic, special chars, decimals, scientific notation, NaN, Infinity, booleans, and oversized numbers', () => {
  assert.equal(validateField('education', ''), 'Please select your education status.');
  assert.equal(validateField('education', 'Doctorate'), 'Please select your education status.');
  assert.equal(validateField('self_employed', ''), 'Please select your employment status.');
  assert.equal(validateField('self_employed', 'Maybe'), 'Please select your employment status.');

  const badNumericInputs = [
    '',
    '   ',
    '-10',
    'abc',
    '100@',
    '60000.5',
    '60000.0',
    '1e6',
    'NaN',
    'Infinity',
    '-Infinity',
    '99999999999999999999999',
    true,
    false,
    null,
    undefined,
  ];

  for (const bad of badNumericInputs) {
    assert.notEqual(
      validateField('income_annum', bad),
      '',
      `Expected income_annum=${String(bad)} to fail`
    );
  }
});

test('buildLoanPayload converts valid strings to raw integers without formatting characters and blocks invalid forms', () => {
  const validForm = getInitialLoanForm();
  const validation = validateLoanForm(validForm);
  assert.equal(validation.isValid, true);

  const payload = buildLoanPayload(validForm);
  assert.equal(payload.income_annum, 5000000);
  assert.equal(typeof payload.income_annum, 'number');
  assert.equal(payload.education, 'Graduate');

  const invalidForm = { ...validForm, cibil_score: '299', income_annum: '59999' };
  const badValidation = validateLoanForm(invalidForm);
  assert.equal(badValidation.isValid, false);
  assert.equal(badValidation.firstInvalidField, 'income_annum');
  assert.throws(() => buildLoanPayload(invalidForm));
});

test('evaluateFormWarnings handles zero assets safely and flags out-of-distribution values', () => {
  const form = {
    ...getInitialLoanForm(),
    income_annum: '60000',
    loan_amount: '40000000',
    loan_term: '30',
    residential_assets_value: '0',
    commercial_assets_value: '0',
    bank_asset_value: '0',
  };
  const trainingRanges = {
    income_annum: { min: 200000, max: 9900000 },
    loan_amount: { min: 300000, max: 39500000 },
    loan_term: { min: 2, max: 20 },
  };

  const warnings = evaluateFormWarnings(form, trainingRanges);
  assert.ok(warnings.financialWarnings.length >= 2);
  assert.ok(warnings.modelReliabilityWarnings.length >= 3);
  assert.ok(warnings.fieldWarnings.income_annum);
  assert.ok(warnings.fieldWarnings.loan_amount);
  assert.ok(warnings.fieldWarnings.loan_term);
});

test('dynamic field hints reflect centralized configuration limits', () => {
  assert.equal(getFieldHint('income_annum'), 'Min ₹60,000 • Max ₹1,00,00,000');
  assert.equal(getFieldHint('cibil_score'), 'Score between 300 and 900');
});

test('parseApiError handles 422 field mapping, network failure, timeout, 503, 500, and malformed responses', () => {
  const err422 = parseApiError({
    response: {
      status: 422,
      data: {
        message: 'Annual income must be between ₹60,000 and ₹1,00,00,000.',
        errors: [
          {
            field: 'income_annum',
            error_code: 'BELOW_MINIMUM',
            message: 'Annual income must be between ₹60,000 and ₹1,00,00,000.',
          },
        ],
      },
    },
  });
  assert.equal(err422.fieldErrors.income_annum, 'Annual income must be between ₹60,000 and ₹1,00,00,000.');
  assert.equal(err422.retryable, false);

  const errTimeout = parseApiError({ code: 'ECONNABORTED', message: 'timeout exceeded' });
  assert.equal(errTimeout.bannerTitle, 'Request Timed Out');
  assert.equal(errTimeout.retryable, true);

  const errNetwork = parseApiError({ message: 'Network Error' });
  assert.equal(errNetwork.bannerTitle, 'Backend Unavailable');
  assert.equal(errNetwork.retryable, true);

  const err503 = parseApiError({ response: { status: 503, data: { detail: 'Model unavailable' } } });
  assert.equal(err503.bannerTitle, 'Service Temporarily Unavailable');
  assert.equal(err503.retryable, true);

  const err500 = parseApiError({ response: { status: 500, data: { detail: 'Traceback /secret/path' } } });
  assert.equal(err500.bannerTitle, 'System Error');
  assert.ok(!err500.bannerMessage.includes('/secret/path'));

  assert.equal(isValidPredictionResponse(null), false);
  assert.equal(isValidPredictionResponse({ prediction: 'Maybe' }), false);
  assert.equal(
    isValidPredictionResponse({
      prediction: 'Approved',
      approval_probability: 95.5,
      rejection_probability: 4.5,
    }),
    true
  );
});
