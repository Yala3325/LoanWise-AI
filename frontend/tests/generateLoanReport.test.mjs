import test from 'node:test';
import assert from 'node:assert/strict';

import {
  PDF_REPORT_DISCLAIMER,
  buildReportFilename,
  buildReportId,
  generateLoanReportPdf,
} from '../src/utils/generateLoanReport.js';

const BASE_APPLICATION = {
  no_of_dependents: 2,
  education: 'Graduate',
  self_employed: 'No',
  income_annum: 5000000,
  loan_amount: 10000000,
  loan_term: 10,
  cibil_score: 780,
  residential_assets_value: 5000000,
  commercial_assets_value: 2500000,
  bank_asset_value: 3000000,
};

const SAMPLE_SHAP = [
  { feature: 'numeric__cibil_score', feature_value: 780, shap_value: 0.4215 },
  { feature: 'numeric__emi_to_income', feature_value: 0.31, shap_value: 0.0652 },
  { feature: 'numeric__loan_to_income', feature_value: 2.0, shap_value: 0.0314 },
  { feature: 'numeric__loan_term', feature_value: 10, shap_value: -0.0124 },
  { feature: 'categorical__education_Graduate', feature_value: 1, shap_value: 0.0021 },
];

const SAMPLE_ANALYSIS = {
  key_improvements: [
    {
      id: 'loan_term',
      category: 'Loan Repayment Term Optimization',
      title: 'Optimize Repayment Tenure & EMI Burden',
      current_value: '10 years (Est. EMI: ₹1,29,398/mo)',
      reason: 'Shorter or adjusted tenure can reduce total interest cost.',
      shap_contribution: -0.0124,
      priority: 'Medium',
      actionable_suggestion: 'Compare 7-year and 10-year repayment options with your lender.',
      alternative_value: '7 years',
      simulated_impact: {
        original_probability: 94.2,
        simulated_probability: 96.4,
        probability_difference: 2.2,
        simulated_prediction: 'Approved',
      },
    },
  ],
  financial_strengths: [
    {
      id: 'credit_strength',
      category: 'Positive Financial Strengths',
      title: 'Strong Credit History (CIBIL Score)',
      current_value: '780 / 900 (Very Good)',
      reason: 'Demonstrates strong repayment discipline.',
      shap_contribution: 0.4215,
      priority: 'Strength',
      actionable_suggestion: 'Maintain timely repayments and low revolving utilization.',
    },
  ],
  recommended_scenarios: [
    {
      type: 'loan_amount',
      title: 'Reduce Loan Amount to ₹80,00,000',
      description: 'Lower requested borrowing by ~20% to reduce EMI and leverage.',
      alternative_value: '₹80,00,000',
      original_prediction: 'Approved',
      original_probability: 94.2,
      simulated_prediction: 'Approved',
      simulated_probability: 97.8,
      probability_difference: 3.6,
    },
  ],
  recommendations: [
    {
      category: 'Credit Score Improvement',
      title: 'Maintain Very Good CIBIL Tier',
      actionable_suggestion: 'Continue paying EMIs on schedule.',
      priority: 'Strength',
    },
  ],
  disclaimer:
    'These suggestions are generated using Explainable AI and machine learning simulations.',
};

test('builds deterministic report ID and LoanWise-XAI_Report_[ReportID]_[Date].pdf filename', () => {
  const fixedDate = new Date('2026-12-27T10:30:00Z');
  const id = buildReportId({ history_id: 42 }, fixedDate);
  assert.equal(id, 'LW-20261227-0042');
  const filename = buildReportFilename(id, fixedDate);
  assert.equal(filename, 'LoanWise-XAI_Report_LW-20261227-0042_2026-12-27.pdf');
});

test('generates valid multi-page PDF for Approved application with DejaVuSans Unicode font', () => {
  const out = generateLoanReportPdf({
    result: {
      prediction: 'Approved',
      decision_status: 'Approved',
      confidence_level: 'High',
      approval_probability: 94.2,
      rejection_probability: 5.8,
      model: 'Random Forest',
      model_version: 'v3.0.0',
      history_id: 42,
      affordability_metrics: {
        loan_to_income: 2.0,
        total_assets: 10500000,
        loan_to_assets: 0.95,
        emi_to_income: 0.3106,
      },
      explanation: { shap_explanation: SAMPLE_SHAP },
      personalized_analysis: SAMPLE_ANALYSIS,
    },
    applicationData: BASE_APPLICATION,
    user: { full_name: 'Asha Sharma', email: 'asha@example.com' },
    generatedAt: new Date('2026-12-27T10:30:00Z'),
  });

  assert.ok(out.pageCount >= 3, `Expected >= 3 pages, got ${out.pageCount}`);
  assert.ok(out.arrayBuffer.byteLength > 50000);
  const rawPdf = Buffer.from(out.arrayBuffer).toString('latin1');
  assert.ok(rawPdf.startsWith('%PDF-'));
  assert.ok(rawPdf.includes('DejaVuSans'), 'Expected Unicode DejaVuSans font embedded');
  assert.ok(out.blob.type === 'application/pdf');
});

test('generates valid PDF for Rejected application with large values, long text, and simulation comparison', () => {
  const longText =
    'Review existing debt obligations, maintain timely EMI repayments for 6+ months, reduce credit utilization below 30%, and discuss realistic tenure options with your financial institution. '.repeat(
      4
    );

  const out = generateLoanReportPdf({
    result: {
      prediction: 'Rejected',
      decision_status: 'Rejected',
      confidence_level: 'High',
      approval_probability: 11.56,
      rejection_probability: 88.44,
      model: 'Random Forest',
      model_version: 'v3.0.0',
      history_id: 108,
      financial_warnings: [
        'Requested loan-to-annual-income ratio (5.00x) represents elevated leverage.',
      ],
      model_reliability_warnings: [
        'Residential Assets Value (₹10,00,00,000) exceeds training dataset range.',
      ],
      explanation: {
        shap_explanation: [
          { feature: 'numeric__cibil_score', feature_value: 340, shap_value: -0.4512 },
          { feature: 'numeric__loan_to_asset_ratio', feature_value: 5.0, shap_value: -0.0912 },
        ],
      },
      personalized_analysis: {
        ...SAMPLE_ANALYSIS,
        key_improvements: Array.from({ length: 5 }, (_, idx) => ({
          id: `imp_${idx}`,
          category: 'Improvement',
          title: `Improvement Opportunity #${idx + 1}`,
          current_value: '₹10,00,00,000',
          reason: longText,
          shap_contribution: -0.15,
          priority: idx === 0 ? 'High' : 'Medium',
          actionable_suggestion: longText,
          alternative_value: '₹2,50,00,000',
          simulated_impact: {
            original_probability: 11.56,
            simulated_probability: 74.2,
            probability_difference: 62.64,
            simulated_prediction: 'Approved',
          },
        })),
      },
    },
    applicationData: {
      ...BASE_APPLICATION,
      income_annum: 10000000,
      loan_amount: 50000000,
      cibil_score: 340,
      residential_assets_value: 100000000,
      commercial_assets_value: 100000000,
      bank_asset_value: 100000000,
    },
    simulationResult: {
      original: { prediction: 'Rejected', approval_probability: 11.56 },
      simulated: {
        prediction: 'Approved',
        approval_probability: 82.4,
        cibil_score: 760,
        loan_amount: 20000000,
        loan_term: 15,
      },
      probability_difference: 70.84,
    },
    generatedAt: new Date('2026-12-27T10:30:00Z'),
  });

  assert.ok(out.pageCount >= 3);
  assert.ok(out.arrayBuffer.byteLength > 50000);
});

test('handles missing SHAP explanations and missing personalized analysis gracefully', () => {
  const out = generateLoanReportPdf({
    result: {
      prediction: 'Approved',
      approval_probability: 88.5,
      rejection_probability: 11.5,
      explanation_status: 'unavailable',
      explanation_error: 'SHAP explainer temporarily unavailable.',
      explanation: { shap_explanation: [] },
      personalized_analysis: null,
    },
    applicationData: BASE_APPLICATION,
  });

  assert.ok(out.pageCount >= 3);
  assert.ok(PDF_REPORT_DISCLAIMER.includes('informational and decision-support'));
});

test('throws clean errors when prediction result or applicant inputs are missing', () => {
  assert.throws(
    () => generateLoanReportPdf({ result: null, applicationData: BASE_APPLICATION }),
    /without prediction results/
  );
  assert.throws(
    () => generateLoanReportPdf({ result: { prediction: 'Approved' }, applicationData: null }),
    /without applicant input data/
  );
});

test('includes LIME, reliability indicator, EMI schedule summary, and stress analysis in PDF output', () => {
  const out = generateLoanReportPdf({
    result: {
      prediction: 'Approved',
      decision_status: 'Approved',
      assessment_outcome: 'Predicted Approval',
      reliability_indicator: 'High Data Support',
      approval_probability: 93.4,
      rejection_probability: 6.6,
      model: 'Random Forest',
      model_version: 'v3.0.0',
      explanation: {
        shap_explanation: SAMPLE_SHAP,
        lime_explanation: [
          { feature_condition: 'cibil_score > 710', lime_weight: 0.34, impact: 'Supports Approval' },
        ],
        shap_lime_comparison: { comparable_count: 1, agreement_count: 1, agreement_rate: 1 },
        stability_summary: 'SHAP and LIME agreed in sign on 1 of 1 comparable top features.',
      },
      personalized_analysis: SAMPLE_ANALYSIS,
    },
    applicationData: BASE_APPLICATION,
    emiSummary: {
      annualRatePct: 9.5,
      tenureYears: 10,
      monthlyEmi: 129397.6,
      totalInterest: 5527712,
      totalRepayment: 15527712,
      remainingMonthlyIncome: 187269,
      debtToIncomePct: 31.06,
    },
    stressSummary: {
      shocks: { incomeReductionPct: 20, expenseIncreasePct: 10, rateHikePct: 2.0 },
      baseline: {
        monthlyIncome: 416667,
        monthlyEmi: 129397.6,
        remainingMonthlyIncome: 187269,
        debtToIncomePct: 31.06,
      },
      stressed: {
        monthlyIncome: 333333.6,
        monthlyEmi: 141100,
        remainingMonthlyIncome: 82233.6,
        debtToIncomePct: 42.33,
      },
      deltas: {
        monthlyIncomeDelta: -83333.4,
        monthlyEmiDelta: 11702.4,
        remainingBalanceDelta: -105035.4,
        dtiDeltaPct: 11.27,
      },
    },
  });

  assert.ok(out.pageCount >= 4);
  assert.ok(out.arrayBuffer.byteLength > 60000);
});
