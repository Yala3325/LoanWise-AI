import assert from 'node:assert/strict';
import test from 'node:test';

import {
  buildEmiComparisonMatrix,
  calculateFinancialStress,
  calculateReducingBalanceEmi,
} from '../src/utils/financialCalculators.js';

test('calculateReducingBalanceEmi computes exact standard reducing-balance EMI and DTI', () => {
  // ₹10,00,000 at 12% p.a. (1% monthly) for 12 months => EMI = 88,848.79
  const res = calculateReducingBalanceEmi({
    principal: 1000000,
    annualRatePct: 12,
    tenureYears: 1,
    monthlyIncome: 200000,
    existingMonthlyEmis: 11151.21,
    monthlyExpenses: 40000,
  });

  assert.equal(res.isZeroInterest, false);
  assert.ok(Math.abs(res.monthlyEmi - 88848.79) < 0.05);
  assert.ok(res.totalInterest > 66000 && res.totalInterest < 66300);
  assert.equal(res.yearlySchedule.length, 1);
  assert.equal(res.yearlySchedule[0].closingBalance, 0);
  assert.ok(Math.abs(res.debtToIncomePct - 50) < 0.05);
  assert.ok(Math.abs(res.remainingMonthlyIncome - 60000) < 0.1);
});

test('calculateReducingBalanceEmi handles 0% zero-interest loans cleanly without NaN', () => {
  const res = calculateReducingBalanceEmi({
    principal: 1200000,
    annualRatePct: 0,
    tenureYears: 1,
    monthlyIncome: 150000,
    existingMonthlyEmis: 0,
    monthlyExpenses: 30000,
  });

  assert.equal(res.isZeroInterest, true);
  assert.equal(res.monthlyEmi, 100000);
  assert.equal(res.totalInterest, 0);
  assert.equal(res.totalRepayment, 1200000);
  assert.equal(res.remainingMonthlyIncome, 20000);
  assert.equal(res.interestSharePct, 0);
});

test('buildEmiComparisonMatrix generates baseline and alternative tenure/rate combinations', () => {
  const matrix = buildEmiComparisonMatrix({
    principal: 2500000,
    annualRatePct: 9.5,
    tenureYears: 10,
    monthlyIncome: 150000,
  });

  assert.ok(matrix.length >= 6);
  const baselines = matrix.filter((r) => r.isBaseline);
  assert.equal(baselines.length, 1);
  assert.equal(baselines[0].tenureYears, 10);
});

test('calculateFinancialStress models shocks, EMI changes, DTI increases, and negative balance flags', () => {
  const stress = calculateFinancialStress({
    principal: 4000000,
    baseAnnualRatePct: 9.5,
    tenureYears: 10,
    baseMonthlyIncome: 100000,
    baseExistingEmis: 10000,
    baseMonthlyExpenses: 30000,
    incomeReductionPct: 30,
    expenseIncreasePct: 20,
    rateHikePct: 2.5,
    additionalMonthlyDebt: 5000,
    disruptionMonths: 3,
  });

  assert.equal(stress.stressed.monthlyIncome, 70000);
  assert.equal(stress.stressed.monthlyExpenses, 36000);
  assert.ok(stress.stressed.monthlyEmi > stress.baseline.monthlyEmi);
  assert.ok(stress.deltas.monthlyEmiDelta > 0);
  assert.equal(stress.hasNegativeBalance, true);
  assert.ok(stress.stressed.remainingMonthlyIncome < 0);
  assert.ok(stress.deltas.cumulativeDisruptionGap > 0);
  assert.ok(stress.observations.some((o) => o.severity === 'critical'));
});
