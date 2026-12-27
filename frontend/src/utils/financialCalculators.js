/**
 * Pure reducing-balance EMI, affordability, and financial stress shock calculators.
 * Kept strictly independent of ML model inference unless explicitly trained on those features.
 */

export const roundCurrency = (value) => Math.round((Number(value) || 0) * 100) / 100;

export function calculateReducingBalanceEmi({
  principal = 0,
  annualRatePct = 9.5,
  tenureYears = 10,
  monthlyIncome = 0,
  existingMonthlyEmis = 0,
  monthlyExpenses = 0,
}) {
  const P = Math.max(0, Number(principal) || 0);
  const ratePct = Math.max(0, Number(annualRatePct) || 0);
  const years = Math.max(1, Math.min(40, Number(tenureYears) || 1));
  const income = Math.max(0, Number(monthlyIncome) || 0);
  const existingEmis = Math.max(0, Number(existingMonthlyEmis) || 0);
  const expenses = Math.max(0, Number(monthlyExpenses) || 0);

  const totalMonths = Math.max(1, Math.round(years * 12));
  const monthlyRate = ratePct / 12 / 100;

  let monthlyEmi = 0;
  if (P > 0) {
    if (monthlyRate === 0) {
      monthlyEmi = P / totalMonths;
    } else {
      const factor = Math.pow(1 + monthlyRate, totalMonths);
      monthlyEmi = (P * monthlyRate * factor) / (factor - 1);
    }
  }

  const totalRepayment = monthlyEmi * totalMonths;
  const totalInterest = Math.max(0, totalRepayment - P);
  const totalMonthlyDebt = monthlyEmi + existingEmis;
  const remainingMonthlyIncome = income - totalMonthlyDebt - expenses;
  const debtToIncomePct = income > 0 ? (totalMonthlyDebt / income) * 100 : null;
  const emiToIncomePct = income > 0 ? (monthlyEmi / income) * 100 : null;

  // Generate month-by-month amortization and aggregate yearly schedule
  const monthlySchedule = [];
  const yearlySchedule = [];
  let balance = P;
  let yearInterest = 0;
  let yearPrincipal = 0;

  for (let m = 1; m <= totalMonths; m += 1) {
    const interestComp = monthlyRate === 0 ? 0 : balance * monthlyRate;
    const principalComp = Math.min(balance, Math.max(0, monthlyEmi - interestComp));
    balance = Math.max(0, balance - principalComp);
    yearInterest += interestComp;
    yearPrincipal += principalComp;

    if (m <= 24 || m === totalMonths) {
      monthlySchedule.push({
        month: m,
        emi: roundCurrency(monthlyEmi),
        principal: roundCurrency(principalComp),
        interest: roundCurrency(interestComp),
        closingBalance: roundCurrency(balance),
      });
    }

    if (m % 12 === 0 || m === totalMonths) {
      yearlySchedule.push({
        year: Math.ceil(m / 12),
        principalPaid: roundCurrency(yearPrincipal),
        interestPaid: roundCurrency(yearInterest),
        totalPaid: roundCurrency(yearPrincipal + yearInterest),
        closingBalance: roundCurrency(balance),
      });
      yearInterest = 0;
      yearPrincipal = 0;
    }
  }

  return {
    principal: roundCurrency(P),
    annualRatePct: roundCurrency(ratePct),
    tenureYears: years,
    totalMonths,
    isZeroInterest: monthlyRate === 0,
    monthlyEmi: roundCurrency(monthlyEmi),
    totalInterest: roundCurrency(totalInterest),
    totalRepayment: roundCurrency(totalRepayment),
    monthlyIncome: roundCurrency(income),
    existingMonthlyEmis: roundCurrency(existingEmis),
    monthlyExpenses: roundCurrency(expenses),
    totalMonthlyDebt: roundCurrency(totalMonthlyDebt),
    remainingMonthlyIncome: roundCurrency(remainingMonthlyIncome),
    debtToIncomePct: debtToIncomePct === null ? null : roundCurrency(debtToIncomePct),
    emiToIncomePct: emiToIncomePct === null ? null : roundCurrency(emiToIncomePct),
    principalSharePct: totalRepayment > 0 ? roundCurrency((P / totalRepayment) * 100) : 100,
    interestSharePct:
      totalRepayment > 0 ? roundCurrency((totalInterest / totalRepayment) * 100) : 0,
    monthlySchedule,
    yearlySchedule,
    assumptions: [
      'Uses standard reducing-balance monthly compounding excluding processing fees, stamp duty, insurance, or late charges.',
      monthlyRate === 0
        ? '0.0% annual interest divides principal evenly across monthly installments.'
        : `Computed at ${ratePct.toFixed(2)}% p.a. (${(monthlyRate * 100).toFixed(4)}% monthly) over ${totalMonths} installments.`,
    ],
  };
}

export function buildEmiComparisonMatrix({
  principal,
  annualRatePct,
  tenureYears,
  monthlyIncome,
  existingMonthlyEmis = 0,
  monthlyExpenses = 0,
}) {
  const baseTenure = Math.max(1, Math.min(30, Math.round(Number(tenureYears) || 10)));
  const candidateTenures = Array.from(
    new Set([Math.max(1, baseTenure - 5), baseTenure, Math.min(30, baseTenure + 5)])
  ).sort((a, b) => a - b);

  const baseRate = Math.max(0, Number(annualRatePct) || 9.5);
  const candidateRates = Array.from(
    new Set([Math.max(0, roundCurrency(baseRate - 1.5)), roundCurrency(baseRate), roundCurrency(baseRate + 1.5)])
  );

  const rows = [];
  for (const t of candidateTenures) {
    for (const r of candidateRates) {
      const calc = calculateReducingBalanceEmi({
        principal,
        annualRatePct: r,
        tenureYears: t,
        monthlyIncome,
        existingMonthlyEmis,
        monthlyExpenses,
      });
      rows.push({
        label: `${t} yrs @ ${r.toFixed(2)}%`,
        tenureYears: t,
        annualRatePct: r,
        isBaseline: t === baseTenure && Math.abs(r - roundCurrency(baseRate)) < 0.01,
        monthlyEmi: calc.monthlyEmi,
        totalInterest: calc.totalInterest,
        totalRepayment: calc.totalRepayment,
        debtToIncomePct: calc.debtToIncomePct,
      });
    }
  }
  return rows;
}

export function calculateFinancialStress({
  principal = 0,
  baseAnnualRatePct = 9.5,
  tenureYears = 10,
  baseMonthlyIncome = 0,
  baseExistingEmis = 0,
  baseMonthlyExpenses = 0,
  incomeReductionPct = 0,
  expenseIncreasePct = 0,
  rateHikePct = 0,
  additionalMonthlyDebt = 0,
  disruptionMonths = 0,
}) {
  const baseline = calculateReducingBalanceEmi({
    principal,
    annualRatePct: baseAnnualRatePct,
    tenureYears,
    monthlyIncome: baseMonthlyIncome,
    existingMonthlyEmis: baseExistingEmis,
    monthlyExpenses: baseMonthlyExpenses,
  });

  const safeIncomeDrop = Math.max(0, Math.min(90, Number(incomeReductionPct) || 0));
  const safeExpenseRise = Math.max(0, Math.min(200, Number(expenseIncreasePct) || 0));
  const safeRateHike = Math.max(0, Math.min(15, Number(rateHikePct) || 0));
  const safeExtraDebt = Math.max(0, Number(additionalMonthlyDebt) || 0);
  const safeDisruptionMonths = Math.max(0, Math.min(12, Math.round(Number(disruptionMonths) || 0)));

  const stressedRate = roundCurrency(Math.max(0, Number(baseAnnualRatePct) + safeRateHike));
  const stressedIncome = roundCurrency(
    Math.max(0, (Number(baseMonthlyIncome) || 0) * (1 - safeIncomeDrop / 100))
  );
  const stressedExpenses = roundCurrency(
    Math.max(0, (Number(baseMonthlyExpenses) || 0) * (1 + safeExpenseRise / 100))
  );
  const stressedExistingPlusNewDebt = roundCurrency(
    Math.max(0, Number(baseExistingEmis) || 0) + safeExtraDebt
  );

  const stressedCalc = calculateReducingBalanceEmi({
    principal,
    annualRatePct: stressedRate,
    tenureYears,
    monthlyIncome: stressedIncome,
    existingMonthlyEmis: stressedExistingPlusNewDebt,
    monthlyExpenses: stressedExpenses,
  });

  const netCashflowChange = roundCurrency(
    stressedCalc.remainingMonthlyIncome - baseline.remainingMonthlyIncome
  );
  const emiIncrease = roundCurrency(stressedCalc.monthlyEmi - baseline.monthlyEmi);
  const cumulativeDisruptionGap = roundCurrency(
    safeDisruptionMonths *
      Math.max(0, stressedCalc.totalMonthlyDebt + stressedCalc.monthlyExpenses - stressedIncome)
  );

  const observations = [];
  if (stressedCalc.remainingMonthlyIncome < 0) {
    observations.push({
      severity: 'critical',
      title: 'Monthly Cash-Flow Deficit',
      detail: `Under this stress scenario, projected obligations exceed monthly income by ₹${Math.abs(
        stressedCalc.remainingMonthlyIncome
      ).toLocaleString('en-IN')}/month.`,
    });
  } else if (
    baseline.remainingMonthlyIncome > 0 &&
    stressedCalc.remainingMonthlyIncome < baseline.remainingMonthlyIncome * 0.4
  ) {
    observations.push({
      severity: 'warning',
      title: 'Compressed Liquidity Buffer',
      detail: 'Remaining monthly cash surplus drops by more than 60% compared to baseline conditions.',
    });
  }

  if (stressedCalc.debtToIncomePct !== null && stressedCalc.debtToIncomePct > 50) {
    observations.push({
      severity: stressedCalc.debtToIncomePct > 65 ? 'critical' : 'warning',
      title: 'Elevated Debt-to-Income Ratio',
      detail: `Simulated debt obligations consume ${stressedCalc.debtToIncomePct.toFixed(
        1
      )}% of stressed monthly income (baseline: ${(baseline.debtToIncomePct || 0).toFixed(1)}%).`,
    });
  }

  if (emiIncrease > 0) {
    observations.push({
      severity: 'info',
      title: 'Floating-Rate EMI Sensitivity',
      detail: `A +${safeRateHike.toFixed(
        2
      )}% annual rate shift increases monthly EMI by ₹${emiIncrease.toLocaleString('en-IN')}.`,
    });
  }

  if (safeDisruptionMonths > 0) {
    observations.push({
      severity: cumulativeDisruptionGap > 0 ? 'warning' : 'info',
      title: `${safeDisruptionMonths}-Month Disruption Liquidity Check`,
      detail:
        cumulativeDisruptionGap > 0
          ? `Requires approximately ₹${cumulativeDisruptionGap.toLocaleString(
              'en-IN'
            )} in liquid emergency savings to cover monthly shortfalls.`
          : `Remaining income stays positive across the ${safeDisruptionMonths}-month shock window without drawing emergency reserves.`,
    });
  }

  return {
    baseline,
    stressed: stressedCalc,
    shocks: {
      incomeReductionPct: safeIncomeDrop,
      expenseIncreasePct: safeExpenseRise,
      rateHikePct: safeRateHike,
      additionalMonthlyDebt: safeExtraDebt,
      disruptionMonths: safeDisruptionMonths,
    },
    deltas: {
      monthlyIncomeDelta: roundCurrency(stressedIncome - baseline.monthlyIncome),
      monthlyEmiDelta: emiIncrease,
      monthlyExpensesDelta: roundCurrency(stressedExpenses - baseline.monthlyExpenses),
      debtObligationsDelta: roundCurrency(
        stressedCalc.totalMonthlyDebt - baseline.totalMonthlyDebt
      ),
      remainingBalanceDelta: netCashflowChange,
      dtiDeltaPct:
        stressedCalc.debtToIncomePct !== null && baseline.debtToIncomePct !== null
          ? roundCurrency(stressedCalc.debtToIncomePct - baseline.debtToIncomePct)
          : null,
      cumulativeDisruptionGap,
    },
    hasNegativeBalance: stressedCalc.remainingMonthlyIncome < 0,
    observations,
  };
}
