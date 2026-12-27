import { useEffect, useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import {
  Activity,
  AlertOctagon,
  AlertTriangle,
  Info,
  RotateCcw,
} from 'lucide-react';

import { calculateFinancialStress } from '../utils/financialCalculators';
import { formatIndianCurrency } from '../utils/loanValidation';

const PRESETS = [
  {
    id: 'baseline',
    label: 'Reset / No Shock',
    shocks: {
      incomeReductionPct: 0,
      expenseIncreasePct: 0,
      rateHikePct: 0,
      additionalMonthlyDebt: 0,
      disruptionMonths: 0,
    },
  },
  {
    id: 'mild-dip',
    label: 'Income Dip (-15%)',
    shocks: {
      incomeReductionPct: 15,
      expenseIncreasePct: 10,
      rateHikePct: 0.5,
      additionalMonthlyDebt: 0,
      disruptionMonths: 2,
    },
  },
  {
    id: 'rate-hike',
    label: 'Rate Hike (+2.5%)',
    shocks: {
      incomeReductionPct: 0,
      expenseIncreasePct: 10,
      rateHikePct: 2.5,
      additionalMonthlyDebt: 10000,
      disruptionMonths: 3,
    },
  },
  {
    id: 'severe',
    label: 'Severe Disruption',
    shocks: {
      incomeReductionPct: 30,
      expenseIncreasePct: 20,
      rateHikePct: 2.0,
      additionalMonthlyDebt: 15000,
      disruptionMonths: 4,
    },
  },
];

export default function FinancialStressSimulator({
  emiSummary = null,
  principal = 2500000,
  tenureYears = 10,
  monthlyIncome = 150000,
  onStressChange = null,
}) {
  const [incomeReductionPct, setIncomeReductionPct] = useState(15);
  const [expenseIncreasePct, setExpenseIncreasePct] = useState(10);
  const [rateHikePct, setRateHikePct] = useState(1.5);
  const [additionalMonthlyDebt, setAdditionalMonthlyDebt] = useState(0);
  const [disruptionMonths, setDisruptionMonths] = useState(2);

  const effectivePrincipal = emiSummary?.principal ?? principal;
  const effectiveRate = emiSummary?.annualRatePct ?? 9.5;
  const effectiveTenure = emiSummary?.tenureYears ?? tenureYears;
  const effectiveIncome = emiSummary?.monthlyIncome ?? monthlyIncome;
  const effectiveExistingEmis = emiSummary?.existingMonthlyEmis ?? 0;
  const effectiveExpenses = emiSummary?.monthlyExpenses ?? Math.round(effectiveIncome * 0.25);

  const stressResult = useMemo(
    () =>
      calculateFinancialStress({
        principal: effectivePrincipal,
        baseAnnualRatePct: effectiveRate,
        tenureYears: effectiveTenure,
        baseMonthlyIncome: effectiveIncome,
        baseExistingEmis: effectiveExistingEmis,
        baseMonthlyExpenses: effectiveExpenses,
        incomeReductionPct,
        expenseIncreasePct,
        rateHikePct,
        additionalMonthlyDebt,
        disruptionMonths,
      }),
    [
      effectivePrincipal,
      effectiveRate,
      effectiveTenure,
      effectiveIncome,
      effectiveExistingEmis,
      effectiveExpenses,
      incomeReductionPct,
      expenseIncreasePct,
      rateHikePct,
      additionalMonthlyDebt,
      disruptionMonths,
    ]
  );

  useEffect(() => {
    if (typeof onStressChange === 'function') {
      onStressChange(stressResult);
    }
  }, [stressResult, onStressChange]);

  const applyPreset = (preset) => {
    setIncomeReductionPct(preset.shocks.incomeReductionPct);
    setExpenseIncreasePct(preset.shocks.expenseIncreasePct);
    setRateHikePct(preset.shocks.rateHikePct);
    setAdditionalMonthlyDebt(preset.shocks.additionalMonthlyDebt);
    setDisruptionMonths(preset.shocks.disruptionMonths);
  };

  const chartData = [
    {
      metric: 'Monthly Income',
      Baseline: Math.round(stressResult.baseline.monthlyIncome),
      Stressed: Math.round(stressResult.stressed.monthlyIncome),
    },
    {
      metric: 'Total Debt / EMI',
      Baseline: Math.round(stressResult.baseline.totalMonthlyDebt),
      Stressed: Math.round(stressResult.stressed.totalMonthlyDebt),
    },
    {
      metric: 'Expenses',
      Baseline: Math.round(stressResult.baseline.monthlyExpenses),
      Stressed: Math.round(stressResult.stressed.monthlyExpenses),
    },
    {
      metric: 'Net Balance',
      Baseline: Math.round(stressResult.baseline.remainingMonthlyIncome),
      Stressed: Math.round(stressResult.stressed.remainingMonthlyIncome),
    },
  ];

  return (
    <section className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-6 shadow-sm">
      <div className="mb-5 flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          <div className="rounded-xl bg-[#FCE8D5] p-2.5">
            <Activity className="h-5 w-5 text-[#C85A17]" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-[#333333]">
              Financial Stress Analysis Simulator
            </h2>
            <p className="text-sm text-[#777777]">
              Stress-test monthly cash flow under income drops, interest rate hikes, and household cost shocks.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => applyPreset(PRESETS[0])}
          className="inline-flex items-center gap-1.5 rounded-xl border border-[#F3E4D5] bg-white px-3.5 py-2 text-xs font-semibold text-[#333333] transition hover:border-[#F4A261] hover:bg-[#FFF5EB]"
        >
          <RotateCcw className="h-3.5 w-3.5 text-[#C85A17]" />
          Reset Scenario
        </button>
      </div>

      {/* Preset Buttons */}
      <div className="mb-5 flex flex-wrap gap-2">
        {PRESETS.map((preset) => (
          <button
            key={preset.id}
            type="button"
            onClick={() => applyPreset(preset)}
            className="rounded-xl border border-[#F3E4D5] bg-white px-3 py-1.5 text-xs font-semibold text-[#333333] transition hover:border-[#D96B27] hover:bg-[#FFF5EB]"
          >
            {preset.label}
          </button>
        ))}
      </div>

      {/* Stress Sliders */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <div className="rounded-xl border border-[#F3E4D5] bg-white p-3.5">
          <div className="flex justify-between text-xs font-semibold text-[#333333]">
            <span>Income Drop</span>
            <span className="text-[#C85A17]">-{incomeReductionPct}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={60}
            step={5}
            value={incomeReductionPct}
            onChange={(e) => setIncomeReductionPct(Number(e.target.value))}
            aria-label="Monthly income reduction percentage"
            className="mt-2.5 w-full accent-[#D96B27]"
          />
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-3.5">
          <div className="flex justify-between text-xs font-semibold text-[#333333]">
            <span>Expense Rise</span>
            <span className="text-[#C85A17]">+{expenseIncreasePct}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={60}
            step={5}
            value={expenseIncreasePct}
            onChange={(e) => setExpenseIncreasePct(Number(e.target.value))}
            aria-label="Monthly expense increase percentage"
            className="mt-2.5 w-full accent-[#D96B27]"
          />
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-3.5">
          <div className="flex justify-between text-xs font-semibold text-[#333333]">
            <span>Interest Shock</span>
            <span className="text-[#C85A17]">+{rateHikePct.toFixed(2)}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={6}
            step={0.25}
            value={rateHikePct}
            onChange={(e) => setRateHikePct(Number(e.target.value))}
            aria-label="Annual interest rate hike"
            className="mt-2.5 w-full accent-[#D96B27]"
          />
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-3.5">
          <div className="flex justify-between text-xs font-semibold text-[#333333]">
            <span>Added Debt</span>
            <span className="text-[#C85A17]">{formatIndianCurrency(additionalMonthlyDebt)}</span>
          </div>
          <input
            type="range"
            min={0}
            max={100000}
            step={2500}
            value={additionalMonthlyDebt}
            onChange={(e) => setAdditionalMonthlyDebt(Number(e.target.value))}
            aria-label="Additional monthly debt obligation"
            className="mt-2.5 w-full accent-[#D96B27]"
          />
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-3.5">
          <div className="flex justify-between text-xs font-semibold text-[#333333]">
            <span>Disruption</span>
            <span className="text-[#C85A17]">{disruptionMonths} mo</span>
          </div>
          <input
            type="range"
            min={0}
            max={6}
            step={1}
            value={disruptionMonths}
            onChange={(e) => setDisruptionMonths(Number(e.target.value))}
            aria-label="Temporary financial disruption months"
            className="mt-2.5 w-full accent-[#D96B27]"
          />
        </div>
      </div>

      {/* Negative Cashflow Warning */}
      {stressResult.hasNegativeBalance && (
        <div
          role="alert"
          className="mt-5 flex items-start gap-3 rounded-xl border border-red-300 bg-red-50 p-4 text-sm text-red-900"
        >
          <AlertOctagon className="mt-0.5 h-5 w-5 shrink-0 text-red-600" />
          <div>
            <p className="font-bold">Negative Monthly Cash-Flow Warning</p>
            <p className="mt-1 text-xs">
              Under this simulated stress shock, combined debt and household obligations exceed income by{' '}
              <strong>
                {formatIndianCurrency(Math.round(Math.abs(stressResult.stressed.remainingMonthlyIncome)))}/month
              </strong>
              . Consider reducing requested loan principal or increasing emergency liquidity before borrowing.
            </p>
          </div>
        </div>
      )}

      {/* Before vs After Chart + Table */}
      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-[#F3E4D5] bg-white p-4">
          <h3 className="text-sm font-bold text-[#333333]">
            Baseline vs Stressed Monthly Cash Flow (₹)
          </h3>
          <div className="mt-3 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#F3E4D5" />
                <XAxis dataKey="metric" tick={{ fontSize: 11, fill: '#555555' }} />
                <YAxis
                  tick={{ fontSize: 11, fill: '#555555' }}
                  tickFormatter={(v) => `₹${Math.round(v / 1000)}k`}
                />
                <Tooltip
                  formatter={(val) => formatIndianCurrency(Math.round(Number(val)))}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="Baseline" fill="#F4A261" radius={[6, 6, 0, 0]} />
                <Bar dataKey="Stressed" fill="#C2410C" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-4">
          <h3 className="text-sm font-bold text-[#333333]">Cash-Flow &amp; DTI Impact Table</h3>
          <table className="mt-3 w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[#F3E4D5] text-[#777777]">
                <th className="py-2 pr-2 font-semibold">Metric</th>
                <th className="py-2 pr-2 font-semibold">Current</th>
                <th className="py-2 pr-2 font-semibold">Simulated</th>
                <th className="py-2 font-semibold">Delta</th>
              </tr>
            </thead>
            <tbody>
              {[
                [
                  'Monthly Income',
                  formatIndianCurrency(Math.round(stressResult.baseline.monthlyIncome)),
                  formatIndianCurrency(Math.round(stressResult.stressed.monthlyIncome)),
                  formatIndianCurrency(Math.round(stressResult.deltas.monthlyIncomeDelta)),
                ],
                [
                  'Loan EMI',
                  formatIndianCurrency(Math.round(stressResult.baseline.monthlyEmi)),
                  formatIndianCurrency(Math.round(stressResult.stressed.monthlyEmi)),
                  `+${formatIndianCurrency(Math.round(stressResult.deltas.monthlyEmiDelta))}`,
                ],
                [
                  'Household Expenses',
                  formatIndianCurrency(Math.round(stressResult.baseline.monthlyExpenses)),
                  formatIndianCurrency(Math.round(stressResult.stressed.monthlyExpenses)),
                  `+${formatIndianCurrency(Math.round(stressResult.deltas.monthlyExpensesDelta))}`,
                ],
                [
                  'Total Debt Obligations',
                  formatIndianCurrency(Math.round(stressResult.baseline.totalMonthlyDebt)),
                  formatIndianCurrency(Math.round(stressResult.stressed.totalMonthlyDebt)),
                  `+${formatIndianCurrency(Math.round(stressResult.deltas.debtObligationsDelta))}`,
                ],
                [
                  'Remaining Balance',
                  formatIndianCurrency(Math.round(stressResult.baseline.remainingMonthlyIncome)),
                  formatIndianCurrency(Math.round(stressResult.stressed.remainingMonthlyIncome)),
                  formatIndianCurrency(Math.round(stressResult.deltas.remainingBalanceDelta)),
                ],
                [
                  'Debt-to-Income Ratio',
                  stressResult.baseline.debtToIncomePct !== null
                    ? `${stressResult.baseline.debtToIncomePct.toFixed(1)}%`
                    : '—',
                  stressResult.stressed.debtToIncomePct !== null
                    ? `${stressResult.stressed.debtToIncomePct.toFixed(1)}%`
                    : '—',
                  stressResult.deltas.dtiDeltaPct !== null
                    ? `${stressResult.deltas.dtiDeltaPct >= 0 ? '+' : ''}${stressResult.deltas.dtiDeltaPct.toFixed(1)} pp`
                    : '—',
                ],
              ].map(([label, base, stressed, delta]) => (
                <tr key={label} className="border-b border-[#F3E4D5]/60">
                  <td className="py-2 pr-2 font-medium text-[#333333]">{label}</td>
                  <td className="py-2 pr-2 text-[#555555]">{base}</td>
                  <td className="py-2 pr-2 font-semibold text-[#333333]">{stressed}</td>
                  <td className="py-2 text-[#C85A17]">{delta}</td>
                </tr>
              ))}
            </tbody>
          </table>

          {stressResult.observations.length > 0 && (
            <div className="mt-4 space-y-2">
              {stressResult.observations.map((obs, idx) => (
                <div
                  key={idx}
                  className={`flex items-start gap-2 rounded-lg border p-2.5 text-xs ${
                    obs.severity === 'critical'
                      ? 'border-red-200 bg-red-50 text-red-900'
                      : obs.severity === 'warning'
                      ? 'border-amber-200 bg-amber-50 text-amber-900'
                      : 'border-[#F3E4D5] bg-[#FFF5EB] text-[#333333]'
                  }`}
                >
                  <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <div>
                    <strong>{obs.title}:</strong> {obs.detail}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <p className="mt-4 flex items-center gap-1.5 text-[11px] text-[#666666]">
        <Info className="h-3.5 w-3.5 shrink-0 text-[#C85A17]" />
        Stress simulations use deterministic cash-flow and reducing-balance EMI recalculations under the hypothetical shocks above; no arbitrary financial health score is computed.
      </p>
    </section>
  );
}
