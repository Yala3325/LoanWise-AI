import { useEffect, useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Tooltip,
  Legend,
} from 'recharts';
import {
  Calculator,
  ChevronDown,
  ChevronUp,
  Info,
  IndianRupee,
  RotateCcw,
} from 'lucide-react';

import {
  buildEmiComparisonMatrix,
  calculateReducingBalanceEmi,
} from '../utils/financialCalculators';
import { formatIndianCurrency } from '../utils/loanValidation';

const PIE_COLORS = ['#0f766e', '#ea580c'];

export default function EmiAffordabilityCalculator({
  initialLoanAmount = 2500000,
  initialTenureYears = 10,
  initialMonthlyIncome = 150000,
  onSummaryChange = null,
}) {
  const [loanAmount, setLoanAmount] = useState(Number(initialLoanAmount) || 2500000);
  const [annualRatePct, setAnnualRatePct] = useState(9.5);
  const [tenureYears, setTenureYears] = useState(Number(initialTenureYears) || 10);
  const [monthlyIncome, setMonthlyIncome] = useState(Number(initialMonthlyIncome) || 150000);
  const [existingMonthlyEmis, setExistingMonthlyEmis] = useState(0);
  const [monthlyExpenses, setMonthlyExpenses] = useState(
    Math.round((Number(initialMonthlyIncome) || 150000) * 0.25)
  );
  const [showSchedule, setShowSchedule] = useState(false);

  const summary = useMemo(
    () =>
      calculateReducingBalanceEmi({
        principal: loanAmount,
        annualRatePct,
        tenureYears,
        monthlyIncome,
        existingMonthlyEmis,
        monthlyExpenses,
      }),
    [loanAmount, annualRatePct, tenureYears, monthlyIncome, existingMonthlyEmis, monthlyExpenses]
  );

  const comparisonRows = useMemo(
    () =>
      buildEmiComparisonMatrix({
        principal: loanAmount,
        annualRatePct,
        tenureYears,
        monthlyIncome,
        existingMonthlyEmis,
        monthlyExpenses,
      }),
    [loanAmount, annualRatePct, tenureYears, monthlyIncome, existingMonthlyEmis, monthlyExpenses]
  );

  useEffect(() => {
    if (typeof onSummaryChange === 'function') {
      onSummaryChange(summary);
    }
  }, [summary, onSummaryChange]);

  const handleReset = () => {
    const safeIncome = Number(initialMonthlyIncome) || 150000;
    setLoanAmount(Number(initialLoanAmount) || 2500000);
    setAnnualRatePct(9.5);
    setTenureYears(Number(initialTenureYears) || 10);
    setMonthlyIncome(safeIncome);
    setExistingMonthlyEmis(0);
    setMonthlyExpenses(Math.round(safeIncome * 0.25));
  };

  const pieData = [
    { name: 'Principal Amount', value: summary.principal },
    { name: 'Total Interest', value: summary.totalInterest },
  ];

  return (
    <section className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-6 shadow-sm">
      <div className="mb-5 flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          <div className="rounded-xl bg-[#FCE8D5] p-2.5">
            <Calculator className="h-5 w-5 text-[#C85A17]" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-[#333333]">
              EMI &amp; Loan Affordability Calculator
            </h2>
            <p className="text-sm text-[#777777]">
              Standard reducing-balance repayment breakdown &amp; household affordability estimator (independent of ML prediction).
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={handleReset}
          className="inline-flex items-center gap-1.5 rounded-xl border border-[#F3E4D5] bg-white px-3.5 py-2 text-xs font-semibold text-[#333333] transition hover:border-[#F4A261] hover:bg-[#FFF5EB]"
        >
          <RotateCcw className="h-3.5 w-3.5 text-[#C85A17]" />
          Reset Calculator
        </button>
      </div>

      {/* Interactive Inputs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <div className="rounded-xl border border-[#F3E4D5] bg-white p-4">
          <label
            htmlFor="emi-principal"
            className="flex items-center justify-between text-xs font-semibold text-[#333333]"
          >
            <span>Loan Amount (₹)</span>
            <span className="text-[#C85A17]">{formatIndianCurrency(loanAmount)}</span>
          </label>
          <input
            id="emi-principal"
            type="range"
            min={10000}
            max={50000000}
            step={25000}
            value={loanAmount}
            onChange={(e) => setLoanAmount(Number(e.target.value))}
            className="mt-2.5 w-full accent-[#D96B27]"
          />
          <input
            type="number"
            min={10000}
            max={50000000}
            step={10000}
            value={loanAmount}
            onChange={(e) => setLoanAmount(Math.max(0, Number(e.target.value) || 0))}
            aria-label="Loan Amount numerical input"
            className="mt-2 w-full rounded-lg border border-[#F3E4D5] px-2.5 py-1.5 text-xs text-[#333333]"
          />
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-4">
          <label
            htmlFor="emi-rate"
            className="flex items-center justify-between text-xs font-semibold text-[#333333]"
          >
            <span>Annual Interest Rate (%)</span>
            <span className="text-[#C85A17]">{Number(annualRatePct).toFixed(2)}% p.a.</span>
          </label>
          <input
            id="emi-rate"
            type="range"
            min={0}
            max={24}
            step={0.25}
            value={annualRatePct}
            onChange={(e) => setAnnualRatePct(Number(e.target.value))}
            className="mt-2.5 w-full accent-[#D96B27]"
          />
          <input
            type="number"
            min={0}
            max={36}
            step={0.1}
            value={annualRatePct}
            onChange={(e) => setAnnualRatePct(Math.max(0, Number(e.target.value) || 0))}
            aria-label="Annual interest rate numerical input"
            className="mt-2 w-full rounded-lg border border-[#F3E4D5] px-2.5 py-1.5 text-xs text-[#333333]"
          />
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-4">
          <label
            htmlFor="emi-tenure"
            className="flex items-center justify-between text-xs font-semibold text-[#333333]"
          >
            <span>Loan Tenure (Years)</span>
            <span className="text-[#C85A17]">{tenureYears} yrs ({tenureYears * 12} mo)</span>
          </label>
          <input
            id="emi-tenure"
            type="range"
            min={1}
            max={30}
            step={1}
            value={tenureYears}
            onChange={(e) => setTenureYears(Number(e.target.value))}
            className="mt-2.5 w-full accent-[#D96B27]"
          />
          <input
            type="number"
            min={1}
            max={30}
            step={1}
            value={tenureYears}
            onChange={(e) => setTenureYears(Math.max(1, Math.min(30, Number(e.target.value) || 1)))}
            aria-label="Loan tenure years input"
            className="mt-2 w-full rounded-lg border border-[#F3E4D5] px-2.5 py-1.5 text-xs text-[#333333]"
          />
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-4">
          <label htmlFor="emi-income" className="block text-xs font-semibold text-[#333333]">
            Monthly Net Income (₹)
          </label>
          <input
            id="emi-income"
            type="number"
            min={0}
            step={1000}
            value={monthlyIncome}
            onChange={(e) => setMonthlyIncome(Math.max(0, Number(e.target.value) || 0))}
            className="mt-2 w-full rounded-lg border border-[#F3E4D5] px-3 py-2 text-sm text-[#333333]"
          />
          <p className="mt-1 text-[11px] text-[#777777]">
            {formatIndianCurrency(monthlyIncome)} / month
          </p>
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-4">
          <label htmlFor="emi-existing" className="block text-xs font-semibold text-[#333333]">
            Existing Monthly EMIs (₹)
          </label>
          <input
            id="emi-existing"
            type="number"
            min={0}
            step={1000}
            value={existingMonthlyEmis}
            onChange={(e) => setExistingMonthlyEmis(Math.max(0, Number(e.target.value) || 0))}
            className="mt-2 w-full rounded-lg border border-[#F3E4D5] px-3 py-2 text-sm text-[#333333]"
          />
          <p className="mt-1 text-[11px] text-[#777777]">
            Active loans / card obligations
          </p>
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-4">
          <label htmlFor="emi-expenses" className="block text-xs font-semibold text-[#333333]">
            Monthly Household Expenses (₹)
          </label>
          <input
            id="emi-expenses"
            type="number"
            min={0}
            step={1000}
            value={monthlyExpenses}
            onChange={(e) => setMonthlyExpenses(Math.max(0, Number(e.target.value) || 0))}
            className="mt-2 w-full rounded-lg border border-[#F3E4D5] px-3 py-2 text-sm text-[#333333]"
          />
          <p className="mt-1 text-[11px] text-[#777777]">
            Living, rent, utilities, education
          </p>
        </div>
      </div>

      {/* KPI Results Grid */}
      <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
        <div className="rounded-xl border border-[#F4A261]/60 bg-[#FCE8D5] p-4">
          <p className="text-xs font-semibold text-[#333333]">Estimated Monthly EMI</p>
          <p className="mt-1.5 flex items-center gap-1 text-2xl font-extrabold text-[#333333]">
            <IndianRupee className="h-5 w-5 text-[#C85A17]" />
            {Math.round(summary.monthlyEmi).toLocaleString('en-IN')}
          </p>
          <p className="mt-1 text-[11px] text-[#555555]">
            {summary.isZeroInterest ? 'Zero-interest straight-line split' : `${summary.emiToIncomePct ?? 0}% of monthly income`}
          </p>
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-4">
          <p className="text-xs font-medium text-[#777777]">Total Interest Payable</p>
          <p className="mt-1.5 text-xl font-bold text-[#333333]">
            {formatIndianCurrency(Math.round(summary.totalInterest))}
          </p>
          <p className="mt-1 text-[11px] text-[#777777]">
            Total Repayment: {formatIndianCurrency(Math.round(summary.totalRepayment))}
          </p>
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-4">
          <p className="text-xs font-medium text-[#777777]">Remaining Monthly Balance</p>
          <p
            className={`mt-1.5 text-xl font-bold ${
              summary.remainingMonthlyIncome < 0 ? 'text-red-700' : 'text-emerald-700'
            }`}
          >
            {summary.remainingMonthlyIncome < 0 ? '-' : ''}
            {formatIndianCurrency(Math.round(Math.abs(summary.remainingMonthlyIncome)))}
          </p>
          <p className="mt-1 text-[11px] text-[#777777]">
            DTI Ratio: {summary.debtToIncomePct !== null ? `${summary.debtToIncomePct.toFixed(1)}%` : 'N/A'} | Debt:{' '}
            {formatIndianCurrency(Math.round(summary.totalMonthlyDebt))}
          </p>
        </div>
      </div>

      {/* Distribution Chart + Comparison Matrix */}
      <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-5">
        <div className="rounded-xl border border-[#F3E4D5] bg-white p-4 lg:col-span-2">
          <h3 className="text-sm font-bold text-[#333333]">Principal vs Interest Share</h3>
          <p className="text-xs text-[#777777]">
            {summary.principalSharePct}% Principal / {summary.interestSharePct}% Interest
          </p>
          <div className="mt-2 h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={pieData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={48}
                  outerRadius={78}
                  paddingAngle={2}
                >
                  {pieData.map((_, idx) => (
                    <Cell key={idx} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip
                  formatter={(val) => formatIndianCurrency(Math.round(Number(val)))}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-[#F3E4D5] bg-white p-4 lg:col-span-3">
          <h3 className="text-sm font-bold text-[#333333]">
            Tenure &amp; Interest Rate Scenario Comparison
          </h3>
          <p className="mb-3 text-xs text-[#777777]">
            Compare how shorter/longer terms and ±1.50% rates affect EMI and total interest.
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#F3E4D5] text-[#777777]">
                  <th className="py-2 pr-3 font-semibold">Scenario</th>
                  <th className="py-2 pr-3 font-semibold">Monthly EMI</th>
                  <th className="py-2 pr-3 font-semibold">Total Interest</th>
                  <th className="py-2 font-semibold">DTI</th>
                </tr>
              </thead>
              <tbody>
                {comparisonRows.map((row) => (
                  <tr
                    key={row.label}
                    className={`border-b border-[#F3E4D5]/60 ${
                      row.isBaseline ? 'bg-[#FFF5EB] font-semibold' : ''
                    }`}
                  >
                    <td className="py-2 pr-3 text-[#333333]">
                      {row.label}
                      {row.isBaseline && (
                        <span className="ml-1.5 rounded bg-[#FCE8D5] px-1.5 py-0.5 text-[10px] text-[#9A430D]">
                          Current
                        </span>
                      )}
                    </td>
                    <td className="py-2 pr-3 text-[#333333]">
                      {formatIndianCurrency(Math.round(row.monthlyEmi))}
                    </td>
                    <td className="py-2 pr-3 text-[#555555]">
                      {formatIndianCurrency(Math.round(row.totalInterest))}
                    </td>
                    <td className="py-2 text-[#555555]">
                      {row.debtToIncomePct !== null ? `${row.debtToIncomePct.toFixed(1)}%` : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Collapsible Amortization Schedule */}
      <div className="mt-5">
        <button
          type="button"
          onClick={() => setShowSchedule((prev) => !prev)}
          className="inline-flex items-center gap-2 rounded-xl border border-[#F3E4D5] bg-white px-4 py-2 text-xs font-semibold text-[#333333] hover:border-[#F4A261]"
        >
          {showSchedule ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
          {showSchedule ? 'Hide Annual Repayment Schedule' : 'View Annual Repayment Schedule'}
        </button>

        {showSchedule && (
          <div className="mt-3 overflow-x-auto rounded-xl border border-[#F3E4D5] bg-white p-4">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#F3E4D5] text-[#777777]">
                  <th className="py-2 pr-3">Year</th>
                  <th className="py-2 pr-3">Principal Paid</th>
                  <th className="py-2 pr-3">Interest Paid</th>
                  <th className="py-2 pr-3">Total Annual Outflow</th>
                  <th className="py-2">Closing Balance</th>
                </tr>
              </thead>
              <tbody>
                {summary.yearlySchedule.map((row) => (
                  <tr key={row.year} className="border-b border-[#F3E4D5]/50">
                    <td className="py-2 pr-3 font-semibold text-[#333333]">Year {row.year}</td>
                    <td className="py-2 pr-3 text-emerald-700">
                      {formatIndianCurrency(Math.round(row.principalPaid))}
                    </td>
                    <td className="py-2 pr-3 text-amber-800">
                      {formatIndianCurrency(Math.round(row.interestPaid))}
                    </td>
                    <td className="py-2 pr-3 text-[#333333]">
                      {formatIndianCurrency(Math.round(row.totalPaid))}
                    </td>
                    <td className="py-2 text-[#555555]">
                      {formatIndianCurrency(Math.round(row.closingBalance))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="mt-4 flex items-start gap-2 rounded-xl border border-[#F3E4D5] bg-white/80 p-3 text-[11px] text-[#666666]">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#C85A17]" />
        <div className="space-y-0.5">
          {summary.assumptions.map((note, idx) => (
            <p key={idx}>{note}</p>
          ))}
        </div>
      </div>
    </section>
  );
}
