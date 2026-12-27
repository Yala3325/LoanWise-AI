import { useRef, useState } from 'react';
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
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Lightbulb,
  Loader2,
  RotateCcw,
  Sliders,
  Sparkles,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';

import { simulateLoanScenario } from '../api';
import { formatIndianCurrency, parseApiError } from '../utils/loanValidation';

function formatSignedShap(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return null;
  }
  const num = Number(value);
  return `${num > 0 ? '+' : ''}${num.toFixed(4)}`;
}

function PriorityBadge({ priority }) {
  const styles = {
    High: 'border-red-300 bg-red-50 text-red-700',
    Medium: 'border-amber-300 bg-amber-50 text-amber-800',
    Low: 'border-amber-200 bg-amber-50/60 text-amber-700',
    Strength: 'border-emerald-300 bg-emerald-50 text-emerald-700',
  };
  return (
    <span
      className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
        styles[priority] || styles.Medium
      }`}
    >
      {priority === 'Strength' ? 'Strength' : `${priority} Priority`}
    </span>
  );
}

export default function PersonalizedSuggestionsSection({
  result,
  originalPayload,
  activeConfig,
  simChartRef = null,
  onSimulationChange = null,
  simulateFn = simulateLoanScenario,
}) {
  const analysis = result?.personalized_analysis;
  const analysisError = result?.personalized_analysis_error;

  const cibilRule = activeConfig?.fields?.cibil_score || { min: 300, max: 900 };
  const loanRule = activeConfig?.fields?.loan_amount || { min: 10000, max: 50000000 };
  const termRule = activeConfig?.fields?.loan_term || { min: 1, max: 30 };

  const [simCibil, setSimCibil] = useState(Number(originalPayload.cibil_score));
  const [simLoanAmount, setSimLoanAmount] = useState(Number(originalPayload.loan_amount));
  const [simLoanTerm, setSimLoanTerm] = useState(Number(originalPayload.loan_term));
  const [simResult, setSimResult] = useState(null);
  const [simLoading, setSimLoading] = useState(false);
  const [simError, setSimError] = useState('');
  const isSimulatingRef = useRef(false);

  const runSimulation = async (
    nextCibil = simCibil,
    nextLoan = simLoanAmount,
    nextTerm = simLoanTerm
  ) => {
    if (isSimulatingRef.current || simLoading) return;
    isSimulatingRef.current = true;
    setSimLoading(true);
    setSimError('');

    try {
      const simulatedPayload = {
        ...originalPayload,
        cibil_score: Math.round(Number(nextCibil)),
        loan_amount: Math.round(Number(nextLoan)),
        loan_term: Math.round(Number(nextTerm)),
      };
      const response = await simulateFn(originalPayload, simulatedPayload);
      setSimResult(response);
      if (typeof onSimulationChange === 'function') {
        onSimulationChange(response);
      }
    } catch (err) {
      const parsed = parseApiError(err);
      setSimError(parsed.bannerMessage || 'Unable to run What-If simulation right now.');
    } finally {
      isSimulatingRef.current = false;
      setSimLoading(false);
    }
  };

  const handleResetSimulator = () => {
    setSimCibil(Number(originalPayload.cibil_score));
    setSimLoanAmount(Number(originalPayload.loan_amount));
    setSimLoanTerm(Number(originalPayload.loan_term));
    setSimResult(null);
    setSimError('');
    if (typeof onSimulationChange === 'function') {
      onSimulationChange(null);
    }
  };

  const handleApplyScenario = (scenario) => {
    const changes = scenario?.changes || {};
    const nextCibil =
      changes.cibil_score !== undefined
        ? Number(changes.cibil_score)
        : Number(originalPayload.cibil_score);
    const nextLoan =
      changes.loan_amount !== undefined
        ? Number(changes.loan_amount)
        : Number(originalPayload.loan_amount);
    const nextTerm =
      changes.loan_term !== undefined
        ? Number(changes.loan_term)
        : Number(originalPayload.loan_term);

    setSimCibil(nextCibil);
    setSimLoanAmount(nextLoan);
    setSimLoanTerm(nextTerm);
    runSimulation(nextCibil, nextLoan, nextTerm);
  };

  const comparisonChartData = simResult
    ? [
        {
          name: 'Original Application',
          approval: Number(simResult.original.approval_probability),
          rejection: Number(simResult.original.rejection_probability),
        },
        {
          name: 'Simulated Scenario',
          approval: Number(simResult.simulated.approval_probability),
          rejection: Number(simResult.simulated.rejection_probability),
        },
      ]
    : [
        {
          name: 'Original Application',
          approval: Number(result.approval_probability),
          rejection: Number(result.rejection_probability),
        },
      ];

  const keyImprovements = analysis?.key_improvements || [];
  const financialStrengths = analysis?.financial_strengths || [];
  const recommendedScenarios = analysis?.recommended_scenarios || [];

  return (
    <section
      aria-labelledby="personalized-suggestions-heading"
      className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-6 shadow-sm space-y-6"
    >
      {/* SECTION HEADER */}
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#F3E4D5] pb-5">
        <div className="flex items-center gap-3">
          <div className="rounded-xl bg-[#FCE8D5] p-3">
            <Sparkles className="h-6 w-6 text-[#F4A261]" />
          </div>
          <div>
            <h2
              id="personalized-suggestions-heading"
              className="text-xl font-bold text-[#333333]"
            >
              Personalized Suggestions &amp; Improvement Analysis
            </h2>
            <p className="mt-1 text-sm text-[#777777]">
              Dynamic SHAP-informed insights, model-tested alternative scenarios, and live
              What-If simulations for this applicant profile.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-[11px] font-semibold">
          <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-emerald-700">
            Positive
          </span>
          <span className="rounded-full border border-red-200 bg-red-50 px-2.5 py-1 text-red-700">
            Negative Driver
          </span>
          <span className="rounded-full border border-amber-200 bg-amber-50 px-2.5 py-1 text-amber-800">
            Improvement
          </span>
          <span className="rounded-full border border-blue-200 bg-blue-50 px-2.5 py-1 text-blue-700">
            Simulated
          </span>
        </div>
      </div>

      {/* GRACEFUL NOTICE IF RECOMMENDATION ENGINE HAD PARTIAL/UNAVAILABLE DATA */}
      {(analysisError || analysis?.analysis_warning) && (
        <div
          role="status"
          className="flex items-start gap-3 rounded-xl border border-amber-300 bg-amber-50 p-4 text-xs text-amber-900"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <span>{analysisError || analysis?.analysis_warning}</span>
        </div>
      )}

      {/* 1. KEY AREAS FOR IMPROVEMENT & 2. YOUR FINANCIAL STRENGTHS */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* 1. KEY AREAS FOR IMPROVEMENT */}
        <div className="rounded-2xl border border-amber-200 bg-[#FFFFFF] p-5 shadow-xs">
          <div className="mb-4 flex items-center gap-2.5">
            <div className="rounded-lg bg-amber-100 p-2 text-amber-700">
              <Lightbulb className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-base font-bold text-[#333333]">
                Key Areas for Improvement
              </h3>
              <p className="text-xs text-[#777777]">
                Actionable opportunities based on SHAP drivers and financial ratios
              </p>
            </div>
          </div>

          {keyImprovements.length > 0 ? (
            <div className="space-y-3.5">
              {keyImprovements.map((item) => {
                const shapText = formatSignedShap(item.shap_contribution);
                const isNegativeShap =
                  item.shap_contribution !== null &&
                  item.shap_contribution !== undefined &&
                  Number(item.shap_contribution) < 0;

                return (
                  <article
                    key={item.id}
                    className="rounded-xl border border-amber-200/80 bg-amber-50/40 p-4 transition hover:border-amber-400"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <h4 className="text-sm font-bold text-[#333333]">{item.title}</h4>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <PriorityBadge priority={item.priority} />
                        {shapText && (
                          <span
                            title="Additive SHAP model contribution (not a direct percentage)"
                            className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                              isNegativeShap
                                ? 'border-red-200 bg-red-50 text-red-700'
                                : 'border-emerald-200 bg-emerald-50 text-emerald-700'
                            }`}
                          >
                            {isNegativeShap ? (
                              <TrendingDown className="h-3 w-3" />
                            ) : (
                              <TrendingUp className="h-3 w-3" />
                            )}
                            SHAP: {shapText}
                          </span>
                        )}
                      </div>
                    </div>

                    <p className="mt-2 text-xs font-semibold text-[#333333]">
                      Current Value:{' '}
                      <span className="font-medium text-[#555555]">
                        {item.current_value}
                      </span>
                    </p>
                    <p className="mt-1 text-xs leading-5 text-[#666666]">{item.reason}</p>
                    <p className="mt-2 text-xs leading-5 text-[#333333]">
                      <strong>Suggested Action:</strong> {item.actionable_suggestion}
                    </p>

                    {item.alternative_value && item.simulated_impact && (
                      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-blue-200 bg-blue-50/80 px-3 py-2 text-xs text-blue-900">
                        <span>
                          <strong>Model-Tested Alternative:</strong> {item.alternative_value}
                        </span>
                        <span className="font-bold text-blue-700">
                          {item.simulated_impact.probability_difference >= 0 ? '+' : ''}
                          {Number(item.simulated_impact.probability_difference).toFixed(2)}% (
                          {Number(item.simulated_impact.simulated_probability).toFixed(2)}%{' '}
                          {item.simulated_impact.simulated_prediction})
                        </span>
                      </div>
                    )}
                  </article>
                );
              })}
            </div>
          ) : (
            <div className="rounded-xl border border-emerald-200 bg-emerald-50/60 p-4 text-xs text-emerald-800">
              No major risk drivers flagged. Your key financial indicators are well-aligned
              with historical approval profiles.
            </div>
          )}
        </div>

        {/* 2. YOUR FINANCIAL STRENGTHS */}
        <div className="rounded-2xl border border-emerald-200 bg-[#FFFFFF] p-5 shadow-xs">
          <div className="mb-4 flex items-center gap-2.5">
            <div className="rounded-lg bg-emerald-100 p-2 text-emerald-700">
              <CheckCircle2 className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-base font-bold text-[#333333]">
                Your Financial Strengths
              </h3>
              <p className="text-xs text-[#777777]">
                Positive model contributions and healthy applicant indicators
              </p>
            </div>
          </div>

          {financialStrengths.length > 0 ? (
            <div className="space-y-3.5">
              {financialStrengths.map((item) => {
                const shapText = formatSignedShap(item.shap_contribution);
                return (
                  <article
                    key={item.id}
                    className="rounded-xl border border-emerald-200/80 bg-emerald-50/40 p-4 transition hover:border-emerald-400"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <h4 className="text-sm font-bold text-[#333333]">{item.title}</h4>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <PriorityBadge priority="Strength" />
                        {shapText && (
                          <span
                            title="Additive SHAP model contribution (not a direct percentage)"
                            className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700"
                          >
                            <TrendingUp className="h-3 w-3" />
                            SHAP: {shapText}
                          </span>
                        )}
                      </div>
                    </div>

                    <p className="mt-2 text-xs font-semibold text-[#333333]">
                      Current Value:{' '}
                      <span className="font-medium text-[#555555]">
                        {item.current_value}
                      </span>
                    </p>
                    <p className="mt-1 text-xs leading-5 text-[#666666]">{item.reason}</p>
                    <p className="mt-2 text-xs leading-5 text-emerald-900">
                      <strong>Next Step:</strong> {item.actionable_suggestion}
                    </p>
                  </article>
                );
              })}
            </div>
          ) : (
            <div className="rounded-xl border border-[#F3E4D5] bg-[#FFF5EB] p-4 text-xs text-[#777777]">
              Focus on the improvement opportunities and counterfactual scenarios to build
              stronger positive approval drivers.
            </div>
          )}
        </div>
      </div>

      {/* 3. RECOMMENDED ALTERNATIVE SCENARIOS */}
      <div className="rounded-2xl border border-blue-200 bg-[#FFFFFF] p-5 shadow-xs">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div className="rounded-lg bg-blue-100 p-2 text-blue-700">
              <TrendingUp className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-base font-bold text-[#333333]">
                Recommended Alternative Scenarios
              </h3>
              <p className="text-xs text-[#777777]">
                Realistic counterfactual parameter variations evaluated directly by the active ML model
              </p>
            </div>
          </div>
          <span className="rounded-full border border-blue-200 bg-blue-50 px-3 py-1 text-[11px] font-semibold text-blue-700">
            Real Model Inference
          </span>
        </div>

        {recommendedScenarios.length > 0 ? (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {recommendedScenarios.map((scenario, idx) => (
              <div
                key={`${scenario.type}-${idx}`}
                className="flex flex-col justify-between rounded-xl border border-blue-200 bg-blue-50/40 p-4 transition hover:border-blue-400"
              >
                <div>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-sm font-bold text-[#333333]">{scenario.title}</h4>
                    <span className="rounded-full border border-blue-300 bg-blue-100 px-2.5 py-0.5 text-[11px] font-bold text-blue-800">
                      {scenario.probability_difference >= 0 ? '+' : ''}
                      {Number(scenario.probability_difference).toFixed(2)}%
                    </span>
                  </div>

                  <p className="mt-1.5 text-xs leading-5 text-[#666666]">
                    {scenario.description}
                  </p>

                  <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
                    <span className="rounded-lg border border-[#F3E4D5] bg-white px-2.5 py-1 text-[#555555]">
                      Original: {Number(scenario.original_probability).toFixed(2)}% (
                      {scenario.original_prediction})
                    </span>
                    <ArrowRight className="h-3.5 w-3.5 text-blue-600" />
                    <span className="rounded-lg border border-blue-300 bg-white px-2.5 py-1 font-semibold text-blue-800">
                      Simulated: {Number(scenario.simulated_probability).toFixed(2)}% (
                      {scenario.simulated_prediction})
                    </span>
                  </div>

                  {scenario.ood_warnings?.length > 0 && (
                    <p className="mt-2 text-[11px] text-amber-800">
                      Note: {scenario.ood_warnings[0]}
                    </p>
                  )}
                </div>

                <div className="mt-4 flex justify-end">
                  <button
                    type="button"
                    onClick={() => handleApplyScenario(scenario)}
                    disabled={simLoading}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-blue-300 bg-white px-3 py-1.5 text-xs font-semibold text-blue-700 transition hover:bg-blue-50 disabled:opacity-60"
                  >
                    <Sliders className="h-3.5 w-3.5" />
                    Load into Simulator
                  </button>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="rounded-xl border border-blue-200 bg-blue-50/40 p-4 text-xs text-blue-900">
            {analysis?.no_beneficial_scenario_note ||
              'No single realistic counterfactual adjustment produced a higher approval probability for this application.'}
          </div>
        )}
      </div>

      {/* 4. INTERACTIVE WHAT-IF SIMULATOR */}
      <div className="rounded-2xl border border-blue-200 bg-[#FFFFFF] p-5 shadow-xs">
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="rounded-lg bg-blue-100 p-2 text-blue-700">
              <Sliders className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-base font-bold text-[#333333]">
                Interactive What-If Simulator
              </h3>
              <p className="text-xs text-[#777777]">
                Test CIBIL score, loan amount, and repayment tenure changes on the live ML
                model without saving duplicate history
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => runSimulation()}
              disabled={simLoading}
              aria-busy={simLoading}
              className="inline-flex items-center gap-2 rounded-xl bg-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {simLoading ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Simulating...
                </>
              ) : (
                <>
                  <Sliders className="h-3.5 w-3.5" />
                  Simulate Prediction
                </>
              )}
            </button>

            <button
              type="button"
              onClick={handleResetSimulator}
              disabled={simLoading}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#F3E4D5] bg-white px-3.5 py-2 text-xs font-semibold text-[#333333] transition hover:border-blue-300 hover:bg-blue-50/40"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
          </div>
        </div>

        {/* SLIDERS */}
        <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
          {/* CIBIL Score Slider */}
          <div className="rounded-xl border border-[#F3E4D5] bg-[#FFFCF8] p-4">
            <div className="flex items-center justify-between text-xs font-semibold text-[#333333]">
              <label htmlFor="sim-cibil-slider">CIBIL Score</label>
              <span className="rounded-md bg-blue-100 px-2 py-0.5 font-bold text-blue-800">
                {simCibil}
              </span>
            </div>
            <input
              id="sim-cibil-slider"
              type="range"
              min={cibilRule.min}
              max={cibilRule.max}
              step={5}
              value={simCibil}
              onChange={(e) => setSimCibil(Number(e.target.value))}
              aria-label="Simulated CIBIL Score"
              className="mt-3 w-full accent-blue-600 cursor-pointer"
            />
            <div className="mt-1.5 flex justify-between text-[11px] text-[#777777]">
              <span>{cibilRule.min}</span>
              <span>Orig: {originalPayload.cibil_score}</span>
              <span>{cibilRule.max}</span>
            </div>
          </div>

          {/* Loan Amount Slider */}
          <div className="rounded-xl border border-[#F3E4D5] bg-[#FFFCF8] p-4">
            <div className="flex items-center justify-between gap-2 text-xs font-semibold text-[#333333]">
              <label htmlFor="sim-loan-slider">Loan Amount</label>
              <span className="rounded-md bg-blue-100 px-2 py-0.5 font-bold text-blue-800">
                {formatIndianCurrency(simLoanAmount)}
              </span>
            </div>
            <input
              id="sim-loan-slider"
              type="range"
              min={loanRule.min}
              max={loanRule.max}
              step={10000}
              value={simLoanAmount}
              onChange={(e) => setSimLoanAmount(Number(e.target.value))}
              aria-label="Simulated Loan Amount"
              className="mt-3 w-full accent-blue-600 cursor-pointer"
            />
            <div className="mt-1.5 flex justify-between text-[11px] text-[#777777]">
              <span>{formatIndianCurrency(loanRule.min)}</span>
              <span>Orig: {formatIndianCurrency(originalPayload.loan_amount)}</span>
              <span>{formatIndianCurrency(loanRule.max)}</span>
            </div>
          </div>

          {/* Loan Term Slider */}
          <div className="rounded-xl border border-[#F3E4D5] bg-[#FFFCF8] p-4">
            <div className="flex items-center justify-between text-xs font-semibold text-[#333333]">
              <label htmlFor="sim-term-slider">Loan Term (Years)</label>
              <span className="rounded-md bg-blue-100 px-2 py-0.5 font-bold text-blue-800">
                {simLoanTerm} yrs
              </span>
            </div>
            <input
              id="sim-term-slider"
              type="range"
              min={termRule.min}
              max={termRule.max}
              step={1}
              value={simLoanTerm}
              onChange={(e) => setSimLoanTerm(Number(e.target.value))}
              aria-label="Simulated Loan Term"
              className="mt-3 w-full accent-blue-600 cursor-pointer"
            />
            <div className="mt-1.5 flex justify-between text-[11px] text-[#777777]">
              <span>{termRule.min} yr</span>
              <span>Orig: {originalPayload.loan_term} yrs</span>
              <span>{termRule.max} yrs</span>
            </div>
          </div>
        </div>

        {/* SIMULATION ERROR */}
        {simError && (
          <div
            role="alert"
            className="mt-4 flex items-center gap-2 rounded-xl border border-red-300 bg-red-50 p-3 text-xs font-medium text-red-700"
          >
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{simError}</span>
          </div>
        )}

        {/* SIMULATION COMPARISON RESULTS + CHART */}
        <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-5">
          <div className="space-y-3 lg:col-span-2">
            <div className="rounded-xl border border-[#F3E4D5] bg-[#FFFCF8] p-4">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-[#777777]">
                Original Prediction
              </p>
              <div className="mt-1.5 flex items-baseline justify-between">
                <span className="text-lg font-bold text-[#333333]">
                  {simResult ? simResult.original.prediction : result.prediction}
                </span>
                <span className="text-sm font-semibold text-[#777777]">
                  {Number(
                    simResult
                      ? simResult.original.approval_probability
                      : result.approval_probability
                  ).toFixed(2)}
                  % approval
                </span>
              </div>
            </div>

            {simResult ? (
              <>
                <div className="rounded-xl border border-blue-300 bg-blue-50/70 p-4">
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-[11px] font-semibold uppercase tracking-wider text-blue-800">
                      Updated Prediction Status
                    </p>
                    {simResult.status_changed && (
                      <span className="rounded-full bg-blue-600 px-2 py-0.5 text-[10px] font-bold text-white">
                        Status Changed
                      </span>
                    )}
                  </div>
                  <div className="mt-1.5 flex items-baseline justify-between">
                    <span
                      className={`text-lg font-bold ${
                        simResult.simulated.prediction === 'Approved'
                          ? 'text-emerald-700'
                          : 'text-red-700'
                      }`}
                    >
                      {simResult.simulated.prediction}
                    </span>
                    <span className="text-sm font-bold text-blue-900">
                      {Number(simResult.simulated.approval_probability).toFixed(2)}% approval
                    </span>
                  </div>
                </div>

                <div className="rounded-xl border border-blue-200 bg-white p-4">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-[#777777]">
                    Predicted Probability Difference
                  </p>
                  <p
                    className={`mt-1 text-xl font-extrabold ${
                      simResult.probability_difference > 0
                        ? 'text-emerald-600'
                        : simResult.probability_difference < 0
                          ? 'text-red-600'
                          : 'text-[#333333]'
                    }`}
                  >
                    {simResult.probability_difference > 0 ? '+' : ''}
                    {Number(simResult.probability_difference).toFixed(2)}%
                  </p>
                  {simResult.affordability_metrics && (
                    <p className="mt-1.5 text-[11px] text-[#777777]">
                      Simulated LTI: {simResult.affordability_metrics.loan_to_income}x • Est.
                      EMI:{' '}
                      {formatIndianCurrency(
                        Math.round(simResult.affordability_metrics.estimated_monthly_emi)
                      )}
                      /mo
                    </p>
                  )}
                </div>

                {(simResult.model_reliability_warnings?.length > 0 ||
                  simResult.financial_warnings?.length > 0) && (
                  <div className="rounded-xl border border-amber-300 bg-amber-50 p-3 text-[11px] text-amber-900">
                    <p className="font-bold">Simulated Scenario Advisories:</p>
                    <ul className="mt-1 list-disc space-y-0.5 pl-4">
                      {[
                        ...(simResult.model_reliability_warnings || []),
                        ...(simResult.financial_warnings || []),
                      ]
                        .slice(0, 3)
                        .map((msg, i) => (
                          <li key={`sim-warn-${i}`}>{msg}</li>
                        ))}
                    </ul>
                  </div>
                )}
              </>
            ) : (
              <div className="rounded-xl border border-dashed border-blue-300 bg-blue-50/30 p-4 text-xs text-blue-900">
                Adjust the sliders above and click <strong>Simulate Prediction</strong> to
                compare original vs simulated outcomes using the live ML model.
              </div>
            )}
          </div>

          <div
            ref={simChartRef}
            className="rounded-xl border border-[#F3E4D5] bg-[#FFFCF8] p-4 lg:col-span-3"
          >
            <h4 className="mb-3 text-xs font-bold uppercase tracking-wider text-[#555555]">
              Original vs Simulated Comparison Chart (%)
            </h4>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={comparisonChartData}
                  margin={{ top: 8, right: 16, left: 0, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#F3E4D5" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#333333' }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#777777' }} unit="%" />
                  <Tooltip formatter={(val) => `${Number(val).toFixed(2)}%`} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar
                    dataKey="approval"
                    name="Approval Probability"
                    fill="#2563EB"
                    radius={[6, 6, 0, 0]}
                    maxBarSize={52}
                  />
                  <Bar
                    dataKey="rejection"
                    name="Rejection Probability"
                    fill="#94A3B8"
                    radius={[6, 6, 0, 0]}
                    maxBarSize={52}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>

      {/* MANDATORY DISCLAIMER */}
      <div className="rounded-xl border border-[#F3E4D5] bg-[#FFF5EB] p-4 text-xs leading-6 text-[#333333]">
        <strong>Disclaimer:</strong>{' '}
        {analysis?.disclaimer ||
          'These suggestions are generated using Explainable AI and machine learning simulations. Actual loan approval depends on the financial institution\'s assessment.'}
      </div>
    </section>
  );
}
