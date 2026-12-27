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
  GitCompare,
  Layers,
  SlidersHorizontal,
} from 'lucide-react';
import { formatIndianCurrency } from '../utils/loanValidation';

const formatSigned = (value, decimals = 4) => {
  const num = Number(value);
  if (!Number.isFinite(num)) return '0.0000';
  return `${num > 0 ? '+' : ''}${num.toFixed(decimals)}`;
};

const formatHumanFeature = (name = '') =>
  String(name)
    .replace(/^numeric__/, '')
    .replace(/^categorical__/, '')
    .replaceAll('_', ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());

export default function EnhancedXaiInsights({ explanation }) {
  if (!explanation) return null;

  const waterfall = explanation.shap_waterfall || [];
  const baseValue = Number(explanation.shap_base_value ?? 0.5);
  const comparison = explanation.shap_lime_comparison || null;
  const sensitivity = explanation.feature_sensitivity || [];

  const waterfallChartData = waterfall.map((item) => ({
    name: formatHumanFeature(item.feature),
    contribution: Number(item.shap_value),
    cumulative: Number(item.end_value),
    impact: item.impact,
  }));

  if (
    waterfall.length === 0 &&
    (!comparison || comparison.comparable_count === 0) &&
    sensitivity.length === 0
  ) {
    return null;
  }

  return (
    <div className="space-y-6">
      {/* 1. SHAP WATERFALL VISUALIZATION */}
      {waterfall.length > 0 && (
        <div className="xai-chart-card">
          <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="rounded-xl bg-[#FCE8D5] p-2.5">
                <Layers className="h-5 w-5 text-[#C85A17]" />
              </div>
              <div>
                <h3 className="text-lg font-bold text-[#333333]">
                  SHAP Cumulative Waterfall Progression
                </h3>
                <p className="text-sm text-[#777777]">
                  Step-by-step additive movement from the training baseline ({baseValue.toFixed(4)}) across top driving features.
                </p>
              </div>
            </div>
            <span className="rounded-full border border-[#F3E4D5] bg-[#FFF5EB] px-3 py-1 text-xs font-semibold text-[#333333]">
              Baseline Expected Value: {baseValue.toFixed(4)}
            </span>
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={waterfallChartData}
                layout="vertical"
                margin={{ top: 8, right: 30, left: 20, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={155}
                  tick={{ fontSize: 12 }}
                  interval={0}
                />
                <Tooltip
                  formatter={(value, name) => [
                    Number(value).toFixed(4),
                    name === 'contribution' ? 'Step Contribution' : 'Cumulative Path',
                  ]}
                />
                <ReferenceLine x={0} stroke="#A89484" />
                <Bar dataKey="contribution" name="Step Contribution" barSize={20} radius={[0, 4, 4, 0]}>
                  {waterfallChartData.map((entry, idx) => (
                    <Cell
                      key={`wf-${idx}`}
                      fill={entry.contribution >= 0 ? '#15803d' : '#b91c1c'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="xai-table">
              <thead>
                <tr>
                  <th>Step</th>
                  <th>Feature</th>
                  <th>Step Contribution</th>
                  <th>Cumulative Score</th>
                  <th>Direction</th>
                </tr>
              </thead>
              <tbody>
                {waterfall.map((row, idx) => (
                  <tr key={`wf-row-${row.feature}-${idx}`}>
                    <td className="font-semibold text-[#333333]">#{idx + 1}</td>
                    <td>{formatHumanFeature(row.feature)}</td>
                    <td className={row.shap_value >= 0 ? 'font-semibold text-emerald-700' : 'font-semibold text-red-700'}>
                      {formatSigned(row.shap_value, 4)}
                    </td>
                    <td>{Number(row.end_value).toFixed(4)}</td>
                    <td>
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                          row.shap_value >= 0
                            ? 'bg-emerald-50 text-emerald-800 border border-emerald-200'
                            : 'bg-red-50 text-red-800 border border-red-200'
                        }`}
                      >
                        {row.impact}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 2. SHAP vs LIME EXPLANATION COMPARISON */}
      {comparison && comparison.comparable_count > 0 && (
        <div className="xai-chart-card">
          <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="rounded-xl bg-[#FCE8D5] p-2.5">
                <GitCompare className="h-5 w-5 text-[#C85A17]" />
              </div>
              <div>
                <h3 className="text-lg font-bold text-[#333333]">
                  SHAP vs. LIME Consistency Comparison
                </h3>
                <p className="text-sm text-[#777777]">
                  {explanation.stability_summary || 'Cross-check local TreeSHAP contributions against LIME linear surrogate weights.'}
                </p>
              </div>
            </div>
            <span className="rounded-full border border-emerald-300 bg-emerald-50 px-3 py-1 text-xs font-bold text-emerald-800">
              Agreement: {comparison.agreement_count}/{comparison.comparable_count} features (
              {comparison.agreement_rate !== null
                ? `${Math.round(comparison.agreement_rate * 100)}%`
                : 'N/A'}
              )
            </span>
          </div>

          <div className="xai-table-wrapper">
            <table className="xai-table">
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>SHAP Value</th>
                  <th>LIME Local Condition</th>
                  <th>LIME Weight</th>
                  <th>Agreement</th>
                </tr>
              </thead>
              <tbody>
                {comparison.items.map((item) => (
                  <tr key={`cmp-${item.feature}`}>
                    <td className="font-semibold text-[#333333]">
                      {formatHumanFeature(item.feature)}
                    </td>
                    <td className={item.shap_value >= 0 ? 'text-emerald-700 font-semibold' : 'text-red-700 font-semibold'}>
                      {formatSigned(item.shap_value, 4)}
                    </td>
                    <td className="text-xs text-[#555555]">{item.condition}</td>
                    <td className={item.lime_weight >= 0 ? 'text-emerald-700 font-semibold' : 'text-red-700 font-semibold'}>
                      {formatSigned(item.lime_weight, 4)}
                    </td>
                    <td>
                      <span
                        className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                          item.agreement === 'Aligned'
                            ? 'border-emerald-300 bg-emerald-50 text-emerald-800'
                            : 'border-amber-300 bg-amber-50 text-amber-900'
                        }`}
                      >
                        {item.agreement}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 3. FEATURE SENSITIVITY ANALYSIS */}
      {sensitivity.length > 0 && (
        <div className="xai-chart-card">
          <div className="mb-4 flex items-start gap-3">
            <div className="rounded-xl bg-[#FCE8D5] p-2.5">
              <SlidersHorizontal className="h-5 w-5 text-[#C85A17]" />
            </div>
            <div>
              <h3 className="text-lg font-bold text-[#333333]">
                Single-Feature Sensitivity Probe
              </h3>
              <p className="text-sm text-[#777777]">
                Controlled single-variable perturbations executed on the trained model showing local probability responsiveness.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {sensitivity.map((item) => {
              const isCurrencyField = item.field === 'loan_amount' || item.field === 'income_annum';
              const fmtVal = (v) =>
                isCurrencyField ? formatIndianCurrency(Math.round(Number(v))) : String(v);
              return (
                <div
                  key={item.scenario}
                  className="rounded-xl border border-[#F3E4D5] bg-[#FFFCF8] p-4"
                >
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-xs font-bold text-[#333333]">{item.scenario}</p>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[11px] font-bold ${
                        item.delta_pp > 0
                          ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                          : item.delta_pp < 0
                          ? 'bg-red-50 text-red-700 border border-red-200'
                          : 'bg-slate-100 text-slate-700'
                      }`}
                    >
                      {item.delta_pp > 0 ? '+' : ''}
                      {item.delta_pp.toFixed(2)} pp
                    </span>
                  </div>
                  <p className="mt-2 text-xs text-[#666666]">
                    {fmtVal(item.original_value)} → <strong>{fmtVal(item.perturbed_value)}</strong>
                  </p>
                  <p className="mt-1 text-[11px] text-[#777777]">
                    Approval probability: {item.base_probability.toFixed(2)}% →{' '}
                    <strong className="text-[#333333]">{item.perturbed_probability.toFixed(2)}%</strong>
                  </p>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
