import { useCallback, useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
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
  AlertCircle,
  BarChart3,
  BrainCircuit,
  CheckCircle2,
  Clock,
  RefreshCw,
  ShieldCheck,
} from 'lucide-react';

import { getAdminModelPerformance } from '@/api';

export default function AdminDashboardPage() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const fetchDashboard = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const payload = await getAdminModelPerformance();
      setData(payload);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          'Unable to load administrator model performance dashboard.'
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    const init = async () => {
      try {
        const payload = await getAdminModelPerformance();
        if (active) {
          setData(payload);
          setError('');
        }
      } catch (err) {
        if (active) {
          setError(
            err.response?.data?.detail ||
              'Unable to load administrator model performance dashboard.'
          );
        }
      } finally {
        if (active) setLoading(false);
      }
    };
    init();
    return () => {
      active = false;
    };
  }, []);

  const live = data?.live_application_stats;
  const latency = data?.latency_stats;
  const offline = data?.offline_evaluation;
  const testMetrics = offline?.training_summary?.test_metrics;
  const activeModel = offline?.active_model;
  const curves = offline?.curves;
  const cm = curves?.confusion_matrix;

  const formatMetric = (val) =>
    val === undefined || val === null ? '—' : `${(Number(val) * 100).toFixed(2)}%`;

  return (
    <div className="space-y-6">
      <section className="welcome-section">
        <div>
          <p className="eyebrow">ADMINISTRATION • MODEL OBSERVABILITY</p>
          <h2>Model Performance &amp; Decision Audit Dashboard</h2>
          <p>
            Separates live database prediction telemetry from offline test-split validation, ROC/calibration curves, SHAP global importance, and Fairlearn audits.
          </p>
        </div>

        <button
          type="button"
          onClick={fetchDashboard}
          disabled={loading}
          className="refresh-button"
        >
          <RefreshCw size={16} className={`text-[#C85A17] ${loading ? 'spin' : ''}`} />
          Refresh Metrics
        </button>
      </section>

      {error && (
        <div className="error-banner" role="alert">
          <AlertCircle size={19} />
          <span>{error}</span>
        </div>
      )}

      {loading && !data ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4 animate-pulse">
          {[1, 2, 3, 4].map((item) => (
            <div key={item} className="h-28 rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8]" />
          ))}
        </div>
      ) : (
        <>
          {/* SECTION A: LIVE PRODUCTION / APPLICATION TELEMETRY */}
          <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-5 shadow-sm">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-base font-bold text-[#333333]">
                  Live Application Statistics (Database Records)
                </h3>
                <p className="text-xs text-[#777777]">{live?.note}</p>
              </div>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-[#F3E4D5] bg-white px-3 py-1 text-xs font-semibold text-[#333333]">
                <Clock className="h-3.5 w-3.5 text-[#C85A17]" />
                {latency?.sample_count > 0
                  ? `Mean Latency: ${latency.mean_ms} ms (P95: ${latency.p95_ms} ms)`
                  : 'Latency: No live inference samples in current worker'}
              </span>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-xl border border-[#F3E4D5] bg-white p-4">
                <span className="text-xs text-[#777777]">Total Applications</span>
                <strong className="mt-1 block text-2xl font-bold text-[#333333]">
                  {Number(live?.total_applications ?? 0).toLocaleString('en-IN')}
                </strong>
              </div>
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-4">
                <span className="text-xs text-emerald-800">Predicted Approvals</span>
                <strong className="mt-1 block text-2xl font-bold text-emerald-900">
                  {Number(live?.predicted_approvals ?? 0).toLocaleString('en-IN')}
                </strong>
              </div>
              <div className="rounded-xl border border-red-200 bg-red-50/70 p-4">
                <span className="text-xs text-red-800">Predicted Rejections</span>
                <strong className="mt-1 block text-2xl font-bold text-red-900">
                  {Number(live?.predicted_rejections ?? 0).toLocaleString('en-IN')}
                </strong>
              </div>
              <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-4">
                <span className="text-xs text-amber-900">Manual Review Recommended</span>
                <strong className="mt-1 block text-2xl font-bold text-amber-900">
                  {Number(live?.manual_review_recommendations ?? 0).toLocaleString('en-IN')}
                </strong>
              </div>
            </div>

            {live?.daily_trends?.length > 0 && (
              <div className="mt-5 h-60 rounded-xl border border-[#F3E4D5] bg-white p-4">
                <h4 className="mb-2 text-xs font-bold uppercase tracking-wider text-[#777777]">
                  Application Volume Trend (Last 14 Active Days)
                </h4>
                <ResponsiveContainer width="100%" height="88%">
                  <BarChart data={live.daily_trends}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#F3E4D5" />
                    <XAxis dataKey="date" tick={{ fontSize: 11 }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    <Bar dataKey="approved" name="Approved" fill="#15803d" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="rejected" name="Rejected" fill="#b91c1c" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {/* SECTION B: OFFLINE MODEL METADATA & METRICS */}
          <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-5 shadow-sm">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <BrainCircuit className="h-5 w-5 text-[#C85A17]" />
                <div>
                  <h3 className="text-base font-bold text-[#333333]">
                    Offline Validation &amp; Model Artifact Profile
                  </h3>
                  <p className="text-xs text-[#777777]">{offline?.note}</p>
                </div>
              </div>
              <span className="rounded-full border border-[#F4A261]/50 bg-[#FCE8D5] px-3 py-1 text-xs font-bold text-[#333333]">
                {activeModel?.name} ({activeModel?.version})
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              {[
                ['Test Accuracy', formatMetric(testMetrics?.accuracy)],
                ['Precision', formatMetric(testMetrics?.precision)],
                ['Recall', formatMetric(testMetrics?.recall)],
                ['F1-Score', formatMetric(testMetrics?.f1_score)],
                ['ROC-AUC', Number(testMetrics?.roc_auc ?? 0).toFixed(5)],
                ['Brier Score', Number(testMetrics?.brier_score ?? 0).toFixed(5)],
              ].map(([label, val]) => (
                <div key={label} className="rounded-xl border border-[#F3E4D5] bg-white p-3.5">
                  <p className="text-[11px] font-medium text-[#777777]">{label}</p>
                  <p className="mt-1 text-lg font-extrabold text-[#333333]">{val}</p>
                </div>
              ))}
            </div>

            <div className="mt-4 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-xl border border-[#F3E4D5] bg-white p-3">
                <span className="text-[#777777]">Dataset Version</span>
                <strong className="mt-0.5 block text-[#333333]">
                  {activeModel?.dataset_version || '—'}
                </strong>
              </div>
              <div className="rounded-xl border border-[#F3E4D5] bg-white p-3">
                <span className="text-[#777777]">Training Regime</span>
                <strong className="mt-0.5 block text-[#333333]">
                  {activeModel?.selected_regime || 'original_only'} (
                  {activeModel?.calibrated ? 'Sigmoid Calibrated' : 'Uncalibrated'})
                </strong>
              </div>
              <div className="rounded-xl border border-[#F3E4D5] bg-white p-3">
                <span className="text-[#777777]">Processed Feature Count</span>
                <strong className="mt-0.5 block text-[#333333]">
                  {activeModel?.feature_count ?? '—'} engineered features
                </strong>
              </div>
              <div className="rounded-xl border border-[#F3E4D5] bg-white p-3">
                <span className="text-[#777777]">Last Trained Timestamp</span>
                <strong className="mt-0.5 block truncate text-[#333333]">
                  {activeModel?.trained_at
                    ? new Date(activeModel.trained_at).toLocaleString('en-IN')
                    : '—'}
                </strong>
              </div>
            </div>
          </div>

          {/* SECTION C: ROC CURVE, CALIBRATION CURVE & CONFUSION MATRIX */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
            <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-5 shadow-sm">
              <h3 className="text-sm font-bold text-[#333333]">ROC Curve (Test Set)</h3>
              <p className="text-xs text-[#777777]">
                ROC-AUC: {Number(testMetrics?.roc_auc ?? 0).toFixed(5)} across {curves?.test_samples ?? 0} held-out applications
              </p>
              <div className="mt-3 h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={curves?.roc_curve || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#F3E4D5" />
                    <XAxis dataKey="fpr" tick={{ fontSize: 10 }} label={{ value: 'FPR', position: 'insideBottom', offset: -2, fontSize: 10 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Line type="monotone" dataKey="tpr" name="True Positive Rate" stroke="#D96B27" strokeWidth={2.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-5 shadow-sm">
              <h3 className="text-sm font-bold text-[#333333]">Probability Calibration Curve</h3>
              <p className="text-xs text-[#777777]">
                Predicted probability vs empirical positive rate (Brier: {Number(testMetrics?.brier_score ?? 0).toFixed(5)})
              </p>
              <div className="mt-3 h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={curves?.calibration_curve || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#F3E4D5" />
                    <XAxis dataKey="mean_predicted_prob" tick={{ fontSize: 10 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Line type="monotone" dataKey="fraction_of_positives" name="Observed Positive Fraction" stroke="#0F766E" strokeWidth={2.5} dot />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-5 shadow-sm">
              <h3 className="text-sm font-bold text-[#333333]">Test Split Confusion Matrix</h3>
              <p className="text-xs text-[#777777]">
                Held-out original applicant classifications (n={curves?.test_samples ?? 0})
              </p>
              {cm ? (
                <div className="mt-4 grid grid-cols-2 gap-3 text-center">
                  <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-4">
                    <span className="text-[11px] font-semibold text-emerald-800">True Negative (TN)</span>
                    <strong className="mt-1 block text-2xl font-extrabold text-emerald-900">{cm.tn}</strong>
                  </div>
                  <div className="rounded-xl border border-amber-200 bg-amber-50 p-4">
                    <span className="text-[11px] font-semibold text-amber-800">False Positive (FP)</span>
                    <strong className="mt-1 block text-2xl font-extrabold text-amber-900">{cm.fp}</strong>
                  </div>
                  <div className="rounded-xl border border-red-200 bg-red-50 p-4">
                    <span className="text-[11px] font-semibold text-red-800">False Negative (FN)</span>
                    <strong className="mt-1 block text-2xl font-extrabold text-red-900">{cm.fn}</strong>
                  </div>
                  <div className="rounded-xl border border-emerald-300 bg-emerald-100/70 p-4">
                    <span className="text-[11px] font-semibold text-emerald-900">True Positive (TP)</span>
                    <strong className="mt-1 block text-2xl font-extrabold text-emerald-950">{cm.tp}</strong>
                  </div>
                </div>
              ) : (
                <p className="mt-4 text-xs text-[#777777]">Confusion matrix unavailable.</p>
              )}
            </div>
          </div>

          {/* SECTION D: BENCHMARK MODEL COMPARISON TABLE & GLOBAL SHAP */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-5">
            <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-5 shadow-sm xl:col-span-3">
              <div className="mb-3 flex items-center gap-2">
                <BarChart3 className="h-5 w-5 text-[#C85A17]" />
                <div>
                  <h3 className="text-base font-bold text-[#333333]">
                    Offline Model Evaluation Comparison
                  </h3>
                  <p className="text-xs text-[#777777]">
                    Identical split benchmark comparison without fabricated scores.
                  </p>
                </div>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#F3E4D5] text-[#777777]">
                      <th className="py-2 pr-3 font-semibold">Model</th>
                      <th className="py-2 pr-3 font-semibold">Accuracy</th>
                      <th className="py-2 pr-3 font-semibold">Precision</th>
                      <th className="py-2 pr-3 font-semibold">Recall</th>
                      <th className="py-2 pr-3 font-semibold">F1</th>
                      <th className="py-2 pr-3 font-semibold">ROC-AUC</th>
                      <th className="py-2 pr-3 font-semibold">Brier</th>
                      <th className="py-2 font-semibold">OOD Check</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(offline?.model_comparison || []).map((row) => {
                      const isSelected = row.Model === activeModel?.name;
                      return (
                        <tr
                          key={`${row.Dataset_Regime}-${row.Model}`}
                          className={`border-b border-[#F3E4D5]/60 ${isSelected ? 'bg-[#FFF5EB] font-semibold' : ''}`}
                        >
                          <td className="py-2 pr-3 text-[#333333]">
                            {row.Model}
                            {isSelected && (
                              <span className="ml-1.5 inline-flex items-center gap-0.5 rounded bg-[#FCE8D5] px-1.5 py-0.5 text-[10px] font-bold text-[#9A430D]">
                                <CheckCircle2 className="h-3 w-3" /> Active
                              </span>
                            )}
                          </td>
                          <td className="py-2 pr-3">{formatMetric(row.Accuracy)}</td>
                          <td className="py-2 pr-3">{formatMetric(row.Precision)}</td>
                          <td className="py-2 pr-3">{formatMetric(row.Recall)}</td>
                          <td className="py-2 pr-3">{formatMetric(row.F1_Score)}</td>
                          <td className="py-2 pr-3">{Number(row.ROC_AUC).toFixed(4)}</td>
                          <td className="py-2 pr-3">{Number(row.Brier_Score).toFixed(4)}</td>
                          <td className="py-2">
                            {row.OOD_Stress_Passed ? (
                              <span className="text-emerald-700 font-semibold">Passed</span>
                            ) : (
                              <span className="text-amber-700 font-semibold">Flagged</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-5 shadow-sm xl:col-span-2">
              <div className="mb-3 flex items-center gap-2">
                <Activity className="h-5 w-5 text-[#C85A17]" />
                <div>
                  <h3 className="text-base font-bold text-[#333333]">
                    Global SHAP Feature Importance
                  </h3>
                  <p className="text-xs text-[#777777]">Mean |SHAP| magnitude across test records</p>
                </div>
              </div>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={(offline?.global_shap_importance || []).slice(0, 8)}
                    layout="vertical"
                    margin={{ top: 4, right: 20, left: 20, bottom: 4 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                    <XAxis type="number" tick={{ fontSize: 10 }} />
                    <YAxis
                      type="category"
                      dataKey="feature"
                      width={130}
                      tick={{ fontSize: 10 }}
                      tickFormatter={(v) => String(v).replace(/^(numeric|categorical)__/, '')}
                    />
                    <Tooltip formatter={(val) => Number(val).toFixed(5)} />
                    <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#D96B27" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* SECTION E: AGGREGATED FAIRNESS SNAPSHOT */}
          {offline?.fairness_detailed?.original_test_fairness && (
            <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-5 shadow-sm">
              <div className="mb-3 flex items-center gap-2">
                <ShieldCheck className="h-5 w-5 text-[#C85A17]" />
                <div>
                  <h3 className="text-base font-bold text-[#333333]">
                    Aggregated Fairness Snapshot (Real Test Set)
                  </h3>
                  <p className="text-xs text-[#777777]">
                    {offline.fairness_detailed.note}
                  </p>
                </div>
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                {Object.entries(offline.fairness_detailed.original_test_fairness).map(([attr, metrics]) => (
                  <div key={attr} className="rounded-xl border border-[#F3E4D5] bg-white p-3.5 text-xs">
                    <p className="font-bold capitalize text-[#333333]">
                      {attr.replaceAll('_', ' ')}
                    </p>
                    <p className="mt-1.5 text-[#555555]">
                      Demographic Parity Diff:{' '}
                      <strong>{(Number(metrics.demographic_parity_difference || 0) * 100).toFixed(2)} pp</strong>
                    </p>
                    <p className="text-[#555555]">
                      Equal Opportunity Diff:{' '}
                      <strong>{(Number(metrics.equal_opportunity_difference || 0) * 100).toFixed(2)} pp</strong>
                    </p>
                    <p className="text-[#555555]">
                      Equalized Odds Diff:{' '}
                      <strong>{(Number(metrics.equalized_odds_difference || 0) * 100).toFixed(2)} pp</strong>
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
