
import { useEffect, useState } from 'react';

import {
  ShieldCheck,
  RefreshCw,
  AlertCircle,
  GraduationCap,
  BriefcaseBusiness,
  CheckCircle2,
  Activity,
  TrendingUp,
  Info,
  BarChart3,
} from 'lucide-react';

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  LabelList,
} from 'recharts';

import { getFairness } from './api';

const METRICS = [
  {
    key: 'accuracy',
    title: 'Accuracy',
    description: 'Correct predictions across groups',
    color: '#D96B27',
  },
  {
    key: 'selection_rate',
    title: 'Selection Rate',
    description: 'Percentage of applicants approved',
    color: '#F4A261',
  },
  {
    key: 'true_positive_rate',
    title: 'True Positive Rate',
    description: 'Correct approval recall across qualified applicants',
    color: '#0F766E',
  },
  {
    key: 'false_positive_rate',
    title: 'False Positive Rate',
    description: 'Incorrect approval rate',
    color: '#E5B28A',
  },
  {
    key: 'false_negative_rate',
    title: 'False Negative Rate',
    description: 'Incorrect rejection rate',
    color: '#B8A292',
  },
];

const ATTRIBUTE_LABELS = {
  education: 'Education',
  self_employed: 'Employment Status',
  income_group: 'Income Brackets',
  asset_ownership_group: 'Asset Ownership Groups',
};

function FairnessAnalysis() {
  const [data, setData] = useState(null);
  const [selectedAttribute, setSelectedAttribute] = useState('all');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadFairness = async () => {
    try {
      setLoading(true);
      setError('');

      const response = await getFairness();

      if (response.status !== 'success') {
        throw new Error('Unable to load fairness report.');
      }

      setData(response);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        err.message ||
        'Unable to connect to backend.'
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let active = true;
    getFairness()
      .then((response) => {
        if (!active) return;
        if (response.status !== 'success') {
          throw new Error('Unable to load fairness report.');
        }
        setData(response);
        setError('');
      })
      .catch((err) => {
        if (!active) return;
        setError(
          err.response?.data?.detail ||
            err.message ||
            'Unable to connect to backend.'
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const formatPercent = (value) =>
    `${(Number(value || 0) * 100).toFixed(2)}%`;

  const formatGap = (value) =>
    `${(Number(value || 0) * 100).toFixed(2)} pp`;

  const getMaximumGap = (metric) => {
    if (!data?.fairness_summary?.length) return 0;

    return Math.max(
      ...data.fairness_summary.map(
        (item) => Number(item.metric_gaps?.[metric] || 0)
      )
    );
  };

  const getLargestGap = (metric) => {
    if (!data?.fairness_summary?.length) return null;

    return data.fairness_summary.reduce((largest, item) => {
      const value = Number(item.metric_gaps?.[metric] || 0);

      if (!largest || value > largest.value) {
        return {
          attribute: item.sensitive_attribute,
          value,
        };
      }

      return largest;
    }, null);
  };

  const getMetricData = (attribute, metric) => {
    return (data?.group_results || [])
      .filter((item) => item.sensitive_attribute === attribute)
      .map((item) => ({
        group: item.group,
        value: Number(item[metric] || 0),
      }));
  };

  const metricCards = [
    {
      title: 'Accuracy Gap',
      value: getMaximumGap('accuracy'),
      description: 'Difference in prediction accuracy',
      icon: CheckCircle2,
      color: 'blue',
    },
    {
      title: 'Selection Rate Gap',
      value: getMaximumGap('selection_rate'),
      description: 'Difference in approval selection',
      icon: Activity,
      color: 'green',
    },
    {
      title: 'False Positive Gap',
      value: getMaximumGap('false_positive_rate'),
      description: 'Difference in false approval rate',
      icon: AlertCircle,
      color: 'orange',
    },
    {
      title: 'False Negative Gap',
      value: getMaximumGap('false_negative_rate'),
      description: 'Difference in false rejection rate',
      icon: ShieldCheck,
      color: 'purple',
    },
  ];

  const visibleGroups = (data?.group_results || []).filter(
    (item) => selectedAttribute === 'all' || item.sensitive_attribute === selectedAttribute
  );
  const availableAttributes = Array.from(
    new Set((data?.group_results || []).map((item) => item.sensitive_attribute))
  );

  const education = (data?.group_results || []).filter(
    (item) => item.sensitive_attribute === 'education'
  );

  const employment = (data?.group_results || []).filter(
    (item) => item.sensitive_attribute === 'self_employed'
  );

  if (loading) {
    return (
      <div className="flex min-h-[400px] items-center justify-center">
        <RefreshCw className="mr-3 animate-spin text-[#F4A261]" />
        <span className="text-[#777777]">
          Loading fairness analysis...
        </span>
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl border border-[#F4A261] bg-[#FFF5EB] p-6">
        <div className="flex items-center gap-3 text-[#333333]">
          <AlertCircle className="text-[#F4A261]" size={22} />
          <h2 className="font-semibold">
            Fairness Report Unavailable
          </h2>
        </div>

        <p className="mt-2 text-sm text-[#777777]">{error}</p>

        <button
          onClick={loadFairness}
          className="mt-4 rounded-xl bg-[#F4A261] px-4 py-2 text-sm font-semibold text-white hover:bg-[#EE944D]"
        >
          Try Again
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">

      {/* Header */}
      <section className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-[#FCE8D5] border border-[#F3E4D5] p-3">
              <ShieldCheck className="text-[#F4A261]" size={25} />
            </div>

            <div>
              <h2 className="text-2xl font-bold text-[#333333]">
                Fairness Analysis
              </h2>

              <p className="mt-1 text-sm text-[#777777]">
                Responsible AI monitoring and group performance evaluation.
              </p>
            </div>
          </div>
        </div>

        <button
          onClick={loadFairness}
          className="flex items-center gap-2 rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] px-4 py-2.5 text-sm font-semibold text-[#333333] shadow-sm transition hover:bg-[#FFF5EB] hover:border-[#F4A261]"
        >
          <RefreshCw size={16} className="text-[#F4A261]" />
          Refresh Report
        </button>
      </section>

      {/* Report Status */}
      <section className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#F3E4D5] bg-[#FFF5EB] p-4">
        <div className="flex items-center gap-3">
          <div className="rounded-lg bg-[#FFFFFF] border border-[#F3E4D5] p-2">
            <ShieldCheck className="text-[#F4A261]" size={21} />
          </div>

          <div>
            <h3 className="font-semibold text-[#333333]">
              Fairness Report Loaded
            </h3>

            <p className="text-xs text-[#777777]">
              Source: {data?.report || 'Fairness report'}
            </p>
          </div>
        </div>

        <span className="rounded-full border border-[#F4A261]/50 bg-[#FCE8D5] px-3 py-1.5 text-xs font-bold text-[#333333]">
          <span className="mr-1.5 text-[#F4A261]">●</span>
          Healthy
        </span>
      </section>

      {/* KPI Cards */}
      <section>
        <div className="mb-4 flex items-center gap-2">
          <BarChart3 size={19} className="text-[#F4A261]" />
          <h3 className="font-bold text-[#333333]">
            Fairness Overview
          </h3>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {metricCards.map((metric) => {
            const Icon = metric.icon;

            return (
              <div
                key={metric.title}
                className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-5 shadow-sm transition hover:-translate-y-0.5 hover:shadow-md"
              >
                <div className="flex items-center justify-between">
                  <div className="rounded-xl p-3 bg-[#FCE8D5] text-[#F4A261]">
                    <Icon size={22} />
                  </div>

                  <span className="text-xs font-medium text-[#777777]">
                    Group Gap
                  </span>
                </div>

                <h2 className="mt-4 text-2xl font-bold text-[#333333]">
                  {formatGap(metric.value)}
                </h2>

                <p className="mt-1 text-sm font-semibold text-[#333333]">
                  {metric.title}
                </p>

                <p className="mt-1 text-xs text-[#777777]">
                  {metric.description}
                </p>
              </div>
            );
          })}
        </div>
      </section>

      {/* Education and Employment Group Cards */}
      <section className="grid grid-cols-1 gap-4 xl:grid-cols-2">

        <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-5 shadow-sm">
          <div className="mb-4 flex items-center gap-3">
            <div className="rounded-lg bg-[#FCE8D5] p-2.5">
              <GraduationCap className="text-[#F4A261]" size={22} />
            </div>

            <div>
              <h3 className="font-bold text-[#333333]">
                Education Groups
              </h3>
              <p className="text-xs text-[#777777]">
                Graduate vs Not Graduate
              </p>
            </div>
          </div>

          <div className="space-y-3">
            {education.map((item) => (
              <div
                key={item.group}
                className="flex items-center justify-between rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] p-3.5"
              >
                <span className="text-sm font-medium text-[#333333]">
                  {item.group}
                </span>

                <div className="text-right">
                  <p className="font-bold text-[#333333]">
                    {formatPercent(item.accuracy)}
                  </p>
                  <p className="text-xs text-[#777777]">
                    Accuracy
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-5 shadow-sm">
          <div className="mb-4 flex items-center gap-3">
            <div className="rounded-lg bg-[#FCE8D5] p-2.5">
              <BriefcaseBusiness className="text-[#F4A261]" size={22} />
            </div>

            <div>
              <h3 className="font-bold text-[#333333]">
                Employment Groups
              </h3>
              <p className="text-xs text-[#777777]">
                Self-employed vs Not Self-employed
              </p>
            </div>
          </div>

          <div className="space-y-3">
            {employment.map((item) => (
              <div
                key={item.group}
                className="flex items-center justify-between rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] p-3.5"
              >
                <span className="text-sm font-medium text-[#333333]">
                  {item.group}
                </span>

                <div className="text-right">
                  <p className="font-bold text-[#333333]">
                    {formatPercent(item.accuracy)}
                  </p>
                  <p className="text-xs text-[#777777]">
                    Accuracy
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>

      </section>

      {/* Individual Metric Charts */}
      <section>
        <div className="mb-4">
          <h3 className="font-bold text-[#333333]">
            Detailed Group Performance
          </h3>

          <p className="mt-1 text-sm text-[#777777]">
            Individual metric comparisons across education and employment groups.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
          {METRICS.map((metric) => {
            const chartData = [
              ...getMetricData('education', metric.key),
              ...getMetricData('self_employed', metric.key),
            ];

            return (
              <div
                key={metric.key}
                className="rounded-2xl border border-[#F3E4D5] bg-[#FFFFFF] p-5 shadow-sm"
              >
                <div className="mb-4 flex items-center justify-between gap-3">
                  <div>
                    <h4 className="font-bold text-[#333333]">
                      {metric.title}
                    </h4>

                    <p className="mt-1 text-xs text-[#777777]">
                      {metric.description}
                    </p>
                  </div>

                  <div className="rounded-lg p-2 bg-[#FCE8D5]">
                    <TrendingUp
                      size={19}
                      className="text-[#F4A261]"
                    />
                  </div>
                </div>

                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={chartData}
                      margin={{
                        top: 22,
                        right: 12,
                        left: 0,
                        bottom: 5,
                      }}
                    >
                      <CartesianGrid
                        strokeDasharray="3 3"
                        vertical={false}
                        stroke="#F3E4D5"
                      />

                      <XAxis
                        dataKey="group"
                        tick={{ fontSize: 11, fill: '#777777' }}
                        axisLine={false}
                        tickLine={false}
                      />

                      <YAxis
                        domain={[0, (max) => Math.max(max * 1.2, 0.01)]}
                        tickFormatter={(value) =>
                          `${(value * 100).toFixed(1)}%`
                        }
                        tick={{ fontSize: 10, fill: '#777777' }}
                        axisLine={false}
                        tickLine={false}
                        width={52}
                      />

                      <Tooltip
                        formatter={(value) => formatPercent(value)}
                        contentStyle={{
                          borderRadius: '10px',
                          border: '1px solid #F3E4D5',
                          backgroundColor: '#FFFFFF',
                        }}
                      />

                      <Bar
                        dataKey="value"
                        name={metric.title}
                        fill={metric.color}
                        radius={[6, 6, 0, 0]}
                        maxBarSize={48}
                      >
                        <LabelList
                          dataKey="value"
                          position="top"
                          formatter={(value) =>
                            `${(value * 100).toFixed(2)}%`
                          }
                          style={{
                            fontSize: 10,
                            fill: '#333333',
                          }}
                        />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Attribute Filter Bar */}
      {availableAttributes.length > 0 && (
        <section className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setSelectedAttribute('all')}
            className={`rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
              selectedAttribute === 'all'
                ? 'border-[#D96B27] bg-[#FCE8D5] text-[#333333]'
                : 'border-[#F3E4D5] bg-white text-[#555555] hover:bg-[#FFF5EB]'
            }`}
          >
            All Subgroup Dimensions ({availableAttributes.length})
          </button>
          {availableAttributes.map((attr) => (
            <button
              key={attr}
              type="button"
              onClick={() => setSelectedAttribute(attr)}
              className={`rounded-xl border px-3.5 py-2 text-xs font-semibold transition ${
                selectedAttribute === attr
                  ? 'border-[#D96B27] bg-[#FCE8D5] text-[#333333]'
                  : 'border-[#F3E4D5] bg-white text-[#555555] hover:bg-[#FFF5EB]'
              }`}
            >
              {ATTRIBUTE_LABELS[attr] || attr.replaceAll('_', ' ')}
            </button>
          ))}
        </section>
      )}

      {/* Group-wise Results */}
      <section className="overflow-hidden rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] shadow-sm">
        <div className="border-b border-[#F3E4D5] p-5">
          <h3 className="font-bold text-[#333333]">
            Group-wise Fairness Metrics
          </h3>

          <p className="mt-1 text-xs text-[#777777]">
            Aggregated subgroup metrics across Education, Employment, Income, and Asset tiers (minimum 30 samples recommended per group).
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[880px] text-left text-sm">
            <thead className="bg-[#FFF5EB] text-xs uppercase text-[#777777]">
              <tr>
                <th className="px-5 py-4">Attribute</th>
                <th className="px-5 py-4">Group</th>
                <th className="px-5 py-4">Sample Size</th>
                <th className="px-5 py-4">Accuracy</th>
                <th className="px-5 py-4">Selection Rate</th>
                <th className="px-5 py-4">True Positive</th>
                <th className="px-5 py-4">False Positive</th>
                <th className="px-5 py-4">False Negative</th>
              </tr>
            </thead>

            <tbody className="divide-y divide-[#F3E4D5]">
              {visibleGroups.map((item, index) => (
                <tr
                  key={`${item.sensitive_attribute}-${item.group}-${index}`}
                  className="transition hover:bg-[#FFF5EB]"
                >
                  <td className="px-5 py-4 font-semibold capitalize text-[#333333]">
                    {ATTRIBUTE_LABELS[item.sensitive_attribute] ||
                      item.sensitive_attribute.replaceAll('_', ' ')}
                  </td>

                  <td className="px-5 py-4 font-medium text-[#333333]">
                    <span>{item.group}</span>
                    {item.insufficient_data && (
                      <span className="ml-2 rounded-full border border-amber-300 bg-amber-50 px-2 py-0.5 text-[10px] font-bold text-amber-800">
                        Low Sample (&lt;30)
                      </span>
                    )}
                  </td>

                  <td className="px-5 py-4 text-[#555555]">
                    {item.sample_size !== undefined ? item.sample_size : '—'}
                  </td>

                  <td className="px-5 py-4 font-semibold text-[#333333]">
                    {formatPercent(item.accuracy)}
                  </td>

                  <td className="px-5 py-4 text-[#777777]">
                    {formatPercent(item.selection_rate)}
                  </td>

                  <td className="px-5 py-4 text-emerald-700 font-semibold">
                    {item.true_positive_rate !== undefined
                      ? formatPercent(item.true_positive_rate)
                      : '—'}
                  </td>

                  <td className="px-5 py-4 text-[#777777]">
                    {formatPercent(item.false_positive_rate)}
                  </td>

                  <td className="px-5 py-4 text-[#777777]">
                    {formatPercent(item.false_negative_rate)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Metric Gap Comparison */}
      <section className="rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-5 shadow-sm">
        <h3 className="font-bold text-[#333333]">
          Fairness Disparity Summary (Fairlearn)
        </h3>

        <p className="mb-4 mt-1 text-xs text-[#777777]">
          Demographic Parity Difference, Equal Opportunity Difference (TPR gap), and Equalized Odds Difference per dimension.
        </p>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[760px] text-left text-sm">
            <thead className="bg-[#FFF5EB] text-xs uppercase text-[#777777]">
              <tr>
                <th className="px-4 py-3">Attribute</th>
                <th className="px-4 py-3">Demographic Parity Diff</th>
                <th className="px-4 py-3">Equal Opportunity Diff</th>
                <th className="px-4 py-3">Equalized Odds Diff</th>
                <th className="px-4 py-3">Accuracy Gap</th>
                <th className="px-4 py-3">Status</th>
              </tr>
            </thead>

            <tbody className="divide-y divide-[#F3E4D5]">
              {data?.fairness_summary?.map((item) => (
                <tr key={item.sensitive_attribute}>
                  <td className="px-4 py-3 font-semibold capitalize text-[#333333]">
                    {ATTRIBUTE_LABELS[item.sensitive_attribute] ||
                      item.sensitive_attribute.replaceAll('_', ' ')}
                  </td>

                  <td className="px-4 py-3 font-medium text-[#333333]">
                    {formatGap(
                      item.demographic_parity_difference ?? item.metric_gaps?.selection_rate
                    )}
                  </td>

                  <td className="px-4 py-3 font-medium text-[#333333]">
                    {formatGap(
                      item.equal_opportunity_difference ?? item.metric_gaps?.true_positive_rate
                    )}
                  </td>

                  <td className="px-4 py-3 font-medium text-[#333333]">
                    {formatGap(item.equalized_odds_difference)}
                  </td>

                  <td className="px-4 py-3 font-medium text-[#777777]">
                    {formatGap(item.metric_gaps?.accuracy)}
                  </td>

                  <td className="px-4 py-3">
                    {item.insufficient_data_warning ? (
                      <span className="rounded-full border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-[11px] font-bold text-amber-800">
                        Small Subgroup Warning
                      </span>
                    ) : (
                      <span className="rounded-full border border-emerald-300 bg-emerald-50 px-2.5 py-0.5 text-[11px] font-bold text-emerald-800">
                        Adequate Samples
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Automatic Insights */}
      <section className="rounded-2xl border border-[#F3E4D5] bg-[#FFF5EB] p-5">
        <div className="mb-4 flex items-center gap-2">
          <div className="rounded-lg bg-[#FFFFFF] border border-[#F3E4D5] p-2">
            <Activity className="text-[#F4A261]" size={21} />
          </div>

          <div>
            <h3 className="font-bold text-[#333333]">
              Fairness Insights
            </h3>

            <p className="text-xs text-[#777777]">
              Automatically generated from the current report.
            </p>
          </div>
        </div>

        <div className="space-y-3">
          {METRICS.map((metric) => {
            const largest = getLargestGap(metric.key);

            return (
              <div
                key={metric.key}
                className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] p-3.5"
              >
                <div>
                  <p className="text-sm font-semibold text-[#333333]">
                    {metric.title}
                  </p>

                  <p className="text-xs text-[#777777]">
                    Largest observed difference:
                    {' '}
                    {largest?.attribute?.replace('_', ' ') || 'N/A'}
                  </p>
                </div>

                <span className="rounded-lg border border-[#F4A261]/50 bg-[#FCE8D5] px-3 py-1.5 text-sm font-bold text-[#333333]">
                  {formatGap(largest?.value || 0)}
                </span>
              </div>
            );
          })}
        </div>

        <div className="mt-4 flex items-start gap-2 rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] p-3.5">
          <Info className="mt-0.5 shrink-0 text-[#F4A261]" size={18} />

          <p className="text-xs leading-5 text-[#777777]">
            These results are descriptive comparisons of model performance.
            A small group gap does not by itself prove fairness. A complete
            assessment should also consider group sample sizes, data quality,
            context, and appropriate fairness criteria.
          </p>
        </div>
      </section>

    </div>
  );
}

export default FairnessAnalysis;
