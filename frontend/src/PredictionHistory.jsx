import { useEffect, useMemo, useState } from 'react';

import {
  RefreshCw,
  ArrowLeft,
  History,
  CheckCircle2,
  XCircle,
  AlertCircle,
  Search,
  Eye,
  X,
  ChevronLeft,
  ChevronRight,
  Download,
  GitCompare,
  Calendar,
} from 'lucide-react';

import { getHistory } from './api';
import { formatIndianCurrency } from './utils/loanValidation';

const PAGE_SIZE = 10;

function PredictionHistory({ onBack }) {
  const [records, setRecords] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [searchTerm, setSearchTerm] = useState('');
  const [statusFilter, setStatusFilter] = useState('All');
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');
  const [currentPage, setCurrentPage] = useState(1);
  const [selectedRecord, setSelectedRecord] = useState(null);
  const [compareIds, setCompareIds] = useState([]);
  const [downloadingId, setDownloadingId] = useState(null);

  const loadHistory = async () => {
    setLoading(true);
    setError('');

    try {
      const response = await getHistory();

      let historyData = [];

      if (Array.isArray(response)) {
        historyData = response;
      } else if (Array.isArray(response?.history)) {
        historyData = response.history;
      } else if (Array.isArray(response?.records)) {
        historyData = response.records;
      } else if (Array.isArray(response?.predictions)) {
        historyData = response.predictions;
      } else if (Array.isArray(response?.items)) {
        historyData = response.items;
      }

      setRecords(historyData);
      setCurrentPage(1);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          'Unable to load prediction history. Please check your backend connection.'
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let active = true;
    getHistory()
      .then((response) => {
        if (!active) return;
        let historyData = [];
        if (Array.isArray(response)) {
          historyData = response;
        } else if (Array.isArray(response?.history)) {
          historyData = response.history;
        } else if (Array.isArray(response?.records)) {
          historyData = response.records;
        } else if (Array.isArray(response?.predictions)) {
          historyData = response.predictions;
        } else if (Array.isArray(response?.items)) {
          historyData = response.items;
        }
        setRecords(historyData);
        setCurrentPage(1);
        setError('');
      })
      .catch((err) => {
        if (!active) return;
        setError(
          err.response?.data?.detail ||
            'Unable to load prediction history. Please check your backend connection.'
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const formatDate = (dateValue) => {
    if (!dateValue) return 'Date unavailable';

    const date = new Date(dateValue);

    if (Number.isNaN(date.getTime())) {
      return String(dateValue);
    }

    return date.toLocaleString('en-IN', {
      day: '2-digit',
      month: 'short',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    });
  };

  const getPrediction = (record) => {
    return String(
      record.prediction ??
        record.loan_status ??
        record.prediction_result ??
        'Unknown'
    );
  };

  const getStatusClass = (prediction) => {
    const value = prediction.toLowerCase();

    if (value.includes('approv')) return 'approved';
    if (value.includes('reject')) return 'rejected';

    return 'neutral';
  };

  const formatProbability = (record) => {
    const probability =
      record.approval_probability ??
      record.probability ??
      record.approval_percentage;

    if (probability === null || probability === undefined) {
      return '—';
    }

    const value = Number(probability);

    if (!Number.isFinite(value)) return '—';

    return `${value.toFixed(2)}%`;
  };

  const getModel = (record) => {
    return (
      record.model_name ??
      record.model ??
      record.prediction_model ??
      'Random Forest'
    );
  };

  const getModelVersion = (record) => {
    if (record.model_version) return record.model_version;
    const name = String(getModel(record)).toLowerCase();
    return name.includes('catboost') ? 'v1.0.0' : 'v3.0.0';
  };

  const handleToggleCompare = (recordId) => {
    setCompareIds((prev) => {
      if (prev.includes(recordId)) {
        return prev.filter((item) => item !== recordId);
      }
      if (prev.length >= 2) {
        return [prev[1], recordId];
      }
      return [...prev, recordId];
    });
  };

  const handleDownloadHistoryPdf = async (record) => {
    const id = record.history_id ?? record.id;
    setDownloadingId(id);
    try {
      const { downloadLoanReportPdf } = await import('./utils/generateLoanReport');
      const approvalProb = Number(record.approval_probability ?? 0);
      const totalAssets =
        Number(record.residential_assets_value || 0) +
        Number(record.commercial_assets_value || 0) +
        Number(record.bank_asset_value || 0);
      const income = Math.max(1, Number(record.income_annum || 1));
      const loanAmount = Number(record.loan_amount || 0);

      downloadLoanReportPdf({
        result: {
          history_id: id,
          prediction: getPrediction(record),
          approval_probability: approvalProb,
          rejection_probability: Number(record.rejection_probability ?? 100 - approvalProb),
          model: getModel(record),
          model_version: getModelVersion(record),
          confidence_level:
            approvalProb >= 80 || approvalProb <= 20
              ? 'High'
              : approvalProb >= 40 && approvalProb <= 60
              ? 'Low (Manual Review)'
              : 'Moderate',
          affordability_metrics: {
            loan_to_income: Number((loanAmount / income).toFixed(2)),
            total_assets: totalAssets,
            loan_to_assets: totalAssets > 0 ? Number((loanAmount / totalAssets).toFixed(2)) : null,
          },
          explanation: null,
          personalized_analysis: null,
        },
        applicationData: {
          education: record.education || 'Graduate',
          self_employed: record.self_employed || 'No',
          no_of_dependents: Number(record.no_of_dependents ?? 0),
          income_annum: Number(record.income_annum ?? 0),
          loan_amount: loanAmount,
          loan_term: Number(record.loan_term ?? 1),
          cibil_score: Number(record.cibil_score ?? 300),
          residential_assets_value: Number(record.residential_assets_value ?? 0),
          commercial_assets_value: Number(record.commercial_assets_value ?? 0),
          bank_asset_value: Number(record.bank_asset_value ?? 0),
        },
      });
    } finally {
      setDownloadingId(null);
    }
  };

  const filteredRecords = useMemo(() => {
    const term = searchTerm.trim().toLowerCase();

    return records.filter((record, index) => {
      const id = String(record.history_id ?? record.id ?? index + 1);
      const prediction = getPrediction(record);
      const model = getModel(record);
      const modelVer = getModelVersion(record);
      const education = String(record.education || '');
      const cibil = String(record.cibil_score ?? '');

      const matchesStatus =
        statusFilter === 'All' ||
        prediction.toLowerCase() === statusFilter.toLowerCase();

      const matchesSearch =
        !term ||
        id.includes(term) ||
        prediction.toLowerCase().includes(term) ||
        model.toLowerCase().includes(term) ||
        modelVer.toLowerCase().includes(term) ||
        education.toLowerCase().includes(term) ||
        cibil.includes(term);

      let matchesDate = true;
      if (dateFrom || dateTo) {
        const rawDate = record.created_at ?? record.timestamp ?? record.date;
        const parsed = rawDate ? new Date(rawDate) : null;
        if (!parsed || Number.isNaN(parsed.getTime())) {
          matchesDate = false;
        } else {
          const dayStr = parsed.toISOString().slice(0, 10);
          if (dateFrom && dayStr < dateFrom) matchesDate = false;
          if (dateTo && dayStr > dateTo) matchesDate = false;
        }
      }

      return matchesStatus && matchesSearch && matchesDate;
    });
  }, [records, searchTerm, statusFilter, dateFrom, dateTo]);

  const comparedRecords = useMemo(
    () =>
      compareIds
        .map((id) => records.find((r) => (r.history_id ?? r.id) === id))
        .filter(Boolean),
    [compareIds, records]
  );

  const totalPages = Math.max(1, Math.ceil(filteredRecords.length / PAGE_SIZE));
  const safePage = Math.min(currentPage, totalPages);
  const paginatedRecords = filteredRecords.slice(
    (safePage - 1) * PAGE_SIZE,
    safePage * PAGE_SIZE
  );

  const formatCurrency = (val) => {
    const num = Number(val);
    if (!Number.isFinite(num)) return '—';
    return `₹${num.toLocaleString('en-IN')}`;
  };

  return (
    <div className="history-page">
      {/* PAGE HEADER */}

      <section className="history-heading">
        <div>
          <div className="history-eyebrow">
            <History size={15} />
            PREDICTION RECORDS
          </div>

          <h2>Prediction History</h2>

          <p>
            View and review loan applications evaluated by LoanWise AI.
          </p>
        </div>

        <button
          className="history-refresh"
          onClick={loadHistory}
          disabled={loading}
        >
          <RefreshCw size={16} className={loading ? 'spin text-[#F4A261]' : 'text-[#F4A261]'} />
          Refresh History
        </button>
      </section>

      {/* TOTAL RECORDS & FILTER BAR */}

      <div className="flex flex-wrap items-center justify-between gap-4">
        <section className="history-summary">
          <div className="history-summary-icon">
            <History size={22} />
          </div>

          <div>
            <span>Total Predictions</span>

            <strong>{loading ? '...' : records.length}</strong>
          </div>
        </section>

        <div className="flex flex-wrap items-center gap-3 flex-1 justify-end">
          <div className="relative min-w-[220px] max-w-xs w-full">
            <Search
              size={15}
              className="absolute left-3.5 top-1/2 -translate-y-1/2 text-[#777777]"
            />
            <input
              type="text"
              value={searchTerm}
              onChange={(e) => {
                setSearchTerm(e.target.value);
                setCurrentPage(1);
              }}
              placeholder="Search ID, CIBIL, status..."
              className="h-10 w-full rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] pl-9 pr-3 text-xs text-[#333333] outline-none transition focus:border-[#F4A261] focus:ring-2 focus:ring-[#FCE8D5]"
            />
          </div>

          <div className="inline-flex rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] p-1">
            {['All', 'Approved', 'Rejected'].map((status) => (
              <button
                key={status}
                type="button"
                onClick={() => {
                  setStatusFilter(status);
                  setCurrentPage(1);
                }}
                className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  statusFilter === status
                    ? 'bg-[#FCE8D5] text-[#333333]'
                    : 'text-[#777777] hover:bg-[#FFF5EB]'
                }`}
              >
                {status}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2 rounded-xl border border-[#F3E4D5] bg-white px-2.5 py-1.5 text-xs">
            <Calendar size={14} className="text-[#C85A17]" />
            <input
              type="date"
              aria-label="Filter from date"
              value={dateFrom}
              onChange={(e) => {
                setDateFrom(e.target.value);
                setCurrentPage(1);
              }}
              className="text-xs text-[#333333] outline-none"
            />
            <span className="text-[#999999]">to</span>
            <input
              type="date"
              aria-label="Filter to date"
              value={dateTo}
              onChange={(e) => {
                setDateTo(e.target.value);
                setCurrentPage(1);
              }}
              className="text-xs text-[#333333] outline-none"
            />
            {(dateFrom || dateTo) && (
              <button
                type="button"
                onClick={() => {
                  setDateFrom('');
                  setDateTo('');
                }}
                className="text-[11px] font-semibold text-[#C85A17] hover:underline"
              >
                Clear
              </button>
            )}
          </div>
        </div>
      </div>

      {/* SIDE-BY-SIDE APPLICATION COMPARISON */}
      {comparedRecords.length > 0 && (
        <section className="rounded-2xl border border-[#F4A261] bg-[#FFFCF8] p-5 shadow-sm">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <GitCompare size={18} className="text-[#C85A17]" />
              <div>
                <h3 className="text-sm font-bold text-[#333333]">
                  Application Comparison ({comparedRecords.length}/2 Selected)
                </h3>
                <p className="text-xs text-[#777777]">
                  {comparedRecords.length < 2
                    ? 'Select one more row from the table below to compare parameters side by side.'
                    : 'Comparing two historical loan applications without mutating stored records.'}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setCompareIds([])}
              className="rounded-lg border border-[#F3E4D5] bg-white px-3 py-1 text-xs font-semibold text-[#333333] hover:bg-[#FFF5EB]"
            >
              Clear Comparison
            </button>
          </div>

          {comparedRecords.length === 2 && (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#F3E4D5] text-[#777777]">
                    <th className="py-2 pr-3 font-semibold">Parameter</th>
                    {comparedRecords.map((rec) => (
                      <th key={rec.id} className="py-2 pr-3 font-bold text-[#333333]">
                        Record #{rec.id} ({getPrediction(rec)})
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {[
                    ['Approval Probability', (r) => formatProbability(r)],
                    ['Model & Version', (r) => `${getModel(r)} (${getModelVersion(r)})`],
                    ['CIBIL Score', (r) => r.cibil_score ?? '—'],
                    ['Annual Income', (r) => formatIndianCurrency(r.income_annum ?? 0)],
                    ['Requested Loan Amount', (r) => formatIndianCurrency(r.loan_amount ?? 0)],
                    ['Loan Term', (r) => `${r.loan_term ?? '—'} years`],
                    [
                      'Loan-to-Income Ratio',
                      (r) =>
                        r.income_annum > 0
                          ? `${(Number(r.loan_amount) / Number(r.income_annum)).toFixed(2)}x`
                          : '—',
                    ],
                    [
                      'Total Eligible Assets',
                      (r) =>
                        formatIndianCurrency(
                          Number(r.residential_assets_value || 0) +
                            Number(r.commercial_assets_value || 0) +
                            Number(r.bank_asset_value || 0)
                        ),
                    ],
                    ['Education / Self-Employed', (r) => `${r.education} / ${r.self_employed}`],
                  ].map(([label, getter]) => (
                    <tr key={label} className="border-b border-[#F3E4D5]/60">
                      <td className="py-2 pr-3 font-medium text-[#555555]">{label}</td>
                      {comparedRecords.map((rec) => (
                        <td key={`${label}-${rec.id}`} className="py-2 pr-3 font-semibold text-[#333333]">
                          {getter(rec)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* HISTORY TABLE */}

      <section className="history-table-card">
        <div className="history-card-heading">
          <div>
            <h3>All Prediction Records</h3>

            <p>Previously evaluated loan applications</p>
          </div>

          <span className="history-record-count">
            {filteredRecords.length} Records
          </span>
        </div>

        {loading ? (
          <div className="history-message">
            <RefreshCw size={24} className="spin text-[#F4A261]" />
            <p>Loading prediction history...</p>
          </div>
        ) : error ? (
          <div className="history-message history-error">
            <AlertCircle size={25} className="text-[#F4A261]" />
            <p>{error}</p>

            <button className="history-refresh" onClick={loadHistory}>
              <RefreshCw size={15} className="text-[#F4A261]" />
              Try Again
            </button>
          </div>
        ) : filteredRecords.length === 0 ? (
          <div className="history-message">
            <History size={30} className="text-[#F4A261]" />
            <p>No prediction records found.</p>
            <p>
              {records.length === 0
                ? 'Submit a new loan application to see its prediction here.'
                : 'Try clearing your search or status filter.'}
            </p>
          </div>
        ) : (
          <>
            <div className="history-table-wrapper">
              <table className="history-table">
                <thead>
                  <tr>
                    <th>Compare</th>
                    <th>History ID</th>
                    <th>Prediction</th>
                    <th>Approval Probability</th>
                    <th>Model &amp; Version</th>
                    <th>Date</th>
                    <th>Actions</th>
                  </tr>
                </thead>

                <tbody>
                  {paginatedRecords.map((record, index) => {
                    const id = record.history_id ?? record.id ?? index + 1;
                    const prediction = getPrediction(record);
                    const statusClass = getStatusClass(prediction);
                    const isCompared = compareIds.includes(id);

                    const date =
                      record.created_at ??
                      record.timestamp ??
                      record.date ??
                      record.prediction_date;

                    return (
                      <tr key={id}>
                        <td>
                          <input
                            type="checkbox"
                            checked={isCompared}
                            onChange={() => handleToggleCompare(id)}
                            aria-label={`Select record ${id} for comparison`}
                            className="h-4 w-4 accent-[#D96B27]"
                          />
                        </td>

                        <td className="history-id">#{id}</td>

                        <td>
                          <span className={`prediction-badge ${statusClass}`}>
                            {statusClass === 'approved' && (
                              <CheckCircle2
                                size={13}
                                className="text-[#F4A261]"
                                style={{ marginRight: 5 }}
                              />
                            )}

                            {statusClass === 'rejected' && (
                              <XCircle
                                size={13}
                                className="text-[#777777]"
                                style={{ marginRight: 5 }}
                              />
                            )}

                            {prediction}
                          </span>
                        </td>

                        <td className="probability-value">
                          {formatProbability(record)}
                        </td>

                        <td>
                          <span className="model-badge">
                            {getModel(record)} ({getModelVersion(record)})
                          </span>
                        </td>

                        <td className="history-date">{formatDate(date)}</td>

                        <td>
                          <button
                            type="button"
                            onClick={() => setSelectedRecord(record)}
                            className="inline-flex items-center gap-1.5 rounded-lg border border-[#F3E4D5] bg-[#FFFFFF] px-2.5 py-1.5 text-xs font-semibold text-[#333333] transition hover:border-[#F4A261] hover:bg-[#FFF5EB]"
                          >
                            <Eye size={13} className="text-[#F4A261]" />
                            View
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {totalPages > 1 && (
              <div className="flex items-center justify-between border-t border-[#F3E4D5] px-5 py-3.5 text-xs text-[#777777]">
                <span>
                  Page {safePage} of {totalPages}
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={safePage <= 1}
                    onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#F3E4D5] bg-[#FFFFFF] px-2.5 py-1.5 font-semibold text-[#333333] hover:bg-[#FFF5EB] disabled:opacity-50"
                  >
                    <ChevronLeft size={14} />
                    Prev
                  </button>
                  <button
                    type="button"
                    disabled={safePage >= totalPages}
                    onClick={() =>
                      setCurrentPage((p) => Math.min(totalPages, p + 1))
                    }
                    className="inline-flex items-center gap-1 rounded-lg border border-[#F3E4D5] bg-[#FFFFFF] px-2.5 py-1.5 font-semibold text-[#333333] hover:bg-[#FFF5EB] disabled:opacity-50"
                  >
                    Next
                    <ChevronRight size={14} />
                  </button>
                </div>
              </div>
            )}
          </>
        )}
      </section>

      {/* APPLICATION DETAILS MODAL */}

      {selectedRecord && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#333333]/30 p-4"
          onClick={() => setSelectedRecord(null)}
        >
          <div
            className="w-full max-w-2xl rounded-2xl border border-[#F3E4D5] bg-[#FFFFFF] p-6 shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-[#F3E4D5] pb-4">
              <div>
                <p className="text-[11px] font-bold uppercase tracking-wider text-[#F4A261]">
                  Application Details
                </p>
                <h3 className="text-lg font-bold text-[#333333]">
                  Record #{selectedRecord.id} — {getPrediction(selectedRecord)}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setSelectedRecord(null)}
                className="rounded-lg border border-[#F3E4D5] p-1.5 text-[#777777] hover:bg-[#FFF5EB]"
                aria-label="Close details"
              >
                <X size={18} />
              </button>
            </div>

            <div className="mt-4 grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
              {[
                ['Approval Prob.', formatProbability(selectedRecord)],
                ['Rejection Prob.', `${Number(selectedRecord.rejection_probability || 0).toFixed(2)}%`],
                ['Model', `${getModel(selectedRecord)} (${getModelVersion(selectedRecord)})`],
                ['Education', selectedRecord.education ?? '—'],
                ['Self Employed', selectedRecord.self_employed ?? '—'],
                ['Dependents', selectedRecord.no_of_dependents ?? '—'],
                ['CIBIL Score', selectedRecord.cibil_score ?? '—'],
                ['Loan Term', `${selectedRecord.loan_term ?? '—'} yrs`],
                ['Annual Income', formatCurrency(selectedRecord.income_annum)],
                ['Loan Amount', formatCurrency(selectedRecord.loan_amount)],
                ['Residential Assets', formatCurrency(selectedRecord.residential_assets_value)],
                ['Bank Assets', formatCurrency(selectedRecord.bank_asset_value)],
              ].map(([label, val]) => (
                <div
                  key={label}
                  className="rounded-xl border border-[#F3E4D5] bg-[#FFF5EB] p-3"
                >
                  <span className="block text-[#777777]">{label}</span>
                  <strong className="mt-1 block text-sm text-[#333333]">
                    {val}
                  </strong>
                </div>
              ))}
            </div>

            <div className="mt-5 flex flex-wrap items-center justify-end gap-2.5">
              <button
                type="button"
                disabled={downloadingId === (selectedRecord.history_id ?? selectedRecord.id)}
                onClick={() => handleDownloadHistoryPdf(selectedRecord)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[#F3E4D5] bg-[#FFF5EB] px-4 py-2 text-xs font-bold text-[#333333] hover:border-[#D96B27]"
              >
                <Download size={14} className="text-[#C85A17]" />
                {downloadingId === (selectedRecord.history_id ?? selectedRecord.id)
                  ? 'Generating PDF...'
                  : 'Download PDF Report'}
              </button>
              <button
                type="button"
                onClick={() => setSelectedRecord(null)}
                className="rounded-xl bg-[#D96B27] px-4 py-2 text-xs font-bold text-white hover:bg-[#C0581A]"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}

      {/* BACK BUTTON */}

      <button className="history-back-button" onClick={onBack}>
        <ArrowLeft size={16} className="text-[#F4A261]" />
        Back to Dashboard
      </button>
    </div>
  );
}

export default PredictionHistory;
