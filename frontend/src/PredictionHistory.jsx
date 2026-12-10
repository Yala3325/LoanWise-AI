
import { useEffect, useState } from 'react';

import {
  RefreshCw,
  ArrowLeft,
  History,
  CheckCircle2,
  XCircle,
  AlertCircle,
} from 'lucide-react';

import { getHistory } from './api';

function PredictionHistory({ onBack }) {
  const [records, setRecords] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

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
    loadHistory();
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
      'CatBoost'
    );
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
            View and review all loan applications evaluated by LoanWise AI.
          </p>
        </div>

        <button
          className="history-refresh"
          onClick={loadHistory}
          disabled={loading}
        >
          <RefreshCw
            size={16}
            className={loading ? 'spin' : ''}
          />
          Refresh History
        </button>

      </section>

      {/* TOTAL RECORDS */}

      <section className="history-summary">

        <div className="history-summary-icon">
          <History size={22} />
        </div>

        <div>
          <span>Total Predictions</span>

          <strong>
            {loading ? '...' : records.length}
          </strong>
        </div>

      </section>

      {/* HISTORY TABLE */}

      <section className="history-table-card">

        <div className="history-card-heading">

          <div>
            <h3>All Prediction Records</h3>

            <p>
              Previously evaluated loan applications
            </p>
          </div>

          <span className="history-record-count">
            {records.length} Records
          </span>

        </div>

        {loading ? (

          <div className="history-message">
            <RefreshCw size={24} className="spin" />
            <p>Loading prediction history...</p>
          </div>

        ) : error ? (

          <div className="history-message history-error">
            <AlertCircle size={25} />
            <p>{error}</p>

            <button
              className="history-refresh"
              onClick={loadHistory}
            >
              <RefreshCw size={15} />
              Try Again
            </button>
          </div>

        ) : records.length === 0 ? (

          <div className="history-message">
            <History size={30} />
            <p>No prediction records found.</p>
            <p>
              Submit a new loan application to see its prediction here.
            </p>
          </div>

        ) : (

          <div className="history-table-wrapper">

            <table className="history-table">

              <thead>
                <tr>
                  <th>History ID</th>
                  <th>Prediction</th>
                  <th>Approval Probability</th>
                  <th>Model</th>
                  <th>Date</th>
                </tr>
              </thead>

              <tbody>

                {records.map((record, index) => {
                  const id =
                    record.history_id ??
                    record.id ??
                    index + 1;

                  const prediction = getPrediction(record);
                  const statusClass = getStatusClass(prediction);

                  const date =
                    record.created_at ??
                    record.timestamp ??
                    record.date ??
                    record.prediction_date;

                  return (
                    <tr key={id}>

                      <td className="history-id">
                        #{id}
                      </td>

                      <td>
                        <span
                          className={`prediction-badge ${statusClass}`}
                        >
                          {statusClass === 'approved' && (
                            <CheckCircle2
                              size={13}
                              style={{ marginRight: 5 }}
                            />
                          )}

                          {statusClass === 'rejected' && (
                            <XCircle
                              size={13}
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
                          {getModel(record)}
                        </span>
                      </td>

                      <td className="history-date">
                        {formatDate(date)}
                      </td>

                    </tr>
                  );
                })}

              </tbody>

            </table>

          </div>

        )}

      </section>

      {/* BACK BUTTON */}

      <button
        className="history-back-button"
        onClick={onBack}
      >
        <ArrowLeft size={16} />
        Back to Dashboard
      </button>

    </div>
  );
}

export default PredictionHistory;
