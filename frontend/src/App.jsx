
import { useEffect, useState } from 'react';

import {
  LayoutDashboard,
  FileText,
  History,
  ShieldCheck,
  Settings,
  Bell,
  Menu,
  X,
  ArrowUpRight,
  CheckCircle2,
  XCircle,
  Activity,
  BrainCircuit,
  Users,
  RefreshCw,
  Server,
  Database,
  SlidersHorizontal,
  Info,
  Cpu,
} from 'lucide-react';

import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';

import { getAnalytics, checkBackend } from './api';
import NewApplication from './NewApplication';
import PredictionHistory from './PredictionHistory';
import FairnessAnalysis from './FairnessAnalysis';

const navigation = [
  { name: 'Dashboard', icon: LayoutDashboard },
  { name: 'New Application', icon: FileText },
  { name: 'Prediction History', icon: History },
  { name: 'Fairness Analysis', icon: ShieldCheck },
];

function App() {
  const [activePage, setActivePage] = useState('Dashboard');
  const [analytics, setAnalytics] = useState(null);
  const [backendStatus, setBackendStatus] = useState('Checking');
  const [loading, setLoading] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [error, setError] = useState('');

  const loadDashboard = async () => {
    setLoading(true);
    setError('');

    try {
      const [analyticsData, healthData] = await Promise.all([
        getAnalytics(),
        checkBackend(),
      ]);

      setAnalytics(analyticsData);
      setBackendStatus(healthData.status || 'Connected');
    } catch (err) {
      setBackendStatus('Disconnected');
      setError(
        err.response?.data?.detail ||
        'Unable to connect to the backend. Please check whether FastAPI is running.'
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDashboard();
  }, []);

  const stats = analytics?.dataset_statistics;
  const live = analytics?.live_prediction_statistics;

  const chartData = [
    {
      name: 'Dataset',
      approved: stats?.approved_records || 0,
      rejected: stats?.rejected_records || 0,
    },
  ];

  const handleNavigation = (name) => {
    setActivePage(name);
    setSidebarOpen(false);

    if (name === 'Dashboard' || name === 'Settings') {
      loadDashboard();
    }
  };

  return (
    <div className="app-shell">

      {sidebarOpen && (
        <div
          className="sidebar-overlay"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>

        <div className="brand">
          <div className="brand-icon">
            <BrainCircuit size={25} />
          </div>

          <div>
            <h2>LoanWise<span>AI</span></h2>
            <p>INTELLIGENT DECISION SYSTEM</p>
          </div>

          <button
            className="mobile-close"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close navigation"
          >
            <X size={20} />
          </button>
        </div>

        <div className="nav-section">
          <p className="nav-label">WORKSPACE</p>

          {navigation.map((item) => {
            const Icon = item.icon;

            return (
              <button
                key={item.name}
                className={`nav-item ${
                  activePage === item.name ? 'active' : ''
                }`}
                onClick={() => handleNavigation(item.name)}
              >
                <Icon size={19} />
                <span>{item.name}</span>

                {activePage === item.name && (
                  <span className="active-dot" />
                )}
              </button>
            );
          })}
        </div>

        <div className="sidebar-bottom">

          <div className="model-card">
            <div className="model-card-icon">
              <BrainCircuit size={19} />
            </div>

            <div>
              <strong>AI Model Active</strong>
              <p>CatBoost Classifier</p>
            </div>

            <span className="status-dot" />
          </div>

          <button
            className={`nav-item ${
              activePage === 'Settings' ? 'active' : ''
            }`}
            onClick={() => handleNavigation('Settings')}
          >
            <Settings size={19} />
            <span>Settings</span>

            {activePage === 'Settings' && (
              <span className="active-dot" />
            )}
          </button>

          <div className="profile">
            <div className="avatar">LW</div>

            <div>
              <strong>Loan Administrator</strong>
              <p>Administrator</p>
            </div>
          </div>

        </div>
      </aside>

      <main className="main-content">

        <header className="topbar">

          <div className="topbar-left">

            <button
              className="menu-button"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={22} />
            </button>

            <div>
              <p className="breadcrumb">
                Workspace / {activePage}
              </p>
              <h1>{activePage}</h1>
            </div>

          </div>

          <div className="topbar-actions">

            <div
              className={`connection-status ${
                backendStatus === 'Disconnected' ? 'offline' : ''
              }`}
            >
              <span className="status-dot" />

              {backendStatus === 'Checking'
                ? 'Connecting'
                : backendStatus}
            </div>

            <button
              className="icon-button"
              aria-label="Notifications"
            >
              <Bell size={19} />
            </button>

            <div className="top-avatar">LW</div>

          </div>
        </header>

        <div className="page-content">

          {activePage === 'Dashboard' ? (

            <>

              <section className="welcome-section">

                <div>
                  <p className="eyebrow">OVERVIEW</p>
                  <h2>Welcome to LoanWise AI</h2>
                  <p>
                    Intelligent, explainable loan approval decision support.
                  </p>
                </div>

                <button
                  className="refresh-button"
                  onClick={loadDashboard}
                  disabled={loading}
                >
                  <RefreshCw
                    size={16}
                    className={loading ? 'spin' : ''}
                  />
                  Refresh Data
                </button>

              </section>

              {error && (
                <div className="error-banner">
                  <XCircle size={19} />
                  <span>{error}</span>
                </div>
              )}

              <section className="stats-grid">

                <StatCard
                  title="Total Dataset Records"
                  value={stats?.total_records}
                  subtitle="Available training and testing records"
                  icon={Users}
                  color="blue"
                  loading={loading}
                />

                <StatCard
                  title="Approved in Dataset"
                  value={stats?.approved_records}
                  subtitle="Historical approved records"
                  icon={CheckCircle2}
                  color="green"
                  loading={loading}
                />

                <StatCard
                  title="Rejected in Dataset"
                  value={stats?.rejected_records}
                  subtitle="Historical rejected records"
                  icon={XCircle}
                  color="red"
                  loading={loading}
                />

                <StatCard
                  title="Live Predictions"
                  value={live?.total_predictions}
                  subtitle="Applications evaluated by the system"
                  icon={Activity}
                  color="purple"
                  loading={loading}
                />

              </section>

              <section className="dashboard-grid">

                <div className="panel chart-panel">

                  <div className="panel-heading">

                    <div>
                      <h3>Dataset Approval Overview</h3>
                      <p>
                        Approved and rejected records in the dataset
                      </p>
                    </div>

                    <span className="panel-icon">
                      <Activity size={18} />
                    </span>

                  </div>

                  <div className="chart-container">

                    {loading ? (

                      <div className="empty-state">
                        Loading chart...
                      </div>

                    ) : (

                      <ResponsiveContainer width="100%" height="100%">

                        <AreaChart data={chartData}>

                          <defs>

                            <linearGradient
                              id="approvedGradient"
                              x1="0"
                              y1="0"
                              x2="0"
                              y2="1"
                            >
                              <stop
                                offset="0%"
                                stopColor="#2563eb"
                                stopOpacity={0.25}
                              />
                              <stop
                                offset="95%"
                                stopColor="#2563eb"
                                stopOpacity={0}
                              />
                            </linearGradient>

                            <linearGradient
                              id="rejectedGradient"
                              x1="0"
                              y1="0"
                              x2="0"
                              y2="1"
                            >
                              <stop
                                offset="0%"
                                stopColor="#f97316"
                                stopOpacity={0.2}
                              />
                              <stop
                                offset="95%"
                                stopColor="#f97316"
                                stopOpacity={0}
                              />
                            </linearGradient>

                          </defs>

                          <CartesianGrid
                            strokeDasharray="3 3"
                            stroke="#e9edf5"
                          />

                          <XAxis
                            dataKey="name"
                            stroke="#94a3b8"
                          />

                          <YAxis stroke="#94a3b8" />

                          <Tooltip />

                          <Area
                            type="monotone"
                            dataKey="approved"
                            name="Approved"
                            stroke="#2563eb"
                            fill="url(#approvedGradient)"
                            strokeWidth={3}
                          />

                          <Area
                            type="monotone"
                            dataKey="rejected"
                            name="Rejected"
                            stroke="#f97316"
                            fill="url(#rejectedGradient)"
                            strokeWidth={3}
                          />

                        </AreaChart>

                      </ResponsiveContainer>

                    )}

                  </div>

                  <div className="chart-legend">
                    <span>
                      <i className="legend-blue" /> Approved
                    </span>
                    <span>
                      <i className="legend-orange" /> Rejected
                    </span>
                  </div>

                </div>

                <div className="panel model-panel">

                  <div className="panel-heading">

                    <div>
                      <h3>AI Model Information</h3>
                      <p>Current prediction engine</p>
                    </div>

                    <BrainCircuit size={21} color="#2563eb" />

                  </div>

                  <div className="model-visual">

                    <div className="model-large-icon">
                      <BrainCircuit size={35} />
                    </div>

                    <h2>CatBoost</h2>
                    <p>Machine Learning Classifier</p>

                    <span className="model-active-label">
                      <span className="status-dot" />
                      ACTIVE MODEL
                    </span>

                  </div>

                  <div className="model-details">

                    <div>
                      <span>Training records</span>
                      <strong>
                        {stats?.training_records ?? '—'}
                      </strong>
                    </div>

                    <div>
                      <span>Testing records</span>
                      <strong>
                        {stats?.testing_records ?? '—'}
                      </strong>
                    </div>

                    <div>
                      <span>Explainability</span>
                      <strong>SHAP + LIME</strong>
                    </div>

                    <div>
                      <span>Fairness</span>
                      <strong>Fairlearn</strong>
                    </div>

                  </div>

                </div>

              </section>

              <section className="bottom-grid">

                <div className="panel quick-panel">

                  <div className="panel-heading">
                    <div>
                      <h3>Quick Actions</h3>
                      <p>Access important features</p>
                    </div>
                  </div>

                  <div className="quick-actions">

                    <button
                      onClick={() => handleNavigation('New Application')}
                    >
                      <div className="quick-icon blue-bg">
                        <FileText size={20} />
                      </div>

                      <span>
                        <strong>New Application</strong>
                        <small>Evaluate a loan application</small>
                      </span>

                      <ArrowUpRight size={18} />
                    </button>

                    <button
                      onClick={() => handleNavigation('Prediction History')}
                    >
                      <div className="quick-icon purple-bg">
                        <History size={20} />
                      </div>

                      <span>
                        <strong>Prediction History</strong>
                        <small>Review previous predictions</small>
                      </span>

                      <ArrowUpRight size={18} />
                    </button>

                    <button
                      onClick={() => handleNavigation('Fairness Analysis')}
                    >
                      <div className="quick-icon green-bg">
                        <ShieldCheck size={20} />
                      </div>

                      <span>
                        <strong>Fairness Analysis</strong>
                        <small>Review model fairness metrics</small>
                      </span>

                      <ArrowUpRight size={18} />
                    </button>

                  </div>

                </div>

                <div className="panel live-panel">

                  <div className="panel-heading">

                    <div>
                      <h3>Live Prediction Summary</h3>
                      <p>Results from stored applications</p>
                    </div>

                    <Activity size={20} color="#2563eb" />

                  </div>

                  <div className="live-summary">

                    <div>
                      <span className="summary-label">Approved</span>
                      <strong className="green-text">
                        {live?.approved_predictions ?? '—'}
                      </strong>
                    </div>

                    <div>
                      <span className="summary-label">Rejected</span>
                      <strong className="red-text">
                        {live?.rejected_predictions ?? '—'}
                      </strong>
                    </div>

                  </div>

                  <div className="rate-row">
                    <span>Approval rate</span>
                    <strong>
                      {live ? `${live.approval_rate}%` : '—'}
                    </strong>
                  </div>

                  <div className="rate-track">
                    <div
                      className="rate-fill"
                      style={{
                        width: `${Math.min(
                          live?.approval_rate || 0,
                          100
                        )}%`,
                      }}
                    />
                  </div>

                  <p className="small-note">
                    Live rates describe saved application predictions,
                    not model accuracy.
                  </p>

                </div>

              </section>

            </>

          ) : activePage === 'New Application' ? (

            <NewApplication />

          ) : activePage === 'Prediction History' ? (

            <PredictionHistory
              onBack={() => handleNavigation('Dashboard')}
            />

          ) : activePage === 'Fairness Analysis' ? (

            <FairnessAnalysis />

          ) : activePage === 'Settings' ? (

            <SettingsPage
              backendStatus={backendStatus}
              stats={stats}
              live={live}
              loading={loading}
              error={error}
              onRefresh={loadDashboard}
            />

          ) : (

            <div className="panel placeholder-panel">

              <div className="placeholder-icon">
                <Info size={30} />
              </div>

              <h2>{activePage}</h2>

              <p>
                This section will be connected in the next development step.
              </p>

              <button
                className="primary-button"
                onClick={() => handleNavigation('Dashboard')}
              >
                Back to Dashboard
              </button>

            </div>

          )}

          <footer className="footer">
            <span>LoanWise AI © 2026</span>
            <span>
              Explainable AI Loan Decision Support System
            </span>
          </footer>

        </div>

      </main>

    </div>
  );
}

function SettingsPage({
  backendStatus,
  stats,
  live,
  loading,
  error,
  onRefresh,
}) {
  const connected =
    backendStatus !== 'Disconnected' &&
    backendStatus !== 'Checking';

  const settingGroups = [
    {
      title: 'AI Model Configuration',
      description: 'Machine learning prediction engine',
      icon: BrainCircuit,
      items: [
        ['Active model', 'CatBoost Classifier'],
        ['Model type', 'Machine Learning Classifier'],
        ['Training records', stats?.training_records ?? '—'],
        ['Testing records', stats?.testing_records ?? '—'],
      ],
    },
    {
      title: 'Explainable AI',
      description: 'Model interpretation components',
      icon: SlidersHorizontal,
      items: [
        ['SHAP', 'Integrated'],
        ['LIME', 'Integrated'],
        ['Explanation type', 'Global and local explanations'],
      ],
    },
    {
      title: 'Fairness Analysis',
      description: 'Model fairness evaluation',
      icon: ShieldCheck,
      items: [
        ['Framework', 'Fairlearn'],
        ['Sensitive attributes', 'Education and Self-employment'],
        ['Analysis', 'Group-wise fairness metrics'],
      ],
    },
    {
      title: 'Dataset Information',
      description: 'Loan approval dataset overview',
      icon: Database,
      items: [
        ['Total records', stats?.total_records ?? '—'],
        ['Approved records', stats?.approved_records ?? '—'],
        ['Rejected records', stats?.rejected_records ?? '—'],
        ['Live predictions', live?.total_predictions ?? '—'],
      ],
    },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>

      <section className="welcome-section">
        <div>
          <p className="eyebrow">CONFIGURATION</p>
          <h2>System Settings</h2>
          <p>
            View LoanWise AI model, system and project information.
          </p>
        </div>

        <button
          className="refresh-button"
          onClick={onRefresh}
          disabled={loading}
        >
          <RefreshCw
            size={16}
            className={loading ? 'spin' : ''}
          />
          Refresh Status
        </button>
      </section>

      {error && (
        <div className="error-banner">
          <XCircle size={19} />
          <span>{error}</span>
        </div>
      )}

      <section className="stats-grid">

        <div className="panel stat-card">
          <div className="stat-top">
            <span>Backend API</span>
            <div className="stat-icon blue">
              <Server size={20} />
            </div>
          </div>

          <strong className="stat-value" style={{ fontSize: 22 }}>
            {backendStatus === 'Checking'
              ? 'Checking'
              : connected
                ? 'Connected'
                : 'Offline'}
          </strong>

          <p>FastAPI service connection</p>
        </div>

        <div className="panel stat-card">
          <div className="stat-top">
            <span>Active Model</span>
            <div className="stat-icon purple">
              <BrainCircuit size={20} />
            </div>
          </div>

          <strong className="stat-value" style={{ fontSize: 22 }}>
            CatBoost
          </strong>

          <p>Current prediction classifier</p>
        </div>

        <div className="panel stat-card">
          <div className="stat-top">
            <span>Explainability</span>
            <div className="stat-icon green">
              <Activity size={20} />
            </div>
          </div>

          <strong className="stat-value" style={{ fontSize: 22 }}>
            SHAP + LIME
          </strong>

          <p>Model explanation methods</p>
        </div>

        <div className="panel stat-card">
          <div className="stat-top">
            <span>Live Predictions</span>
            <div className="stat-icon blue">
              <Cpu size={20} />
            </div>
          </div>

          <strong className="stat-value">
            {loading ? '...' : Number(
              live?.total_predictions ?? 0
            ).toLocaleString('en-IN')}
          </strong>

          <p>Saved application evaluations</p>
        </div>

      </section>

      <section
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 320px), 1fr))',
          gap: 20,
        }}
      >

        {settingGroups.map((group) => {
          const Icon = group.icon;

          return (
            <div className="panel" key={group.title} style={{ padding: 22 }}>

              <div
                className="panel-heading"
                style={{ marginBottom: 20 }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                  <div className="quick-icon blue-bg">
                    <Icon size={21} />
                  </div>

                  <div>
                    <h3>{group.title}</h3>
                    <p>{group.description}</p>
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 0 }}>
                {group.items.map(([label, value]) => (
                  <div
                    key={label}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      gap: 12,
                      padding: '13px 0',
                      borderBottom: '1px solid #edf0f5',
                    }}
                  >
                    <span style={{ color: '#64748b', fontSize: 13 }}>
                      {label}
                    </span>

                    <strong
                      style={{
                        color: '#172033',
                        fontSize: 13,
                        textAlign: 'right',
                      }}
                    >
                      {value}
                    </strong>
                  </div>
                ))}
              </div>

            </div>
          );
        })}

      </section>

      <section className="panel" style={{ padding: 22 }}>

        <div className="panel-heading">
          <div>
            <h3>System Information</h3>
            <p>Application architecture and technology stack</p>
          </div>

          <Info size={21} color="#2563eb" />
        </div>

        <div className="model-details">
          <div>
            <span>Frontend</span>
            <strong>React + Vite</strong>
          </div>

          <div>
            <span>Backend</span>
            <strong>FastAPI + Python</strong>
          </div>

          <div>
            <span>Database</span>
            <strong>SQLite</strong>
          </div>

          <div>
            <span>Machine Learning</span>
            <strong>CatBoost</strong>
          </div>

          <div>
            <span>Explainability</span>
            <strong>SHAP + LIME</strong>
          </div>

          <div>
            <span>Fairness</span>
            <strong>Fairlearn</strong>
          </div>
        </div>

      </section>

      <section className="panel" style={{ padding: 22 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <div className="quick-icon purple-bg">
            <Info size={22} />
          </div>

          <div>
            <h3>About LoanWise AI</h3>
            <p style={{ color: '#64748b', marginTop: 5 }}>
              An Enhanced Explainable AI Framework for Intelligent Loan
              Approval Decision Support.
            </p>
          </div>
        </div>

        <p className="small-note" style={{ marginTop: 18 }}>
          LoanWise AI is an academic decision-support project.
          Its predictions and explanations are intended to assist
          understanding of model behavior. They do not guarantee actual
          bank approval or replace lender verification and decisions.
        </p>
      </section>

    </div>
  );
}

function StatCard({
  title,
  value,
  subtitle,
  icon: Icon,
  color,
  loading,
}) {
  return (
    <div className="panel stat-card">

      <div className="stat-top">
        <span>{title}</span>
        <div className={`stat-icon ${color}`}>
          <Icon size={20} />
        </div>
      </div>

      <strong className="stat-value">
        {loading
          ? '...'
          : Number(value ?? 0).toLocaleString('en-IN')}
      </strong>

      <p>{subtitle}</p>

    </div>
  );
}

export default App;
