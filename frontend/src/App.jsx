import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import {
  BrowserRouter,
  Navigate,
  Route,
  Routes,
  useLocation,
  useNavigate,
} from 'react-router-dom';

import {
  LayoutDashboard,
  FileText,
  History,
  ShieldCheck,
  Settings,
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
  LogOut,
  UserCog,
  BarChart3,
} from 'lucide-react';

import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';

import { getAnalytics, checkBackend } from './api';
import { AuthProvider } from './context/AuthContext';
import { useAuth } from './context/useAuth';

const COPYRIGHT_YEAR = new Date().getFullYear();
import { ProtectedRoute } from './components/ProtectedRoute';
import NewApplication from './NewApplication';
import PredictionHistory from './PredictionHistory';
import LoginPage from './pages/LoginPage';
import RegisterPage from './pages/RegisterPage';
import ForgotPasswordPage from './pages/ForgotPasswordPage';
import ResetPasswordPage from './pages/ResetPasswordPage';
import AdminUsersPage from './pages/AdminUsersPage';

const FairnessAnalysis = lazy(() => import('./FairnessAnalysis'));
const AdminDashboardPage = lazy(() => import('./pages/AdminDashboardPage'));
const GuestDemoPage = lazy(() => import('./pages/GuestDemoPage'));

function PageFallback() {
  return (
    <div className="flex min-h-[260px] items-center justify-center rounded-2xl border border-[#F3E4D5] bg-[#FFFCF8] p-8 text-sm text-[#777777]">
      <RefreshCw className="mr-2.5 h-4 w-4 animate-spin text-[#D96B27]" />
      Loading module...
    </div>
  );
}

function PublicOnlyRoute({ children }) {
  const { isAuthenticated, loading } = useAuth();
  if (loading) {
    return null;
  }
  if (isAuthenticated) {
    return <Navigate to="/" replace />;
  }
  return children;
}

function getInitials(fullName = '') {
  const parts = fullName.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return 'LW';
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

function WorkspaceShell() {
  const { user, isAdmin, logout } = useAuth();
  const location = useLocation();
  const navigate = useNavigate();

  const [analytics, setAnalytics] = useState(null);
  const [healthInfo, setHealthInfo] = useState(null);
  const [backendStatus, setBackendStatus] = useState('Checking');
  const [loading, setLoading] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [error, setError] = useState('');
  const [loggingOut, setLoggingOut] = useState(false);

  const navigation = [
    { name: 'Dashboard', path: '/', icon: LayoutDashboard },
    { name: 'New Application', path: '/apply', icon: FileText },
    { name: 'Prediction History', path: '/history', icon: History },
    { name: 'Fairness Analysis', path: '/fairness', icon: ShieldCheck },
    ...(isAdmin
      ? [
          { name: 'Model Performance', path: '/admin-analytics', icon: BarChart3 },
          { name: 'User Management', path: '/admin', icon: UserCog },
        ]
      : []),
  ];

  const getActivePageName = () => {
    if (location.pathname === '/apply') return 'New Application';
    if (location.pathname === '/history') return 'Prediction History';
    if (location.pathname === '/fairness') return 'Fairness Analysis';
    if (location.pathname === '/settings') return 'Settings';
    if (location.pathname === '/admin-analytics') return 'Model Performance';
    if (location.pathname === '/admin') return 'User Management';
    return 'Dashboard';
  };

  const activePage = getActivePageName();

  const loadDashboard = useCallback(async () => {
    setLoading(true);
    setError('');

    try {
      const [analyticsData, healthData] = await Promise.all([
        getAnalytics(),
        checkBackend(),
      ]);

      setAnalytics(analyticsData);
      setHealthInfo(healthData);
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
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([getAnalytics(), checkBackend()])
      .then(([analyticsData, healthData]) => {
        if (!active) return;
        setAnalytics(analyticsData);
        setHealthInfo(healthData);
        setBackendStatus(healthData.status || 'Connected');
        setError('');
      })
      .catch((err) => {
        if (!active) return;
        setBackendStatus('Disconnected');
        setError(
          err.response?.data?.detail ||
            'Unable to connect to the backend. Please check whether FastAPI is running.'
        );
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const handleNavigation = (path) => {
    navigate(path);
    setSidebarOpen(false);
    if (path === '/' || path === '/settings') {
      loadDashboard();
    }
  };

  const handleLogout = async () => {
    setLoggingOut(true);
    try {
      await logout();
      navigate('/login', { replace: true });
    } finally {
      setLoggingOut(false);
    }
  };

  const stats = analytics?.dataset_statistics;
  const live = analytics?.live_prediction_statistics;
  const recentPredictions = analytics?.recent_predictions || [];

  const chartData = [
    {
      name: 'Training Dataset',
      approved: stats?.approved_records || 0,
      rejected: stats?.rejected_records || 0,
    },
    {
      name: 'Live Applications',
      approved: live?.approved_predictions || 0,
      rejected: live?.rejected_predictions || 0,
    },
  ];

  const initials = getInitials(user?.full_name);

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
            <BrainCircuit size={23} />
          </div>

          <div>
            <h2>
              LoanWise<span>AI</span>
            </h2>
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
            const isActive = activePage === item.name;

            return (
              <button
                key={item.name}
                className={`nav-item ${isActive ? 'active' : ''}`}
                onClick={() => handleNavigation(item.path)}
              >
                <Icon size={18} />
                <span>{item.name}</span>

                {isActive && <span className="active-dot" />}
              </button>
            );
          })}
        </div>

        <div className="sidebar-bottom">
          <div className="model-card">
            <div className="model-card-icon">
              <BrainCircuit size={18} />
            </div>

            <div>
              <strong>AI Model Active</strong>
              <p>
                {healthInfo?.model || 'Random Forest'}
                {healthInfo?.model_version ? ` (${healthInfo.model_version})` : ''}
              </p>
            </div>

            <span className="status-dot" />
          </div>

          <button
            className={`nav-item ${activePage === 'Settings' ? 'active' : ''}`}
            onClick={() => handleNavigation('/settings')}
          >
            <Settings size={18} />
            <span>Settings</span>

            {activePage === 'Settings' && <span className="active-dot" />}
          </button>

          <div className="profile">
            <div className="avatar">{initials}</div>

            <div className="min-w-0 flex-1">
              <strong className="truncate">{user?.full_name || 'User'}</strong>
              <p className="truncate">
                {isAdmin ? 'Admin' : 'Normal User'}
              </p>
            </div>

            <button
              type="button"
              onClick={handleLogout}
              disabled={loggingOut}
              title="Sign Out"
              aria-label="Sign Out"
              className="rounded-lg border border-[#F3E4D5] bg-[#FFFFFF] p-2 text-[#777777] transition hover:border-[#F4A261] hover:bg-[#FFF5EB] hover:text-[#333333]"
            >
              <LogOut size={15} className="text-[#F4A261]" />
            </button>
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
              <p className="breadcrumb">Workspace / {activePage}</p>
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
              {backendStatus === 'Checking' ? 'Connecting' : backendStatus}
            </div>

            <span className="hidden sm:inline-flex items-center rounded-full border border-[#F3E4D5] bg-[#FCE8D5] px-3 py-1 text-[11px] font-bold text-[#333333]">
              {isAdmin ? 'Admin' : 'User'}
            </span>

            <button
              type="button"
              onClick={handleLogout}
              disabled={loggingOut}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#F3E4D5] bg-[#FFFFFF] px-3 py-2 text-xs font-semibold text-[#333333] transition hover:border-[#F4A261] hover:bg-[#FFF5EB]"
            >
              <LogOut size={14} className="text-[#F4A261]" />
              <span className="hidden sm:inline">Sign Out</span>
            </button>

            <div className="top-avatar" title={user?.email}>
              {initials}
            </div>
          </div>
        </header>

        <div className="page-content">
          <Routes>
            <Route
              path="/"
              element={
                <DashboardView
                  user={user}
                  isAdmin={isAdmin}
                  loading={loading}
                  error={error}
                  stats={stats}
                  live={live}
                  healthInfo={healthInfo}
                  recentPredictions={recentPredictions}
                  chartData={chartData}
                  onRefresh={loadDashboard}
                  onNavigate={handleNavigation}
                />
              }
            />
            <Route path="/apply" element={<NewApplication />} />
            <Route
              path="/history"
              element={
                <PredictionHistory onBack={() => handleNavigation('/')} />
              }
            />
            <Route
              path="/fairness"
              element={
                <Suspense fallback={<PageFallback />}>
                  <FairnessAnalysis />
                </Suspense>
              }
            />
            <Route
              path="/settings"
              element={
                <SettingsPage
                  user={user}
                  isAdmin={isAdmin}
                  backendStatus={backendStatus}
                  healthInfo={healthInfo}
                  stats={stats}
                  live={live}
                  loading={loading}
                  error={error}
                  onRefresh={loadDashboard}
                  onLogout={handleLogout}
                  onNavigate={handleNavigation}
                />
              }
            />
            <Route
              path="/admin-analytics"
              element={
                <ProtectedRoute requireAdmin>
                  <Suspense fallback={<PageFallback />}>
                    <AdminDashboardPage />
                  </Suspense>
                </ProtectedRoute>
              }
            />
            <Route
              path="/admin"
              element={
                <ProtectedRoute requireAdmin>
                  <AdminUsersPage />
                </ProtectedRoute>
              }
            />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>

          <footer className="footer">
            <span>LoanWise AI © {COPYRIGHT_YEAR}</span>
            <span>Explainable AI Loan Decision Support System</span>
          </footer>
        </div>
      </main>
    </div>
  );
}

function DashboardView({
  user,
  isAdmin,
  loading,
  error,
  stats,
  live,
  healthInfo,
  recentPredictions,
  chartData,
  onRefresh,
  onNavigate,
}) {
  return (
    <>
      <section className="welcome-section">
        <div>
          <p className="eyebrow">OVERVIEW</p>
          <h2>Welcome back, {user?.full_name || 'LoanWise User'}</h2>
          <p>
            Intelligent, explainable loan approval decision support
            {isAdmin ? ' (Administrator View).' : '.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            className="refresh-button"
            onClick={onRefresh}
            disabled={loading}
          >
            <RefreshCw
              size={15}
              className={`text-[#F4A261] ${loading ? 'spin' : ''}`}
            />
            Refresh Data
          </button>

          <button
            className="primary-button inline-flex items-center gap-2"
            onClick={() => onNavigate('/apply')}
          >
            <FileText size={15} />
            New Application
          </button>
        </div>
      </section>

      {error && (
        <div className="error-banner">
          <XCircle size={19} />
          <span>{error}</span>
        </div>
      )}

      <section className="stats-grid">
        <StatCard
          title="Total Applications"
          value={live?.total_predictions}
          subtitle={`Dataset baseline: ${(stats?.total_records ?? 0).toLocaleString('en-IN')} records`}
          icon={Users}
          loading={loading}
        />

        <StatCard
          title="Approved Applications"
          value={live?.approved_predictions}
          subtitle="Evaluated approvals"
          icon={CheckCircle2}
          loading={loading}
        />

        <StatCard
          title="Rejected Applications"
          value={live?.rejected_predictions}
          subtitle={`Rejection rate: ${live?.rejection_rate ?? 0}%`}
          icon={XCircle}
          loading={loading}
        />

        <StatCard
          title="Approval Rate"
          value={live ? `${live.approval_rate}%` : '0%'}
          isRawString
          subtitle="Live approval percentage"
          icon={Activity}
          loading={loading}
        />
      </section>

      <section className="dashboard-grid">
        <div className="panel chart-panel">
          <div className="panel-heading">
            <div>
              <h3>Application Analytics</h3>
              <p>Approved vs rejected applications across dataset &amp; live evaluations</p>
            </div>

            <span className="panel-icon">
              <Activity size={18} />
            </span>
          </div>

          <div className="chart-container">
            {loading ? (
              <div className="empty-state">Loading chart...</div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} barGap={10}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#F3E4D5" vertical={false} />
                  <XAxis
                    dataKey="name"
                    stroke="#777777"
                    tick={{ fontSize: 12, fill: '#777777' }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    stroke="#777777"
                    tick={{ fontSize: 11, fill: '#777777' }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      borderRadius: '10px',
                      border: '1px solid #F3E4D5',
                      backgroundColor: '#FFFFFF',
                    }}
                  />
                  <Bar
                    dataKey="approved"
                    name="Approved"
                    fill="#F4A261"
                    radius={[6, 6, 0, 0]}
                    maxBarSize={56}
                  />
                  <Bar
                    dataKey="rejected"
                    name="Rejected"
                    fill="#E2C6AD"
                    radius={[6, 6, 0, 0]}
                    maxBarSize={56}
                  />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>

          <div className="chart-legend">
            <span>
              <i className="legend-orange" /> Approved
            </span>
            <span>
              <i className="legend-sand" /> Rejected
            </span>
          </div>
        </div>

        <div className="panel model-panel">
          <div className="panel-heading">
            <div>
              <h3>Model Performance</h3>
              <p>Current prediction engine</p>
            </div>

            <BrainCircuit size={21} color="#F4A261" />
          </div>

          <div className="model-visual">
            <div className="model-large-icon">
              <BrainCircuit size={33} />
            </div>

            <h2>{healthInfo?.model || 'CatBoost'}</h2>
            <p>
              {healthInfo?.model_version
                ? `Model ${healthInfo.model_version} Classifier`
                : 'Machine Learning Classifier'}
            </p>

            <span className="model-active-label">
              <span className="status-dot" />
              ACTIVE MODEL
            </span>
          </div>

          <div className="model-details">
            <div>
              <span>Training records</span>
              <strong>{stats?.training_records ?? '—'}</strong>
            </div>

            <div>
              <span>Testing records</span>
              <strong>{stats?.testing_records ?? '—'}</strong>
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
              <h3>Recent Predictions</h3>
              <p>Latest applications evaluated in your workspace</p>
            </div>

            <button
              type="button"
              onClick={() => onNavigate('/history')}
              className="text-xs font-bold text-[#F4A261] hover:underline"
            >
              View all
            </button>
          </div>

          {recentPredictions.length === 0 ? (
            <div className="py-10 text-center text-xs text-[#777777]">
              No applications evaluated yet. Submit a new application to get started.
            </div>
          ) : (
            <div className="mt-4 divide-y divide-[#F3E4D5]">
              {recentPredictions.map((item) => (
                <div
                  key={item.id}
                  className="flex items-center justify-between gap-3 py-3 text-xs"
                >
                  <div className="flex items-center gap-3">
                    <span className="font-bold text-[#F4A261]">#{item.id}</span>
                    <span
                      className={`prediction-badge ${
                        item.prediction === 'Approved' ? 'approved' : 'rejected'
                      }`}
                    >
                      {item.prediction}
                    </span>
                  </div>
                  <div className="text-right">
                    <strong className="text-[#333333]">
                      {Number(item.approval_probability ?? 0).toFixed(2)}%
                    </strong>
                    <span className="block text-[11px] text-[#777777]">
                      {item.model}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="panel quick-panel">
          <div className="panel-heading">
            <div>
              <h3>Quick Actions</h3>
              <p>Access important features</p>
            </div>
          </div>

          <div className="quick-actions">
            <button onClick={() => onNavigate('/apply')}>
              <div className="quick-icon orange-bg">
                <FileText size={19} />
              </div>

              <span>
                <strong>New Application</strong>
                <small>Evaluate a loan application with SHAP &amp; LIME</small>
              </span>

              <ArrowUpRight size={17} className="text-[#F4A261]" />
            </button>

            <button onClick={() => onNavigate('/history')}>
              <div className="quick-icon orange-bg">
                <History size={19} />
              </div>

              <span>
                <strong>Prediction History</strong>
                <small>Review your previous predictions</small>
              </span>

              <ArrowUpRight size={17} className="text-[#F4A261]" />
            </button>

            <button onClick={() => onNavigate('/fairness')}>
              <div className="quick-icon orange-bg">
                <ShieldCheck size={19} />
              </div>

              <span>
                <strong>Fairness Analysis</strong>
                <small>Review model fairness metrics</small>
              </span>

              <ArrowUpRight size={17} className="text-[#F4A261]" />
            </button>

            {isAdmin && (
              <button onClick={() => onNavigate('/admin')}>
                <div className="quick-icon orange-bg">
                  <UserCog size={19} />
                </div>

                <span>
                  <strong>User Management</strong>
                  <small>Manage user accounts and roles</small>
                </span>

                <ArrowUpRight size={17} className="text-[#F4A261]" />
              </button>
            )}
          </div>
        </div>
      </section>
    </>
  );
}

function SettingsPage({
  user,
  isAdmin,
  backendStatus,
  healthInfo,
  stats,
  live,
  loading,
  error,
  onRefresh,
  onLogout,
  onNavigate,
}) {
  const connected =
    backendStatus !== 'Disconnected' && backendStatus !== 'Checking';

  const databaseLabel =
    healthInfo?.database === 'PostgreSQL'
      ? 'Neon PostgreSQL'
      : healthInfo?.database || 'PostgreSQL / SQLite';

  const formatNum = (val) =>
    val === undefined || val === null
      ? '—'
      : Number(val).toLocaleString('en-IN');

  const settingGroups = [
    {
      title: 'AI Model Configuration',
      description: 'Machine learning prediction engine',
      icon: BrainCircuit,
      items: [
        ['Active model', healthInfo?.model || 'CatBoost Classifier'],
        ['Model version', healthInfo?.model_version || 'v1.0.0'],
        ['Training regime', stats?.selected_regime?.replaceAll('_', ' ') || 'original only'],
        ['Baseline split (Train / Test)', `${formatNum(stats?.training_records)} / ${formatNum(stats?.testing_records)}`],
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
      title: 'Database & Dataset History',
      description: 'Storage and loan dataset expansion overview',
      icon: Database,
      items: [
        ['Database engine', databaseLabel],
        ['Dataset version', stats?.dataset_version || 'original_v1'],
        ['Combined dataset', formatNum(stats?.combined_records ?? stats?.total_records)],
        ['Original records', formatNum(stats?.original_records ?? stats?.total_records)],
        ['Synthetic records', formatNum(stats?.synthetic_records ?? 0)],
        ['Approved / Rejected (orig.)', `${formatNum(stats?.approved_records)} / ${formatNum(stats?.rejected_records)}`],
        ['Visible live predictions', formatNum(live?.total_predictions)],
      ],
    },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
      <section className="welcome-section">
        <div>
          <p className="eyebrow">CONFIGURATION</p>
          <h2>Settings &amp; Profile</h2>
          <p>
            Manage your session, role access, and view LoanWise AI system status.
          </p>
        </div>

        <button
          className="refresh-button"
          onClick={onRefresh}
          disabled={loading}
        >
          <RefreshCw
            size={16}
            className={`text-[#F4A261] ${loading ? 'spin' : ''}`}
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

      {/* Profile & Security Card */}
      <section className="panel p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-4">
            <div className="h-12 w-12 rounded-full bg-[#FCE8D5] border border-[#F3E4D5] flex items-center justify-center text-base font-extrabold text-[#333333]">
              {getInitials(user?.full_name)}
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-base font-bold text-[#333333] m-0">
                  {user?.full_name}
                </h3>
                <span className="rounded-full border border-[#F4A261]/50 bg-[#FCE8D5] px-2.5 py-0.5 text-[11px] font-bold text-[#333333]">
                  {isAdmin ? 'Admin' : 'Normal User'}
                </span>
              </div>
              <p className="text-xs text-[#777777] mt-1">{user?.email}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {isAdmin && (
              <button
                type="button"
                onClick={() => onNavigate('/admin')}
                className="inline-flex items-center gap-2 rounded-xl border border-[#F3E4D5] bg-[#FFF5EB] px-4 py-2 text-xs font-bold text-[#333333] hover:border-[#F4A261]"
              >
                <UserCog size={15} className="text-[#F4A261]" />
                Manage Users
              </button>
            )}

            <button
              type="button"
              onClick={onLogout}
              className="inline-flex items-center gap-2 rounded-xl bg-[#F4A261] px-4 py-2 text-xs font-bold text-white hover:bg-[#EE944D]"
            >
              <LogOut size={15} />
              Sign Out
            </button>
          </div>
        </div>
      </section>

      <section className="stats-grid">
        <div className="panel stat-card">
          <div className="stat-top">
            <span>Backend API</span>
            <div className="stat-icon">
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
            <div className="stat-icon">
              <BrainCircuit size={20} />
            </div>
          </div>

          <strong className="stat-value" style={{ fontSize: 22 }}>
            {healthInfo?.model || 'Random Forest'}
          </strong>

          <p>Current prediction classifier</p>
        </div>

        <div className="panel stat-card">
          <div className="stat-top">
            <span>Explainability</span>
            <div className="stat-icon">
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
            <div className="stat-icon">
              <Cpu size={20} />
            </div>
          </div>

          <strong className="stat-value">
            {loading
              ? '...'
              : Number(live?.total_predictions ?? 0).toLocaleString('en-IN')}
          </strong>

          <p>Visible application evaluations</p>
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
              <div className="panel-heading" style={{ marginBottom: 20 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                  <div className="quick-icon orange-bg">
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
                      borderBottom: '1px solid #F3E4D5',
                    }}
                  >
                    <span style={{ color: '#777777', fontSize: 13 }}>
                      {label}
                    </span>

                    <strong
                      style={{
                        color: '#333333',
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

          <Info size={21} color="#F4A261" />
        </div>

        <div className="model-details" style={{ marginTop: 14 }}>
          <div>
            <span>Frontend</span>
            <strong>React + Vite + Tailwind CSS</strong>
          </div>

          <div>
            <span>Backend</span>
            <strong>FastAPI + Python</strong>
          </div>

          <div>
            <span>Database</span>
            <strong>{databaseLabel}</strong>
          </div>

          <div>
            <span>Authentication</span>
            <strong>Argon2id + HttpOnly JWT Cookies + CSRF</strong>
          </div>

          <div>
            <span>Machine Learning</span>
            <strong>{healthInfo?.model || 'Random Forest'}</strong>
          </div>

          <div>
            <span>Explainability &amp; Fairness</span>
            <strong>SHAP + LIME + Fairlearn</strong>
          </div>
        </div>
      </section>
    </div>
  );
}

function StatCard({
  title,
  value,
  subtitle,
  icon: Icon,
  loading,
  isRawString = false,
}) {
  return (
    <div className="panel stat-card">
      <div className="stat-top">
        <span>{title}</span>
        <div className="stat-icon">
          <Icon size={20} />
        </div>
      </div>

      <strong className="stat-value">
        {loading
          ? '...'
          : isRawString
          ? value ?? '0%'
          : Number(value ?? 0).toLocaleString('en-IN')}
      </strong>

      <p>{subtitle}</p>
    </div>
  );
}

function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <Routes>
          <Route
            path="/login"
            element={
              <PublicOnlyRoute>
                <LoginPage />
              </PublicOnlyRoute>
            }
          />
          <Route
            path="/register"
            element={
              <PublicOnlyRoute>
                <RegisterPage />
              </PublicOnlyRoute>
            }
          />
          <Route path="/forgot-password" element={<ForgotPasswordPage />} />
          <Route path="/reset-password" element={<ResetPasswordPage />} />
          <Route
            path="/demo"
            element={
              <Suspense fallback={<PageFallback />}>
                <GuestDemoPage />
              </Suspense>
            }
          />
          <Route
            path="/*"
            element={
              <ProtectedRoute>
                <WorkspaceShell />
              </ProtectedRoute>
            }
          />
        </Routes>
      </AuthProvider>
    </BrowserRouter>
  );
}

export default App;
