import axios from 'axios';

// ==========================================
// IN-MEMORY CSRF TOKEN & SESSION CALLBACK
// ==========================================

let inMemoryCsrfToken = null;
let onUnauthorizedCallback = null;
let refreshPromise = null;

export const setCsrfToken = (token) => {
  inMemoryCsrfToken = token || null;
};

export const getCsrfToken = () => inMemoryCsrfToken;

export const registerUnauthorizedHandler = (callback) => {
  onUnauthorizedCallback = callback;
};

// ==========================================
// API CONFIGURATION
// ==========================================

const resolveApiBaseUrl = () => {
  const configured = (
    import.meta.env.VITE_API_URL ||
    import.meta.env.VITE_API_BASE_URL ||
    ''
  ).trim();

  if (typeof window !== 'undefined' && window.location?.hostname) {
    const currentHost = window.location.hostname;
    const isLocalHost =
      currentHost === 'localhost' || currentHost === '127.0.0.1';

    // On Vercel, use same-origin /api rewrite proxy so HttpOnly auth and CSRF cookies
    // remain first-party (not blocked as third-party cookies by browsers).
    if (!isLocalHost && currentHost.endsWith('.vercel.app')) {
      return '/api';
    }

    if (!configured) {
      if (isLocalHost) {
        return `${window.location.protocol}//${currentHost}:8000`;
      }
      if (import.meta.env.PROD) {
        return '/api';
      }
    }

    // Align loopback hostname (localhost vs 127.0.0.1) so SameSite=Lax cookies stay first-party in local dev
    if (isLocalHost && configured) {
      try {
        const parsed = new URL(configured);
        if (
          (parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost') &&
          parsed.hostname !== currentHost
        ) {
          parsed.hostname = currentHost;
          return parsed.toString().replace(/\/$/, '');
        }
      } catch {
        // Fall through to configured value
      }
    }
  }

  return configured || (import.meta.env.PROD ? '/api' : 'http://localhost:8000');
};

const api = axios.create({
  baseURL: resolveApiBaseUrl(),
  withCredentials: true,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 120000,
});

const STATE_CHANGING_METHODS = new Set(['post', 'put', 'patch', 'delete']);

const AUTH_SKIP_REFRESH_PATHS = [
  '/auth/login',
  '/auth/register',
  '/auth/refresh',
  '/auth/session',
  '/auth/forgot-password',
  '/auth/reset-password',
  '/auth/csrf',
];

export const fetchCsrfToken = async () => {
  const response = await api.get('/auth/csrf');
  const token = response.data?.csrf_token || null;
  setCsrfToken(token);
  return token;
};

// Attach CSRF header to state-changing requests
api.interceptors.request.use(async (config) => {
  const method = (config.method || 'get').toLowerCase();
  const url = config.url || '';

  if (STATE_CHANGING_METHODS.has(method)) {
    const isPublicAuth =
      url.startsWith('/auth/login') ||
      url.startsWith('/auth/register') ||
      url.startsWith('/auth/forgot-password') ||
      url.startsWith('/auth/reset-password');

    if (!isPublicAuth) {
      if (!inMemoryCsrfToken) {
        await fetchCsrfToken();
      }
      if (inMemoryCsrfToken) {
        config.headers = config.headers || {};
        config.headers['X-CSRF-Token'] = inMemoryCsrfToken;
      }
    }
  }

  return config;
});

// Single-flight refresh helper
export const refreshSession = async () => {
  if (!refreshPromise) {
    refreshPromise = (async () => {
      if (!inMemoryCsrfToken) {
        await fetchCsrfToken();
      }
      const response = await api.post('/auth/refresh');
      if (response.data?.csrf_token) {
        setCsrfToken(response.data.csrf_token);
      }
      return response.data;
    })().finally(() => {
      refreshPromise = null;
    });
  }
  return refreshPromise;
};

// Automatically refresh expired short-lived access token once
api.interceptors.response.use(
  (response) => {
    if (response.data?.csrf_token) {
      setCsrfToken(response.data.csrf_token);
    }
    return response;
  },
  async (error) => {
    const originalRequest = error.config;
    const status = error.response?.status;
    const url = originalRequest?.url || '';

    const shouldSkip =
      !originalRequest ||
      originalRequest._retry ||
      AUTH_SKIP_REFRESH_PATHS.some((path) => url.startsWith(path));

    if (status === 401 && !shouldSkip) {
      originalRequest._retry = true;
      try {
        await refreshSession();
        if (inMemoryCsrfToken) {
          originalRequest.headers = originalRequest.headers || {};
          originalRequest.headers['X-CSRF-Token'] = inMemoryCsrfToken;
        }
        return api(originalRequest);
      } catch (refreshError) {
        setCsrfToken(null);
        if (typeof onUnauthorizedCallback === 'function') {
          onUnauthorizedCallback();
        }
        return Promise.reject(refreshError);
      }
    }

    return Promise.reject(error);
  }
);

// ==========================================
// AUTHENTICATION ENDPOINTS
// ==========================================

export const registerUser = async (data) => {
  const response = await api.post('/auth/register', data);
  return response.data;
};

export const loginUser = async (data) => {
  const response = await api.post('/auth/login', data);
  return response.data;
};

export const logoutUser = async () => {
  try {
    const response = await api.post('/auth/logout');
    return response.data;
  } finally {
    setCsrfToken(null);
  }
};

export const getSessionStatus = async () => {
  const response = await api.get('/auth/session');
  return response.data;
};

export const getCurrentUser = async () => {
  const response = await api.get('/auth/me');
  return response.data;
};

export const forgotPassword = async (email) => {
  const response = await api.post('/auth/forgot-password', { email });
  return response.data;
};

export const resetPassword = async (data) => {
  const response = await api.post('/auth/reset-password', data);
  return response.data;
};

// ==========================================
// ADMIN ENDPOINTS
// ==========================================

export const getAdminUsers = async () => {
  const response = await api.get('/admin/users');
  return response.data;
};

export const updateUserRole = async (userId, role) => {
  const response = await api.patch(`/admin/users/${userId}/role`, { role });
  return response.data;
};

export const updateUserStatus = async (userId, is_active) => {
  const response = await api.patch(`/admin/users/${userId}/status`, { is_active });
  return response.data;
};

export const getAdminModelPerformance = async () => {
  const response = await api.get('/admin/model-performance');
  return response.data;
};

// ==========================================
// GUEST DEMO MODE ENDPOINTS (NO DB WRITE)
// ==========================================

export const getDemoProfiles = async () => {
  const response = await api.get('/demo/profiles');
  return response.data;
};

export const demoExplainLoan = async (data) => {
  const response = await api.post('/demo/explain', data);
  return response.data;
};

export const demoSimulateLoanScenario = async (original, simulated) => {
  const response = await api.post('/demo/simulate', { original, simulated });
  return response.data;
};

// ==========================================
// EXISTING LOANWISE AI ENDPOINTS
// ==========================================

// BACKEND HEALTH CHECK
export const checkBackend = async () => {
  const response = await api.get('/health');
  return response.data;
};

// CENTRALIZED VALIDATION CONFIG & TRAINING RANGES
export const getValidationConfig = async () => {
  const response = await api.get('/validation-config');
  return response.data;
};

// DASHBOARD ANALYTICS
export const getAnalytics = async () => {
  const response = await api.get('/analytics');
  return response.data;
};

// LOAN PREDICTION
export const predictLoan = async (data) => {
  const response = await api.post('/predict', data);
  return response.data;
};

// SHAP + LIME EXPLANATION
export const explainLoan = async (data) => {
  const response = await api.post('/explain', data);
  return response.data;
};

// PERSONALIZED RECOMMENDATIONS (NO DB WRITE)
export const recommendLoan = async (data) => {
  const response = await api.post('/recommend', data);
  return response.data;
};

// INTERACTIVE WHAT-IF SIMULATION (NO DB WRITE)
export const simulateLoanScenario = async (original, simulated) => {
  const response = await api.post('/simulate', { original, simulated });
  return response.data;
};

// PREDICTION HISTORY
export const getHistory = async (limit = 100) => {
  const response = await api.get('/history', {
    params: { limit },
  });
  return response.data;
};

// INDIVIDUAL HISTORY RECORD
export const getHistoryById = async (historyId) => {
  const response = await api.get(`/history/${historyId}`);
  return response.data;
};

// FAIRNESS ANALYSIS
export const getFairness = async () => {
  const response = await api.get('/fairness');
  return response.data;
};

// EXPORT API INSTANCE
export default api;
