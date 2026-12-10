
import axios from 'axios';

// API CONFIGURATION
const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000',
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 120000,
});

// BACKEND HEALTH CHECK
export const checkBackend = async () => {
  const response = await api.get('/health');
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
