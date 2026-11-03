/**
 * Centralized API client for communicating with the FastAPI backend.
 * Uses VITE_API_BASE_URL if set, otherwise falls back to window.location.origin (via Vite proxy)
 * or http://localhost:8000.
 */

const BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

async function request(endpoint, options = {}) {
  const url = `${BASE_URL}${endpoint}`;
  const response = await fetch(url, options);

  if (!response.ok) {
    let errorData = null;
    try {
      errorData = await response.json();
    } catch {
      errorData = { message: `Request failed with status ${response.status}` };
    }
    const error = new Error(errorData.message || errorData.detail || 'API request error');
    error.status = response.status;
    error.data = errorData;
    throw error;
  }

  return response.json();
}

export const api = {
  getHealth() {
    return request('/api/health');
  },

  getOverview() {
    return request('/api/overview');
  },

  getCustomers({ risk, q, contract, internet, sort, page = 1, pageSize = 12 } = {}) {
    const params = new URLSearchParams();
    if (risk) params.append('risk', risk);
    if (q) params.append('q', q);
    if (contract) params.append('contract', contract);
    if (internet) params.append('internet', internet);
    if (sort) params.append('sort', sort);
    params.append('page', page);
    params.append('page_size', pageSize);
    return request(`/api/customers?${params.toString()}`);
  },

  getCustomerDetail(id) {
    return request(`/api/customers/${encodeURIComponent(id)}`);
  },

  addToWatchlist(id) {
    return request(`/api/watchlist/${encodeURIComponent(id)}`, { method: 'POST' });
  },

  removeFromWatchlist(id) {
    return request(`/api/watchlist/${encodeURIComponent(id)}`, { method: 'DELETE' });
  },

  predictSingle(customerData) {
    return request('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(customerData),
    });
  },

  async predictBatch(file) {
    const formData = new FormData();
    formData.append('file', file);
    return request('/api/predict/batch', {
      method: 'POST',
      body: formData,
    });
  },

  getBatchTemplateUrl() {
    return `${BASE_URL}/api/predict/batch/template`;
  },

  getModels() {
    return request('/api/models');
  },

  getModelCurves(name) {
    return request(`/api/models/${encodeURIComponent(name)}/curves`);
  },

  simulateThreshold(threshold) {
    return request('/api/threshold', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ threshold: parseFloat(threshold) }),
    });
  },

  getFeatureImportance() {
    return request('/api/feature-importance');
  },
};
