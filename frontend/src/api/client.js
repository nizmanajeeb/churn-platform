/**
 * Centralized API client for communicating with the FastAPI backend.
 * Uses VITE_API_BASE_URL if set, otherwise falls back to window.location.origin (via Vite proxy)
 * or http://localhost:8000.
 */

const BASE_URL = import.meta.env.VITE_API_BASE_URL || '';

const DEFAULT_TIMEOUT_MS = 15000;

async function request(endpoint, options = {}) {
  const url = `${BASE_URL}${endpoint}`;
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  const { timeoutMs: _ignored, ...fetchOptions } = options;

  let response;
  try {
    response = await fetch(url, { ...fetchOptions, signal: controller.signal });
  } catch (err) {
    if (err.name === 'AbortError') {
      const timeoutErr = new Error(
        `Request timed out after ${Math.round(timeoutMs / 1000)} seconds. Please retry.`
      );
      timeoutErr.status = 408;
      timeoutErr.isTimeout = true;
      throw timeoutErr;
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }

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

  getLiftInsights() {
    return request('/api/insights/lift');
  },

  runPlanner(params) {
    return request('/api/planner', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    });
  },

  async exportPlannerCsv(params) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), DEFAULT_TIMEOUT_MS);
    try {
      const response = await fetch(`${BASE_URL}/api/planner/export`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params),
        signal: controller.signal,
      });
      if (!response.ok) {
        let errorData = null;
        try {
          errorData = await response.json();
        } catch {
          errorData = { message: `Export failed with status ${response.status}` };
        }
        const err = new Error(errorData.message || errorData.detail || 'CSV export failed');
        err.status = response.status;
        err.data = errorData;
        throw err;
      }
      return await response.text();
    } catch (err) {
      if (err.name === 'AbortError') {
        throw new Error('CSV export timed out after 15 seconds. Please retry.');
      }
      throw err;
    } finally {
      clearTimeout(timeoutId);
    }
  },

  getWhatIfScenarios({ customerId, attributes } = {}) {
    const params = new URLSearchParams();
    if (customerId) {
      params.append('customer_id', customerId);
    } else if (attributes) {
      ['Contract', 'InternetService', 'TechSupport', 'OnlineSecurity', 'PaymentMethod'].forEach((k) => {
        if (attributes[k] !== undefined && attributes[k] !== null) {
          params.append(k, String(attributes[k]));
        }
      });
    }
    const qs = params.toString();
    return request(`/api/what-if/scenarios${qs ? `?${qs}` : ''}`);
  },

  simulateWhatIf(payload) {
    return request('/api/what-if', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },
};
